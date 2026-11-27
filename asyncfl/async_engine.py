"""The core deliverable: a non-blocking, staleness-aware asynchronous FL engine
implementing FedAsync exactly as specified in the report (§4.2.3):

    tau = t_current - t_client_last_update - 1
    alpha(t) = alpha0 / (1 + beta * tau)
    W_new = (1 - alpha(t)) * W_old + alpha(t) * W_client

Flower's high-level Strategy/ServerApp API is round-synchronous (it waits for a
configured number of clients before aggregating), so it cannot express "the server
updates the global model the instant any client's update arrives, with no client
ever waiting for another" (report §4.1.1/§4.1.3).

Implementation note — two-phase discrete-event simulation, not real threads: each
client's local training genuinely runs (real torch gradient steps, real measured
compute time), but *scheduling* is driven by a min-heap of (PULL, ARRIVAL) events
keyed on simulated time, rather than real OS threads:

  - a PULL event (client becomes free): snapshot the current global model/version,
    actually train locally, then schedule this client's ARRIVAL at pull_time + duration
  - an ARRIVAL event: apply the staleness-weighted update to the global model using
    the version captured at PULL time (so a client whose training overlapped several
    other clients' faster updates correctly accrues staleness), then immediately
    schedule that same client's next PULL

Processing events strictly in increasing simulated time means the global model at
each event is always exactly what it would be under true concurrent, independent
devices — which is what produces realistic overlap/staleness for heterogeneous
device speeds, without needing real threads, real sleeping, or GIL contention.
This also makes Async-FL directly comparable to the Sync-FL baseline, which uses
the same per-client duration model (client.py) but a barrier per round instead.
Parameters are represented as Flower's NDArrays convention (List[np.ndarray])
throughout.
"""
import heapq
import itertools
from typing import List

import numpy as np
import torch

from .client import DeviceProfile, LocalClient, evaluate_global
from .config import ExperimentConfig, resolve_profiles
from .data import FederatedDataset
from .ewealth import EWealthTracker
from .model import CropLSTM, get_ndarrays
from .privacy import make_crypto, privatize_update, transmission_seconds


def run_async(dataset: FederatedDataset, config: ExperimentConfig):
    torch.manual_seed(config.seed)
    template = CropLSTM(input_size=dataset.input_size, num_classes=dataset.num_classes)
    global_ndarrays = get_ndarrays(template)

    profiles = resolve_profiles(config)
    clients = [
        LocalClient(
            data=cd,
            input_size=dataset.input_size,
            num_classes=dataset.num_classes,
            lr=config.lr,
            batch_size=config.batch_size,
            device_profile=DeviceProfile(
                name=profiles[i % len(profiles)].name,
                extra_delay_s=profiles[i % len(profiles)].extra_delay_s,
                local_epochs=profiles[i % len(profiles)].local_epochs,
            ),
            device=config.device,
        )
        for i, cd in enumerate(dataset.clients)
    ]
    power_w = [profiles[i % len(profiles)].power_w for i in range(len(clients))]
    crypto = make_crypto(config.encryption_scheme if config.use_encryption else "none")
    ewealth = EWealthTracker(
        n_clients=len(clients), lam=config.ewealth_lambda, scale=config.ewealth_scale,
        floor=config.ewealth_floor, cap=config.ewealth_cap,
    )

    global_version = 0
    history = []
    eval_history = []
    failed_history = []  # lost update attempts (dropout experiments only)
    # Per-client failure streams, independent of the torch/NumPy streams used for
    # training and DP noise, so dropout never perturbs the learning randomness.
    fail_rngs = [np.random.default_rng([config.seed, cid, 7]) for cid in range(len(clients))]

    counter = itertools.count()
    heap = []
    for cid in range(len(clients)):
        heapq.heappush(heap, (0.0, next(counter), "pull", cid, None))

    # Budget = update *attempts* (successful + lost). Without dropout every attempt is
    # applied, so this is identical to the original "750 applied updates" budget.
    updates_applied = 0
    attempts_done = 0
    t = 0.0
    while attempts_done < config.total_updates:
        t, _, etype, cid, payload = heapq.heappop(heap)
        client = clients[cid]

        if etype == "pull":
            pulled_version = global_version
            local_global = [w.copy() for w in global_ndarrays]
            updated, n, loss, train_wall = client.train_one_update(local_global)

            updated, size_bytes, enc_delay = privatize_update(updated, local_global, config, crypto)
            tx_delay = transmission_seconds(size_bytes, config.uplink_mbps)

            arrival_time = t + train_wall + enc_delay + tx_delay
            arrival_payload = {
                "ndarrays": updated, "n": n, "loss": loss, "train_wall": train_wall,
                "enc_delay": enc_delay, "tx_delay": tx_delay, "size_bytes": size_bytes, "pulled_version": pulled_version,
            }
            lost = config.dropout_prob > 0 and fail_rngs[cid].random() < config.dropout_prob
            heapq.heappush(heap, (arrival_time, next(counter), "lost" if lost else "arrival", cid, arrival_payload))
            continue

        attempts_done += 1
        if etype == "lost":
            # The report never reaches the server: nothing is applied. The client finds
            # out when no acknowledgement arrives and immediately pulls again.
            failed_history.append({
                "client_id": cid, "district": client.data.district, "elapsed_s": t,
                "train_wall_s": payload["train_wall"], "energy_j":
                    power_w[cid] * payload["train_wall"] + (payload["size_bytes"] / 1024.0) * 0.02,
            })
            heapq.heappush(heap, (t, next(counter), "pull", cid, None))
            continue

        # etype == "arrival": apply the staleness-weighted FedAsync update now — the
        # instant this client's update is ready, with no wait for any other client.
        tau = max(0, global_version - payload["pulled_version"] - 1)
        alpha_stale = config.alpha0 / (1 + config.beta * tau)
        if config.use_divergence_weighting:
            alpha_stale = alpha_stale / (1 + config.gamma * client.data.divergence)

        alpha = alpha_stale
        ew = None
        if config.use_ewealth_weighting:
            # Trial-mix at the staleness-weighted alpha to score this update's probe-set
            # payoff BEFORE committing it (ewealth.py) — the anytime-valid reliability layer.
            candidate = [
                (1 - alpha_stale) * g + alpha_stale * c
                for g, c in zip(global_ndarrays, payload["ndarrays"])
            ]
            ew = ewealth.evaluate_and_update(
                client_id=cid, global_ndarrays=global_ndarrays, candidate_ndarrays=candidate,
                input_size=dataset.input_size, num_classes=dataset.num_classes,
                probe_X=dataset.probe_X, probe_y=dataset.probe_y, device=config.device,
            )
            alpha = alpha_stale * ew["multiplier"]

        for k in range(len(global_ndarrays)):
            global_ndarrays[k] = (1 - alpha) * global_ndarrays[k] + alpha * payload["ndarrays"][k]
        global_version += 1
        updates_applied += 1

        energy_j = power_w[cid] * payload["train_wall"] + (payload["size_bytes"] / 1024.0) * 0.02
        history.append(
            {
                "update": updates_applied,
                "client_id": cid,
                "district": client.data.district,
                "global_version": global_version,
                "staleness": tau,
                # Global versions applied between this client's pull and this update
                # (tau above is max(0, this - 1), the FedAsync-style staleness used for weighting).
                "versions_behind": global_version - 1 - payload["pulled_version"],
                "divergence": client.data.divergence,
                "alpha_stale": alpha_stale,
                "alpha": alpha,
                "ewealth_payoff": ew["payoff"] if ew else None,
                "ewealth_wealth": ew["wealth"] if ew else None,
                "ewealth_multiplier": ew["multiplier"] if ew else None,
                "loss": payload["loss"],
                "train_wall_s": payload["train_wall"],
                "enc_delay_s": payload["enc_delay"],
                "tx_delay_s": payload["tx_delay"],
                "payload_bytes": payload["size_bytes"],
                "energy_j": energy_j,
                "elapsed_s": t,
            }
        )

        if updates_applied % config.eval_every == 0 or updates_applied == config.total_updates:
            metrics = evaluate_global(
                [w.copy() for w in global_ndarrays], dataset.input_size, dataset.num_classes,
                dataset.test_X, dataset.test_y, config.device,
            )
            metrics.update({"update": updates_applied, "elapsed_s": t})
            eval_history.append(metrics)

        # This client immediately pulls the freshly-updated global model and starts
        # its next round the instant its own update has landed.
        heapq.heappush(heap, (t, next(counter), "pull", cid, None))

    # Run ends when the last attempt resolves. Without dropout that is the last applied
    # update, exactly as before; with dropout it may be a lost attempt.
    total_time = t
    if not eval_history or eval_history[-1]["update"] != updates_applied:
        metrics = evaluate_global(
            [w.copy() for w in global_ndarrays], dataset.input_size, dataset.num_classes,
            dataset.test_X, dataset.test_y, config.device,
        )
        metrics.update({"update": updates_applied, "elapsed_s": total_time})
        eval_history.append(metrics)
    return {
        "mode": "async",
        "total_time_s": total_time,
        "final_ndarrays": global_ndarrays,
        "update_history": history,
        "eval_history": eval_history,
        "failed_history": failed_history,
        "attempts": attempts_done,
    }
