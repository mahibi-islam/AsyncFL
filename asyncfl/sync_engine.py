"""Synchronous FedAvg baseline for comparison against the async engine (poster's
"Async-FL vs Sync-FL" dashboard). Each round waits for every client (the
"straggler problem" the report frames the whole thesis against, §4.2.1): the
round's wall-clock cost is bottlenecked by its slowest simulated device, unlike
the async engine where a slow client only delays itself.

Uses Flower's own FedAvg aggregation primitive (flwr.server.strategy.aggregate.aggregate),
the real weighted-average implementation of the report's Global Objective (§4.2.2):
    min_W sum_k (n_k / N) * F_k(W)
"""
import time
from typing import List

import numpy as np
import torch
from flwr.server.strategy.aggregate import aggregate

from .client import DeviceProfile, LocalClient, evaluate_global
from .config import ExperimentConfig, resolve_profiles
from .data import FederatedDataset
from .model import CropLSTM, get_ndarrays
from .privacy import make_crypto, privatize_update, transmission_seconds


def run_sync(dataset: FederatedDataset, config: ExperimentConfig):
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

    history = []
    eval_history = []
    t_start = time.perf_counter()
    elapsed = 0.0
    # Same per-client failure streams as the async engine (seeded by seed, client id).
    fail_rngs = [np.random.default_rng([config.seed, cid, 7]) for cid in range(len(clients))]
    timeout = config.sync_timeout_s

    for rnd in range(1, config.sync_rounds + 1):
        results = []
        round_costs = []  # (train_wall + enc_delay + tx_delay) per client — round is gated by the max
        round_energy = 0.0
        round_losses = []
        round_bytes = 0
        round_enc_delays = []
        round_train, round_tx = [], []  # per-client, for the latency breakdown
        round_ok, round_lost, round_late = [], [], []  # per-client outcome of this round

        for cid, client in enumerate(clients):
            base_ndarrays = [w.copy() for w in global_ndarrays]
            updated, n, loss, wall = client.train_one_update(base_ndarrays)

            updated, size_bytes, enc_delay = privatize_update(updated, base_ndarrays, config, crypto)
            tx_delay = transmission_seconds(size_bytes, config.uplink_mbps)

            cost = wall + enc_delay + tx_delay
            lost = config.dropout_prob > 0 and fail_rngs[cid].random() < config.dropout_prob
            late = (not lost) and timeout is not None and cost > timeout
            if not (lost or late):
                results.append((updated, n))
            round_ok.append(not (lost or late))
            round_lost.append(lost)
            round_late.append(late)
            round_costs.append(cost)
            round_losses.append(loss)
            round_bytes += size_bytes
            round_enc_delays.append(enc_delay)
            round_train.append(wall)
            round_tx.append(tx_delay)
            round_energy += power_w[cid] * wall + (size_bytes / 1024.0) * 0.02

        # FedAvg over the reports that arrived in time. If none arrived, the global
        # model is unchanged for this round.
        if results:
            global_ndarrays = aggregate(results)

        # Barrier synchronization: the round can only finish once the slowest
        # client (straggler) has reported — this is exactly the latency source
        # FedAsync is designed to eliminate. With a deadline, a missing (lost) or late
        # report makes the server wait until the deadline and then close the round.
        if all(round_ok):
            round_time = max(round_costs)
        else:
            round_time = timeout if timeout is not None else max(round_costs)
        elapsed += round_time

        history.append(
            {
                "round": rnd,
                "mean_loss": float(np.mean(round_losses)),
                "round_time_s": round_time,
                "elapsed_s": elapsed,
                "payload_bytes": round_bytes,
                "energy_j": round_energy,
                "enc_delay_s": float(np.mean(round_enc_delays)),
                "client_train_s": round_train,
                "client_enc_s": round_enc_delays,
                "client_tx_s": round_tx,
                "client_ok": round_ok,
                "client_lost": round_lost,
                "client_late": round_late,
            }
        )

        if rnd % max(1, config.eval_every // max(1, len(clients))) == 0 or rnd == config.sync_rounds:
            metrics = evaluate_global(
                global_ndarrays, dataset.input_size, dataset.num_classes, dataset.test_X, dataset.test_y, config.device
            )
            metrics.update({"round": rnd, "elapsed_s": elapsed})
            eval_history.append(metrics)

    return {
        "mode": "sync",
        "total_time_s": elapsed,
        "final_ndarrays": global_ndarrays,
        "update_history": history,
        "eval_history": eval_history,
    }
