"""Ablation study: isolates what asynchrony, DP, HE and quantization each cost/buy.

Core configurations (roadmap Step 2, #1):
  C1  Sync FL, no privacy                    (FLyer-style baseline)
  C2  Async FL, no privacy
  C3  Async FL + DP
  C4  Async FL + DP + HE (CKKS)
  C5  Async FL + DP + HE (CKKS) + quantization  (full system)
Supplementary rows:
  S1  Sync FL + DP + HE + quantization          (full privacy stack under Sync — isolates
                                                 the async-vs-sync gap at equal privacy)
  S2  Async FL + DP + AES-256-GCM               (the transport-encryption design in
  S3  Async FL + DP + AES-256-GCM + quantization  privacy.py, for comparison with HE)
  S4  Sync FL + DP                              (with S5 and S1, the Sync mirror of C3-C5,
  S5  Sync FL + DP + HE                          so Sync and Async compare at every privacy level)

Every configuration gets the same budget of client updates (750 = 150 sync rounds x 5
clients), the same data split, and the same uplink bandwidth model. Each is repeated
over several training seeds and reported as mean ± std.

Usage:
    .venv\\Scripts\\python.exe run_ablation.py              # run all + build PDF
    .venv\\Scripts\\python.exe run_ablation.py --report-only runs/ablation_<ts>
    .venv\\Scripts\\python.exe run_ablation.py --resume runs/ablation_<ts>   # only missing runs
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
DATA_CSV = ROOT / "data" / "raw" / "crop_and_fertilizer.csv"

SEEDS = [42, 43, 44]
UPLINK_MBPS = 5.0  # rural 4G-class uplink; applied identically to every configuration

CONFIGS = [
    # id, label, mode, overrides
    ("C1", "Sync FL, no privacy", "sync",
     dict(use_dp=False, use_quantization=False, use_encryption=False)),
    ("C2", "Async FL, no privacy", "async",
     dict(use_dp=False, use_quantization=False, use_encryption=False)),
    ("C3", "Async FL + DP", "async",
     dict(use_dp=True, use_quantization=False, use_encryption=False)),
    ("C4", "Async FL + DP + HE", "async",
     dict(use_dp=True, use_quantization=False, use_encryption=True, encryption_scheme="ckks")),
    ("C5", "Async FL + DP + HE + Quant (full)", "async",
     dict(use_dp=True, use_quantization=True, use_encryption=True, encryption_scheme="ckks")),
    ("S1", "Sync FL + DP + HE + Quant", "sync",
     dict(use_dp=True, use_quantization=True, use_encryption=True, encryption_scheme="ckks")),
    ("S4", "Sync FL + DP", "sync",
     dict(use_dp=True, use_quantization=False, use_encryption=False)),
    ("S5", "Sync FL + DP + HE", "sync",
     dict(use_dp=True, use_quantization=False, use_encryption=True, encryption_scheme="ckks")),
    ("S2", "Async FL + DP + AES", "async",
     dict(use_dp=True, use_quantization=False, use_encryption=True, encryption_scheme="aes")),
    ("S3", "Async FL + DP + AES + Quant", "async",
     dict(use_dp=True, use_quantization=True, use_encryption=True, encryption_scheme="aes")),
]


def summarize(result: dict, mode: str) -> dict:
    """Per-run scalar metrics, computed the same way for both engines."""
    evals = result["eval_history"]
    hist = result["update_history"]
    final = evals[-1]
    out = {
        "accuracy": final["accuracy"],
        "f1": final["f1"],
        "precision": final["precision"],
        "recall": final["recall"],
        "best_accuracy": max(e["accuracy"] for e in evals),
        "total_time_s": result["total_time_s"],
        "energy_j": sum(u["energy_j"] for u in hist),
    }
    # Per-client-update latency breakdown. For each update:
    #   compute = local training + simulated device delay, crypto = encrypt + decrypt,
    #   transmit = payload / uplink, client = compute + crypto + transmit,
    #   wait = time the finished update sits before it can enter the global model,
    #   end-to-end = client + wait (pull of the global model -> update applied).
    # Async applies every update on arrival (wait = 0); Sync holds it until the round's
    # slowest client reports (wait = round time - this client's own time).
    if mode == "async":
        compute = np.array([u["train_wall_s"] for u in hist])
        crypto = np.array([u["enc_delay_s"] for u in hist])
        tx = np.array([u["tx_delay_s"] for u in hist])
        wait = np.zeros_like(compute)
        n_versions = len(hist)
        out["payload_kb"] = sum(u["payload_bytes"] for u in hist) / len(hist) / 1024
        out["mean_staleness"] = sum(u["staleness"] for u in hist) / len(hist)
    else:
        compute = np.concatenate([r["client_train_s"] for r in hist])
        crypto = np.concatenate([r["client_enc_s"] for r in hist])
        tx = np.concatenate([r["client_tx_s"] for r in hist])
        client_t = compute + crypto + tx
        round_t = np.repeat([r["round_time_s"] for r in hist], [len(r["client_train_s"]) for r in hist])
        wait = round_t - client_t
        n_versions = len(hist)
        out["payload_kb"] = sum(r["payload_bytes"] for r in hist) / len(compute) / 1024
        if "client_ok" in hist[0]:
            # Dropout/deadline runs: latency is defined only for reports that were applied.
            ok = np.concatenate([r["client_ok"] for r in hist]).astype(bool)
            compute, crypto, tx, wait = compute[ok], crypto[ok], tx[ok], wait[ok]
        out["mean_staleness"] = 0.0
    client = compute + crypto + tx
    e2e = client + wait
    out.update({
        "lat_compute_s": float(compute.mean()),
        "lat_crypto_ms": float(crypto.mean() * 1000),
        "lat_tx_s": float(tx.mean()),
        "lat_client_s": float(client.mean()),
        "lat_wait_s": float(wait.mean()),
        "lat_e2e_s": float(e2e.mean()),
        "lat_e2e_p50_s": float(np.percentile(e2e, 50)),
        "lat_e2e_p95_s": float(np.percentile(e2e, 95)),
        "lat_e2e_max_s": float(e2e.max()),
        # Mean time between successive global-model versions (Async: one per update;
        # Sync: one per round).
        "model_update_interval_s": result["total_time_s"] / n_versions,
    })
    out["latency_per_update_s"] = out["lat_e2e_s"]
    out["crypto_ms"] = out["lat_crypto_ms"]
    for target in (0.70, 0.80, 0.85, 0.90):
        hit = next((e["elapsed_s"] for e in evals if e["accuracy"] >= target), None)
        out[f"time_to_{int(target * 100)}_s"] = hit
    return out


def run_one(cfg_id: str, mode: str, overrides: dict, seed: int, out_dir: str) -> str:
    import torch

    torch.set_num_threads(1)  # one core per worker so parallel runs don't contend
    from asyncfl.async_engine import run_async
    from asyncfl.config import ExperimentConfig
    from asyncfl.data import load_federated_dataset
    from asyncfl.sync_engine import run_sync

    base = ExperimentConfig()
    # Data split fixed at the default seed so every run sees the same partitions;
    # only training randomness (init, shuffling, DP noise) and timing vary.
    dataset = load_federated_dataset(
        str(DATA_CSV), samples_per_client=base.samples_per_client,
        test_size=base.test_size, seed=base.seed, probe_size=base.probe_size,
    )
    config = replace(base, seed=seed, uplink_mbps=UPLINK_MBPS, **overrides)
    np.random.seed(seed)
    t0 = time.perf_counter()
    result = (run_async if mode == "async" else run_sync)(dataset, config)
    wall = time.perf_counter() - t0
    record = {
        "config_id": cfg_id, "mode": mode, "seed": seed, "wall_s": wall,
        "config": asdict(config), "summary": summarize(result, mode),
        "eval_history": result["eval_history"],
        "staleness": [u["staleness"] for u in result["update_history"]] if mode == "async" else [],
    }
    path = Path(out_dir) / f"{cfg_id}_seed{seed}.json"
    path.write_text(json.dumps(record, indent=1))
    return f"{cfg_id} seed={seed}: acc={record['summary']['accuracy']:.4f} " \
           f"time={record['summary']['total_time_s']:.1f}s (wall {wall:.0f}s)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", help="existing ablation dir: rebuild the PDF only")
    ap.add_argument("--resume", help="existing ablation dir: run only configs/seeds not yet saved")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.report_only:
        out_dir = Path(args.report_only)
    else:
        out_dir = Path(args.resume) if args.resume else \
            ROOT / "runs" / f"ablation_{time.strftime('%Y%m%d_%H%M%S')}"
        out_dir.mkdir(parents=True, exist_ok=True)
        jobs = [(cid, mode, ov, s) for cid, _, mode, ov in CONFIGS for s in SEEDS
                if not (out_dir / f"{cid}_seed{s}.json").exists()]
        print(f"Running {len(jobs)} jobs -> {out_dir}")
        # Simulated time is built from measured compute time, so CPU contention matters:
        # record the parallelism so the report can state it (and rows from batches run at
        # different parallelism are not silently mixed).
        (out_dir / f"batch_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(
            {"workers": args.workers, "jobs": [f"{c}_seed{s}" for c, _, _, s in jobs]}))
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_one, cid, mode, ov, s, str(out_dir)) for cid, mode, ov, s in jobs]
            for f in as_completed(futs):
                print("  " + f.result(), flush=True)

    from asyncfl.ablation_report import build_report
    pdf = build_report(out_dir, CONFIGS, SEEDS, UPLINK_MBPS)
    print(f"PDF written to {pdf}")


if __name__ == "__main__":
    main()
