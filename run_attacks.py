"""Privacy-attack study: trains each configuration, then attacks it with membership
inference (MIA), attribute inference (AIA) and property inference (PIA) — see
asyncfl/attacks.py for the threat model and each attack. The model's own test accuracy
is recorded with every run, so attack success and utility are reported side by side.

Configurations (same ids as run_ablation.py where they coincide):
  C1  Sync FL, no privacy          C2  Async FL, no privacy
  C3  Async FL + DP (sigma=0.05)   C5  Async FL + DP + HE + Quant (full system)
  S1  Sync FL + DP + HE + Quant   S3  Async FL + DP + AES-256-GCM + Quant (proposed system)
  D1  Async FL + DP, noise multiplier 0.1   } stronger DP than the thesis default,
  D2  Async FL + DP, noise multiplier 0.2   } to trace the privacy-utility trade-off

Usage:
    .venv\\Scripts\\python.exe run_attacks.py                 # run all + figures + PDF
    .venv\\Scripts\\python.exe run_attacks.py --report-only runs/attacks_<ts>
    .venv\\Scripts\\python.exe run_attacks.py --resume runs/attacks_<ts>
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
DATA_CSV = ROOT / "data" / "raw" / "crop_and_fertilizer.csv"
ATTACK_DIR = ROOT.parent / "Attack"                     # figures (PDF + PNG)
REPORT_PDF = ROOT.parent / "Attack_Results_Report.pdf"  # results report

SEEDS = [42, 43, 44]
UPLINK_MBPS = 5.0

NO_PRIV = dict(use_dp=False, use_quantization=False, use_encryption=False)
FULL = dict(use_dp=True, use_quantization=True, use_encryption=True, encryption_scheme="ckks")
CONFIGS = [
    ("C1", "Sync FL, no privacy", "sync", NO_PRIV),
    ("C2", "Async FL, no privacy", "async", NO_PRIV),
    ("C3", "Async FL + DP", "async", dict(use_dp=True, use_quantization=False, use_encryption=False)),
    ("C5", "Async FL + DP + HE + Quant (full)", "async", FULL),
    ("S1", "Sync FL + DP + HE + Quant", "sync", FULL),
    ("S3", "Async FL + DP + AES + Quant (proposed)", "async",
     dict(use_dp=True, use_quantization=True, use_encryption=True, encryption_scheme="aes")),
    ("D1", "Async FL + DP (noise x0.1)", "async",
     dict(use_dp=True, dp_noise_multiplier=0.1, use_quantization=False, use_encryption=False)),
    ("D2", "Async FL + DP (noise x0.2)", "async",
     dict(use_dp=True, dp_noise_multiplier=0.2, use_quantization=False, use_encryption=False)),
]


def run_one(cfg_id: str, mode: str, overrides: dict, seed: int, out_dir: str) -> str:
    import torch

    torch.set_num_threads(1)
    from asyncfl.async_engine import run_async
    from asyncfl.attacks import initial_ndarrays, run_aia, run_mia, run_pia
    from asyncfl.config import ExperimentConfig
    from asyncfl.data import load_federated_dataset
    from asyncfl.sync_engine import run_sync

    base = ExperimentConfig()
    dataset = load_federated_dataset(
        str(DATA_CSV), samples_per_client=base.samples_per_client,
        test_size=base.test_size, seed=base.seed, probe_size=base.probe_size,
    )
    config = replace(base, seed=seed, uplink_mbps=UPLINK_MBPS, **overrides)
    np.random.seed(seed)
    t0 = time.perf_counter()
    result = (run_async if mode == "async" else run_sync)(dataset, config)
    train_wall = time.perf_counter() - t0
    final = result["final_ndarrays"]

    t0 = time.perf_counter()
    np.random.seed(seed + 1000)
    record = {
        "config_id": cfg_id, "mode": mode, "seed": seed, "config": asdict(config),
        "utility": {k: result["eval_history"][-1][k] for k in ("accuracy", "f1", "precision", "recall")},
        "mia": run_mia(final, dataset),
        "aia": run_aia(final, dataset),
        "pia": run_pia(initial_ndarrays(dataset, seed), final, dataset, config),
        "train_wall_s": train_wall,
    }
    record["attack_wall_s"] = time.perf_counter() - t0
    (Path(out_dir) / f"{cfg_id}_seed{seed}.json").write_text(json.dumps(record, indent=1))
    return (f"{cfg_id} seed={seed}: acc={record['utility']['accuracy']:.4f} "
            f"MIA auc={record['mia']['combined']['auc']:.3f} "
            f"AIA={record['aia']['members']['model_inversion']['accuracy']:.3f} "
            f"PIA={record['pia']['late']['accuracy']:.3f} "
            f"(train {train_wall:.0f}s, attacks {record['attack_wall_s']:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", help="existing attacks dir: rebuild figures + PDF only")
    ap.add_argument("--resume", help="existing attacks dir: run only missing configs/seeds")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--only", help="comma-separated config ids")
    args = ap.parse_args()

    if args.report_only:
        out_dir = Path(args.report_only)
    else:
        out_dir = Path(args.resume) if args.resume else \
            ROOT / "runs" / f"attacks_{time.strftime('%Y%m%d_%H%M%S')}"
        out_dir.mkdir(parents=True, exist_ok=True)
        only = set(args.only.split(",")) if args.only else None
        jobs = [(cid, mode, ov, s) for cid, _, mode, ov in CONFIGS for s in SEEDS
                if (only is None or cid in only) and not (out_dir / f"{cid}_seed{s}.json").exists()]
        print(f"Running {len(jobs)} jobs -> {out_dir}", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_one, cid, mode, ov, s, str(out_dir)) for cid, mode, ov, s in jobs]
            for f in as_completed(futs):
                print("  " + f.result(), flush=True)

    from asyncfl.attack_report import build_report
    pdf = build_report(out_dir, CONFIGS, SEEDS, ATTACK_DIR, REPORT_PDF)
    print(f"Figures in {ATTACK_DIR}\nPDF written to {pdf}")


if __name__ == "__main__":
    main()
