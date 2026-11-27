"""Extra experiments for the thesis report, complementing run_ablation.py:

  sweep  FedAsync staleness hyperparameters: alpha0 x beta grid (Async, no privacy),
         plus e-wealth reliability weighting switched off at the default point.
  diag   One representative run each of C1 (Sync), C2 (Async) and C5 (full system),
         keeping the full per-update history and the final model's test predictions
         (confusion matrix, per-class metrics, e-wealth trajectories).

Usage:
    .venv\\Scripts\\python.exe run_thesis_extras.py [--workers 4]
Writes runs/thesis_extras_<timestamp>/{sweep_*.json, diag_*.json}.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from run_ablation import CONFIGS, DATA_CSV, ROOT, UPLINK_MBPS, summarize

SWEEP_ALPHA0 = [0.3, 0.5, 0.7]
SWEEP_BETA = [0.25, 0.5, 1.0]
SWEEP_SEEDS = [42, 43]
NO_PRIVACY = dict(use_dp=False, use_quantization=False, use_encryption=False)


def _jobs():
    jobs = []
    for a0 in SWEEP_ALPHA0:
        for b in SWEEP_BETA:
            for s in SWEEP_SEEDS:
                jobs.append((f"sweep_a{a0}_b{b}_ew1_seed{s}", "async",
                             dict(NO_PRIVACY, alpha0=a0, beta=b), s, False))
    for s in SWEEP_SEEDS:
        jobs.append((f"sweep_a0.5_b0.5_ew0_seed{s}", "async",
                     dict(NO_PRIVACY, use_ewealth_weighting=False), s, False))
    overrides = {cid: (mode, ov) for cid, _, mode, ov in CONFIGS}
    for cid in ("C1", "C2", "C5"):
        mode, ov = overrides[cid]
        jobs.append((f"diag_{cid}_seed42", mode, ov, 42, True))
    return jobs


def run_job(name, mode, overrides, seed, diag, out_dir):
    import torch

    torch.set_num_threads(1)
    from asyncfl.async_engine import run_async
    from asyncfl.config import ExperimentConfig
    from asyncfl.data import load_federated_dataset
    from asyncfl.model import CropLSTM, set_ndarrays
    from asyncfl.sync_engine import run_sync

    base = ExperimentConfig()
    dataset = load_federated_dataset(
        str(DATA_CSV), samples_per_client=base.samples_per_client,
        test_size=base.test_size, seed=base.seed, probe_size=base.probe_size,
    )
    config = replace(base, seed=seed, uplink_mbps=UPLINK_MBPS, **overrides)
    np.random.seed(seed)
    result = (run_async if mode == "async" else run_sync)(dataset, config)
    record = {"name": name, "mode": mode, "seed": seed, "config": asdict(config),
              "summary": summarize(result, mode), "eval_history": result["eval_history"]}
    if diag:
        model = CropLSTM(input_size=dataset.input_size, num_classes=dataset.num_classes)
        set_ndarrays(model, result["final_ndarrays"])
        model.eval()
        with torch.no_grad():
            pred = torch.argmax(model(torch.tensor(dataset.test_X)), dim=1).numpy()
        record.update({
            "update_history": result["update_history"],
            "test_y": dataset.test_y.tolist(), "test_pred": pred.tolist(),
            "class_names": dataset.class_names,
        })
    (Path(out_dir) / f"{name}.json").write_text(json.dumps(record))
    s = record["summary"]
    return f"{name}: acc={s['accuracy']:.4f} time={s['total_time_s']:.1f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume")
    args = ap.parse_args()
    out_dir = Path(args.resume) if args.resume else \
        ROOT / "runs" / f"thesis_extras_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in _jobs() if not (out_dir / f"{j[0]}.json").exists()]
    print(f"Running {len(jobs)} jobs -> {out_dir}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_job, *j, str(out_dir)) for j in jobs]
        for f in as_completed(futs):
            print("  " + f.result(), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
