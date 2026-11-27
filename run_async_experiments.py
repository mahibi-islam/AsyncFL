"""Asynchrony experiments for the thesis (Chapter 5), extending run_ablation.py:

  straggler  Sync FedAvg vs the existing asynchronous method (FedAsync + e-process),
             no privacy, with the slow device class's additional delay set to
             0.6 (default), 2, 5 and 10 s. Fast and medium classes unchanged.
  dropout    Same pair, no privacy, default delays, each update attempt lost with
             probability 0, 0.1, 0.2 or 0.3. Sync uses a 1.5 s round deadline
             (1.5 x the 1.0 s mean round time of the failure-free baseline C1).
  bandwidth  Same pair with the existing CKKS configuration (DP + CKKS, no
             quantization; = C4 async / S5 sync) at 5, 20, 50 and 100 Mbps.

Every run uses the fixed data split (seed 42), the same model and local training
settings, and a budget of 750 client update attempts (Sync: 150 rounds x 5 clients).
Seeds 42, 43, 44; the same seed gives both methods the same initial model, the same
DP noise stream and the same per-client failure stream. The global model is
evaluated every 5 client updates (every Sync round) so that time-to-accuracy and
accuracy-at-a-time-budget are resolved finely for both methods.

Usage:
    .venv\\Scripts\\python.exe run_async_experiments.py --workers 4
    .venv\\Scripts\\python.exe run_async_experiments.py --resume runs/async_exp_<ts>
    .venv\\Scripts\\python.exe run_async_experiments.py --only straggler --smoke   # quick check
Writes runs/async_exp_<timestamp>/<experiment>_<level>_<mode>_seed<s>.json and
manifest.json (all run configurations and batch parallelism).
"""
import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from run_ablation import DATA_CSV, ROOT, summarize

SEEDS = [42, 43, 44]
NO_PRIVACY = dict(use_dp=False, use_quantization=False, use_encryption=False)
CKKS = dict(use_dp=True, use_quantization=False, use_encryption=True, encryption_scheme="ckks")
EVAL_EVERY = 5
BASE_UPLINK_MBPS = 5.0
SYNC_TIMEOUT_S = 1.5

STRAGGLER_DELAYS = [0.6, 2.0, 5.0, 10.0]
DROPOUT_PROBS = [0.0, 0.1, 0.2, 0.3]
BANDWIDTHS_MBPS = [5.0, 20.0, 50.0, 100.0]


def experiment_jobs():
    """(name, experiment, level, mode, overrides, seed) for every run."""
    jobs = []
    for mode in ("sync", "async"):
        for s in SEEDS:
            for d in STRAGGLER_DELAYS:
                jobs.append((f"straggler_{d:g}_{mode}_seed{s}", "straggler", d, mode,
                             dict(NO_PRIVACY, slow_extra_delay_s=d, uplink_mbps=BASE_UPLINK_MBPS), s))
            for p in DROPOUT_PROBS:
                jobs.append((f"dropout_{p:g}_{mode}_seed{s}", "dropout", p, mode,
                             dict(NO_PRIVACY, dropout_prob=p, sync_timeout_s=SYNC_TIMEOUT_S,
                                  uplink_mbps=BASE_UPLINK_MBPS), s))
            for b in BANDWIDTHS_MBPS:
                jobs.append((f"bandwidth_{b:g}_{mode}_seed{s}", "bandwidth", b, mode,
                             dict(CKKS, uplink_mbps=b), s))
    return jobs


def extra_metrics(result: dict, mode: str) -> dict:
    """Asynchrony-specific metrics, computed the same way for both engines."""
    hist = result["update_history"]
    if mode == "async":
        failed = result.get("failed_history", [])
        stale = np.array([u["staleness"] for u in hist], dtype=float)
        behind = np.array([u["versions_behind"] for u in hist], dtype=float)
        per_client = Counter(u["district"] for u in hist)
        return {
            "attempts": result["attempts"],
            "applied_updates": len(hist),
            "lost_updates": len(failed),
            "late_updates": 0,
            "rounds_or_versions": len(hist),
            "rounds_hit_deadline": 0,
            "mean_staleness": float(stale.mean()),
            "p95_staleness": float(np.percentile(stale, 95)),
            "max_staleness": int(stale.max()),
            "mean_versions_behind": float(behind.mean()),
            "applied_per_client": dict(per_client),
            "energy_j": float(sum(u["energy_j"] for u in hist) + sum(f["energy_j"] for f in failed)),
        }
    ok = np.array([r["client_ok"] for r in hist], dtype=bool)
    lost = np.array([r["client_lost"] for r in hist], dtype=bool)
    late = np.array([r["client_late"] for r in hist], dtype=bool)
    districts = result.get("districts")
    per_client = {districts[i] if districts else str(i): int(ok[:, i].sum()) for i in range(ok.shape[1])}
    return {
        "attempts": int(ok.size),
        "applied_updates": int(ok.sum()),
        "lost_updates": int(lost.sum()),
        "late_updates": int(late.sum()),
        "rounds_or_versions": len(hist),
        "rounds_hit_deadline": int((~ok.all(axis=1)).sum()),
        "rounds_no_update": int((~ok.any(axis=1)).sum()),
        "mean_staleness": 0.0,
        "p95_staleness": 0.0,
        "max_staleness": 0,
        "mean_versions_behind": 0.0,
        "applied_per_client": per_client,
        "energy_j": float(sum(r["energy_j"] for r in hist)),
    }


def run_one(name, experiment, level, mode, overrides, seed, out_dir):
    import torch

    torch.set_num_threads(1)  # one core per worker, as in the main study
    from asyncfl.async_engine import run_async
    from asyncfl.config import ExperimentConfig
    from asyncfl.data import load_federated_dataset
    from asyncfl.sync_engine import run_sync

    base = ExperimentConfig()
    dataset = load_federated_dataset(
        str(DATA_CSV), samples_per_client=base.samples_per_client,
        test_size=base.test_size, seed=base.seed, probe_size=base.probe_size,
    )
    config = replace(base, seed=seed, eval_every=EVAL_EVERY, **overrides)
    np.random.seed(seed)
    t0 = time.perf_counter()
    result = (run_async if mode == "async" else run_sync)(dataset, config)
    wall = time.perf_counter() - t0
    result["districts"] = [c.district for c in dataset.clients]
    record = {
        "name": name, "experiment": experiment, "level": level, "mode": mode, "seed": seed,
        "wall_s": wall, "config": asdict(config),
        "summary": {**summarize(result, mode), **extra_metrics(result, mode)},
        "eval_history": result["eval_history"],
    }
    if mode == "async":
        record["updates"] = [
            {k: u[k] for k in ("client_id", "district", "staleness", "versions_behind", "elapsed_s")}
            for u in result["update_history"]]
        record["lost"] = [{k: f[k] for k in ("client_id", "district", "elapsed_s")}
                          for f in result.get("failed_history", [])]
    else:
        record["rounds"] = [
            {k: r[k] for k in ("round", "round_time_s", "elapsed_s", "client_ok", "client_lost", "client_late")}
            for r in result["update_history"]]
    (Path(out_dir) / f"{name}.json").write_text(json.dumps(record))
    s = record["summary"]
    return (f"{name}: acc={s['accuracy']:.4f} time={s['total_time_s']:.1f}s "
            f"applied={s['applied_updates']} lost={s['lost_updates']} (wall {wall:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", help="existing output dir: run only missing jobs")
    ap.add_argument("--only", choices=["straggler", "dropout", "bandwidth"])
    ap.add_argument("--smoke", action="store_true",
                    help="pipeline check: 40 attempts, seed 42, first and last level only")
    args = ap.parse_args()

    jobs = experiment_jobs()
    if args.only:
        jobs = [j for j in jobs if j[1] == args.only]
    if args.smoke:
        levels = {"straggler": (0.6, 10.0), "dropout": (0.0, 0.3), "bandwidth": (5.0, 100.0)}
        jobs = [(n, e, l, m, dict(ov, total_updates=40, sync_rounds=8), s)
                for n, e, l, m, ov, s in jobs if s == 42 and l in levels[e]]
    out_dir = Path(args.resume) if args.resume else \
        ROOT / "runs" / f"async_exp{'_smoke' if args.smoke else ''}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (out_dir / f"{j[0]}.json").exists()]
    manifest = out_dir / "manifest.json"
    batches = json.loads(manifest.read_text())["batches"] if manifest.exists() else []
    batches.append({"started": time.strftime("%Y-%m-%d %H:%M:%S"), "workers": args.workers,
                    "jobs": [j[0] for j in todo]})
    manifest.write_text(json.dumps({
        "seeds": SEEDS, "eval_every": EVAL_EVERY, "sync_timeout_s": SYNC_TIMEOUT_S,
        "straggler_delays_s": STRAGGLER_DELAYS, "dropout_probs": DROPOUT_PROBS,
        "bandwidths_mbps": BANDWIDTHS_MBPS, "batches": batches,
        "jobs": {n: {"experiment": e, "level": l, "mode": m, "overrides": ov, "seed": s}
                 for n, e, l, m, ov, s in jobs},
    }, indent=1))
    print(f"Running {len(todo)} jobs -> {out_dir}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, *j, str(out_dir)) for j in todo]
        for f in as_completed(futs):
            print("  " + f.result(), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
