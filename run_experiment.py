"""Entry point: loads the dataset, runs both the Async-FL (FedAsync) and Sync-FL
(FedAvg) engines, saves metrics JSON, and renders the comparison dashboard.

Usage:
    .venv\\Scripts\\python.exe run_experiment.py
"""
import json
import time
from pathlib import Path

from asyncfl.async_engine import run_async
from asyncfl.config import ExperimentConfig
from asyncfl.data import load_federated_dataset
from asyncfl.plots import build_dashboard
from asyncfl.sync_engine import run_sync

ROOT = Path(__file__).parent
DATA_CSV = ROOT / "data" / "raw" / "crop_and_fertilizer.csv"


def strip_ndarrays(result: dict) -> dict:
    return {k: v for k, v in result.items() if k != "final_ndarrays"}


def main():
    config = ExperimentConfig()
    print(f"[1/4] Loading & partitioning dataset from {DATA_CSV} ...")
    dataset = load_federated_dataset(
        str(DATA_CSV), samples_per_client=config.samples_per_client,
        test_size=config.test_size, seed=config.seed, probe_size=config.probe_size,
    )
    print(f"      {len(dataset.clients)} clients (districts): {[c.district for c in dataset.clients]}")
    print(f"      input_size={dataset.input_size} num_classes={dataset.num_classes}")
    print(f"      test set size={len(dataset.test_y)}, probe set size={len(dataset.probe_y)}")

    print("[2/4] Running Async-FL (FedAsync, staleness-weighted, non-blocking)...")
    t0 = time.perf_counter()
    async_result = run_async(dataset, config)
    print(f"      done in {time.perf_counter() - t0:.1f}s wall / "
          f"simulated total_time={async_result['total_time_s']:.1f}s, "
          f"final eval={async_result['eval_history'][-1]}")

    print("[3/4] Running Sync-FL (FedAvg baseline, barrier-synchronized)...")
    t0 = time.perf_counter()
    sync_result = run_sync(dataset, config)
    print(f"      done in {time.perf_counter() - t0:.1f}s wall / "
          f"simulated total_time={sync_result['total_time_s']:.1f}s, "
          f"final eval={sync_result['eval_history'][-1]}")

    run_dir = ROOT / "runs" / time.strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    with open(run_dir / "async_result.json", "w") as f:
        json.dump(strip_ndarrays(async_result), f, indent=2)
    with open(run_dir / "sync_result.json", "w") as f:
        json.dump(strip_ndarrays(sync_result), f, indent=2)

    print("[4/4] Building comparison dashboard...")
    build_dashboard(async_result, sync_result, str(run_dir / "dashboard.png"))
    print(f"Done. Results written to {run_dir}")


if __name__ == "__main__":
    main()
