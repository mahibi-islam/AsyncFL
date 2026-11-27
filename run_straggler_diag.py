"""Per-class diagnostic for the straggler experiment: reruns the 10 s straggler case
(seed 42, Sync and Async, no privacy) with the same settings as run_async_experiments.py
and keeps the final model's test predictions, to check which crops asynchronous
training loses when the slow district (Sangli) contributes few updates.

Usage:
    .venv\\Scripts\\python.exe run_straggler_diag.py
Writes runs/straggler_diag_<timestamp>/diag_straggler10_{sync,async}_seed42.json
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from run_ablation import DATA_CSV, ROOT
from run_async_experiments import BASE_UPLINK_MBPS, EVAL_EVERY, NO_PRIVACY


def run(mode, delay, seed, out_dir):
    import torch

    torch.set_num_threads(1)
    from asyncfl.async_engine import run_async
    from asyncfl.config import ExperimentConfig
    from asyncfl.data import load_federated_dataset
    from asyncfl.model import CropLSTM, set_ndarrays
    from asyncfl.sync_engine import run_sync

    base = ExperimentConfig()
    ds = load_federated_dataset(str(DATA_CSV), samples_per_client=base.samples_per_client,
                                test_size=base.test_size, seed=base.seed, probe_size=base.probe_size)
    cfg = replace(base, seed=seed, eval_every=EVAL_EVERY, slow_extra_delay_s=delay,
                  uplink_mbps=BASE_UPLINK_MBPS, **NO_PRIVACY)
    np.random.seed(seed)
    res = (run_async if mode == "async" else run_sync)(ds, cfg)
    model = CropLSTM(input_size=ds.input_size, num_classes=ds.num_classes)
    set_ndarrays(model, res["final_ndarrays"])
    model.eval()
    with torch.no_grad():
        pred = torch.argmax(model(torch.tensor(ds.test_X)), dim=1).numpy()
    rec = {"mode": mode, "delay": delay, "seed": seed, "config": asdict(cfg),
           "final_accuracy": res["eval_history"][-1]["accuracy"],
           "test_y": ds.test_y.tolist(), "test_pred": pred.tolist(), "class_names": ds.class_names}
    (Path(out_dir) / f"diag_straggler{delay:g}_{mode}_seed{seed}.json").write_text(json.dumps(rec))
    return f"{mode}: acc={rec['final_accuracy']:.4f}"


if __name__ == "__main__":
    out = ROOT / "runs" / f"straggler_diag_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as ex:
        for r in ex.map(run, ["sync", "async"], [10.0, 10.0], [42, 42], [str(out)] * 2):
            print(r, flush=True)
    print("DONE", out, flush=True)
