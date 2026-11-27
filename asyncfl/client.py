"""Local client training/eval logic, shared by both the synchronous (FedAvg) and
asynchronous (FedAsync) engines. Parameters are represented as Flower's NDArrays
(List[np.ndarray]) convention (flwr.common.NDArrays) throughout, so this code stays
interoperable with real flwr.client.NumPyClient / flwr.common parameter utilities.
"""
import copy
import time
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import ClientData
from .model import CropLSTM, get_ndarrays, set_ndarrays

NDArrays = List[np.ndarray]


@dataclass
class DeviceProfile:
    """Simulated heterogeneous edge-device capability (report §1.3: "some [devices]
    consume huge power and have a huge computational time, ... some ... are faster")."""

    name: str
    extra_delay_s: float  # simulated additional compute+network latency per local update
    local_epochs: int


class LocalClient:
    def __init__(self, data: ClientData, input_size: int, num_classes: int,
                 lr: float, batch_size: int, device_profile: DeviceProfile, device: str = "cpu"):
        self.data = data
        self.lr = lr
        self.batch_size = batch_size
        self.profile = device_profile
        self.device = device
        self.template = CropLSTM(input_size=input_size, num_classes=num_classes)

    @property
    def num_examples(self) -> int:
        return len(self.data.y)

    def train_one_update(self, global_ndarrays: NDArrays) -> Tuple[NDArrays, int, float, float]:
        """Runs local_epochs of training starting from global_ndarrays.
        Returns (updated_ndarrays, num_examples, mean_loss, wall_seconds)."""
        t0 = time.perf_counter()
        model = copy.deepcopy(self.template).to(self.device)
        set_ndarrays(model, global_ndarrays)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()
        ds = TensorDataset(torch.tensor(self.data.X), torch.tensor(self.data.y))
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        model.train()
        total_loss, n_batches = 0.0, 0
        for _ in range(self.profile.local_epochs):
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()
                total_loss += float(loss.item())
                n_batches += 1

        # Simulated device/network delay added to the *logical* timeline (report §1.3:
        # heterogeneity in compute time & network stability across edge devices). This is
        # bookkeeping only, not a real sleep, so experiments stay fast and deterministic —
        # both engines use the same idealized per-client-duration timing model, so Async
        # vs Sync differ only in *scheduling policy* (non-blocking vs barrier), not in
        # incidental thread-contention noise.
        measured_compute_s = time.perf_counter() - t0
        wall_seconds = measured_compute_s + self.profile.extra_delay_s
        mean_loss = total_loss / max(1, n_batches)
        return get_ndarrays(model), self.num_examples, mean_loss, wall_seconds


@torch.no_grad()
def evaluate_global(ndarrays: NDArrays, input_size: int, num_classes: int,
                     X: np.ndarray, y: np.ndarray, device: str = "cpu") -> dict:
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    model = CropLSTM(input_size=input_size, num_classes=num_classes).to(device)
    set_ndarrays(model, ndarrays)
    model.eval()
    pred = torch.argmax(model(torch.tensor(X).to(device)), dim=1).cpu().numpy()
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f),
    }
