"""Anytime-valid e-process reliability weighting for FedAsync aggregation.

This is the thesis's methodological contribution on top of the (properly cited, §4.2.3)
FedAsync staleness weighting. It answers a different question than staleness does:
staleness asks "how out-of-date is this update," this asks "has this specific client's
track record shown its updates are actually worth trusting" — and gives that trust score
a formal statistical guarantee instead of a heuristic.

Construction (testing-by-betting / e-process, Shafer & Vovk; Ramdas et al.):

For client i, maintain wealth K_i(t), K_i(0) = 1. At each of client i's updates, before
committing it, evaluate a bounded payoff X_t in [-1, 1]: whether applying this update
(at its staleness-weighted alpha) would improve loss on a server-held probe set the
client never trained on. Bet a FIXED, non-data-dependent fraction lambda of current
wealth on "this update helps":

    K_i(t) = K_i(t-1) * (1 + lambda * X_t)

Why this is a valid e-process: under the null hypothesis H0 "client i's updates provide
no systematic improvement" (E[X_t | history] = 0), and because lambda is fixed (hence
predictable — chosen without seeing X_t), we get E[K_i(t) | history] = K_i(t-1). So
K_i(t) is a nonnegative MARTINGALE under H0, K_i(0)=1. By Ville's maximal inequality:

    P( sup_t K_i(t) >= 1/delta ) <= delta,  for any delta in (0,1),

and this holds at ANY stopping time — i.e., regardless of when or in what unpredictable
order client updates arrive, which is exactly the source of uncertainty in async FL.
Large sustained wealth is therefore statistically validated evidence (at a controlled,
anytime-valid error rate) that a client is genuinely helpful, not an artifact of when we
happened to check. Wealth (clipped) is used as a reliability multiplier on the existing
staleness-weighted alpha.

Boundedness note: X_t in [-1,1] and lambda in [-1,1] together guarantee
1 + lambda*X_t >= 0 always, so wealth can never go negative.
"""
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import torch
from torch import nn

from .model import CropLSTM, set_ndarrays

NDArrays = List[np.ndarray]


@torch.no_grad()
def probe_loss(ndarrays: NDArrays, input_size: int, num_classes: int,
                probe_X: np.ndarray, probe_y: np.ndarray, device: str = "cpu") -> float:
    model = CropLSTM(input_size=input_size, num_classes=num_classes).to(device)
    set_ndarrays(model, ndarrays)
    model.eval()
    logits = model(torch.tensor(probe_X).to(device))
    loss = nn.functional.cross_entropy(logits, torch.tensor(probe_y).to(device))
    return float(loss.item())


@dataclass
class EWealthTracker:
    n_clients: int
    lam: float = 0.5
    scale: float = 0.05
    floor: float = 0.2
    cap: float = 2.0
    wealth: Dict[int, float] = field(init=False)

    def __post_init__(self):
        self.wealth = {i: 1.0 for i in range(self.n_clients)}

    def evaluate_and_update(
        self, client_id: int, global_ndarrays: NDArrays, candidate_ndarrays: NDArrays,
        input_size: int, num_classes: int, probe_X: np.ndarray, probe_y: np.ndarray,
        device: str = "cpu",
    ) -> Dict[str, float]:
        """Computes the payoff of applying this client's candidate update (vs. keeping
        the current global model) on the server probe set, updates that client's wealth
        via the fixed-stake betting rule, and returns a clipped reliability multiplier
        to apply on top of the existing staleness-weighted alpha."""
        loss_before = probe_loss(global_ndarrays, input_size, num_classes, probe_X, probe_y, device)
        loss_after = probe_loss(candidate_ndarrays, input_size, num_classes, probe_X, probe_y, device)
        raw = loss_before - loss_after  # positive = candidate update reduced probe loss (helped)
        payoff = float(np.clip(raw / self.scale, -1.0, 1.0))

        prev_wealth = self.wealth[client_id]
        new_wealth = prev_wealth * max(0.0, 1.0 + self.lam * payoff)
        self.wealth[client_id] = new_wealth

        # Map wealth -> multiplier via a smooth, bounded squashing function rather than
        # hard-clipping the raw wealth: a martingale under H0 has no natural ceiling, so
        # direct clipping saturates almost immediately (multiplier pinned at `cap` for
        # most of training) and stops being informative. log(wealth) grows/shrinks
        # unboundedly but smoothly; a sigmoid of it stays bounded in (floor, cap) and
        # only approaches the extremes gradually. wealth=1 (start) maps to the midpoint.
        log_wealth = np.log(max(new_wealth, 1e-6))
        sig = 1.0 / (1.0 + np.exp(-log_wealth))
        multiplier = float(self.floor + (self.cap - self.floor) * sig)
        return {
            "payoff": payoff,
            "loss_before": loss_before,
            "loss_after": loss_after,
            "wealth": new_wealth,
            "multiplier": multiplier,
        }
