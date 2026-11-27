from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class DeviceProfileSpec:
    name: str
    extra_delay_s: float
    local_epochs: int
    power_w: float  # simulated device power draw, for the energy proxy


DEFAULT_PROFILES: List[DeviceProfileSpec] = [
    DeviceProfileSpec(name="fast", extra_delay_s=0.05, local_epochs=5, power_w=2.5),
    DeviceProfileSpec(name="medium", extra_delay_s=0.25, local_epochs=4, power_w=1.5),
    DeviceProfileSpec(name="slow", extra_delay_s=0.60, local_epochs=3, power_w=0.8),
]


@dataclass
class ExperimentConfig:
    seed: int = 42
    samples_per_client: int = 1000
    test_size: float = 0.2
    lr: float = 0.001
    batch_size: int = 32

    # FedAsync staleness-weighting hyperparameters (report §4.2.3), adapted from FedAsync's
    # polynomial staleness family (Xie, Koyejo & Gupta, 2019):
    #   alpha(t) = alpha0 / (1 + beta * tau)
    alpha0: float = 0.5
    beta: float = 0.5

    # Divergence-aware extension: tested and found to HURT accuracy (down-weighting
    # non-representative districts discards real regional diversity rather than
    # filtering noise). Kept in the codebase as a documented negative result; disabled
    # by default. See ewealth.py for the actual methodological contribution.
    use_divergence_weighting: bool = False
    gamma: float = 1.0

    # Anytime-valid e-process reliability weighting (this thesis's methodological
    # contribution — see ewealth.py). Maintains a per-client "wealth" via a fixed-stake
    # betting scheme on whether each update improves loss on a held-out server probe set.
    # Under the null hypothesis that a client's updates provide no systematic improvement,
    # wealth is a nonnegative martingale started at 1, so Ville's inequality gives an
    # anytime-valid guarantee: P(sup_t wealth_i(t) >= 1/delta) <= delta, for any delta,
    # valid at any stopping time — i.e., a formally bounded false-discovery rate on
    # "this client is genuinely helpful", regardless of the unpredictable arrival schedule.
    # Wealth (clipped) multiplies the staleness-weighted alpha as a reliability factor.
    use_ewealth_weighting: bool = True
    ewealth_lambda: float = 0.2     # fixed bet fraction (predictable, not data-dependent)
    ewealth_scale: float = 0.05     # normalizes raw probe-loss delta into payoff in [-1, 1]
    ewealth_floor: float = 0.2      # min reliability multiplier (never fully zero out a client)
    ewealth_cap: float = 2.0        # max reliability multiplier
    probe_size: int = 150           # server-held probe set size, carved out of train data,
    # disjoint from both client partitions and the final test set

    total_updates: int = 750     # total async server-side aggregation events
    sync_rounds: int = 150       # total_updates / num_clients, kept comparable
    eval_every: int = 25         # evaluate global model every N updates/rounds

    use_dp: bool = True
    dp_clip_norm: float = 1.0
    dp_noise_multiplier: float = 0.05

    use_quantization: bool = True
    use_encryption: bool = True  # encrypt each update before transmission (scheme below)
    encryption_scheme: str = "ckks"  # "ckks" (proposed system: CKKS HE via TenSEAL) or "aes" (AES-256-GCM comparison variant)

    # Simulated client uplink bandwidth. None = no transmission-time model (payload size
    # only affects the energy proxy); a value adds size_bytes*8/(Mbps*1e6) seconds to
    # every update's latency, so HE ciphertext expansion and quantization show up in time.
    uplink_mbps: Optional[float] = None

    # --- Asynchrony experiments (straggler / dropout sweeps). Defaults reproduce the
    # original behaviour exactly. ---
    # Override of the "slow" device class's additional per-update delay (seconds).
    # None = use DEFAULT_PROFILES (0.60 s). Fast and medium classes are never changed.
    slow_extra_delay_s: Optional[float] = None
    # Probability that a client's update attempt is lost (device drops off / report never
    # arrives). The client still spends the attempt's full compute+crypto+upload time,
    # learns of the failure when no acknowledgement comes back, and immediately retries.
    # Draws come from a per-client generator seeded by (seed, client id), independent of
    # the training/DP random streams.
    dropout_prob: float = 0.0
    # Synchronous round deadline (seconds of simulated time). None = wait for every
    # client (original FedAvg barrier). With a deadline, the server closes the round at
    # the deadline whenever a report is missing or late, and averages the reports it has.
    sync_timeout_s: Optional[float] = None

    device: str = "cpu"


def resolve_profiles(config: "ExperimentConfig") -> List[DeviceProfileSpec]:
    """Device profiles for a run: DEFAULT_PROFILES with the optional slow-class delay
    override applied. Assigned round-robin to clients in district order."""
    if config.slow_extra_delay_s is None:
        return list(DEFAULT_PROFILES)
    return [
        DeviceProfileSpec(p.name, config.slow_extra_delay_s, p.local_epochs, p.power_w)
        if p.name == "slow" else p
        for p in DEFAULT_PROFILES
    ]
