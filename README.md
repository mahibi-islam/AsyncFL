# AsyncFL — Async-FL crop prediction simulation

A runnable simulation of the **Privacy-Enhanced Asynchronous Federated Learning
(FedAsync)** framework described in the thesis report (§4.1–§4.2), built with
`flwr`'s NDArrays/aggregation conventions, PyTorch, and a custom non-blocking
async engine (see "Why not flwr's built-in Strategy/ServerApp" below).

## What this is

- **Dataset**: `data/raw/crop_and_fertilizer.csv` (Western Maharashtra crop &
  fertilizer dataset — District_Name, Soil_color, Nitrogen, Phosphorus,
  Potassium, pH, Rainfall, Temperature, Crop, Fertilizer). Each district
  (Kolhapur, Pune, Sangli, Satara, Solapur) is one FL client — a natural
  non-IID partition. Each client's local set is standardized to a fixed size
  (`samples_per_client`, default 1000) via random oversampling, per report §4.1.1.
- **Model**: single-layer LSTM (64 units) → Dense(128, dropout 0.2) →
  Dense(64, dropout 0.4) → softmax over 16 crop classes, Adam(lr=1e-3),
  cross-entropy — architecture per report §4.2.1.
- **Async-FL engine** (`asyncfl/async_engine.py`) — the core deliverable —
  implements FedAsync exactly as specified in report §4.2.3:
  ```
  tau = t_current - t_client_last_update - 1
  alpha(t) = alpha0 / (1 + beta * tau)
  W_new = (1 - alpha(t)) * W_old + alpha(t) * W_client
  ```
  applied the instant any client's update is ready — no client ever waits for
  another.
- **Sync-FL baseline** (`asyncfl/sync_engine.py`) — barrier-synchronized FedAvg
  for comparison, using Flower's own `flwr.server.strategy.aggregate.aggregate`
  (the real weighted-average implementation of report §4.2.2's global objective).
- **Privacy/energy mechanisms** (`asyncfl/privacy.py`) — real implementations,
  not placeholders: local DP (clip + Gaussian noise on the *update delta*),
  quantization (float16 cast before "transmission", restored after), and two
  interchangeable encryption schemes selected by `ExperimentConfig.encryption_scheme`:
  - `"ckks"` — real CKKS homomorphic encryption via TenSEAL (N=8192, coeff
    moduli [60,40,40,60], scale 2^40). Used by the ablation's HE rows
    (C4, C5, S1, S5).
  - `"aes"` — AES-256-GCM with a fresh 96-bit nonce per message. Used by the
    ablation's AES rows (S2, S3) and the default in `config.py`.

  Each update is encrypted, serialized, decrypted and its wall time measured;
  the staleness-weighted aggregation runs on the decrypted values (homomorphic
  aggregation is not implemented).

## Why not flwr's built-in Strategy/ServerApp for the async engine

Flower's high-level simulation API (`ServerApp`/`ClientApp`/`FedAvg` and
friends) is fundamentally **round-synchronous**: a `Strategy` waits for a
configured number of clients to report before it aggregates. That can express
Sync-FL directly (see `sync_engine.py`, which uses Flower's own aggregation
primitive), but it cannot express "the server updates the instant any one
client's update lands, and no client ever waits for another" — the actual
mechanism the report specifies for Async-FL. There also isn't a stable,
Windows-friendly `flwr` simulation runtime for this (it's Ray-based, and Ray's
Windows support is limited).

So the async engine is a custom, lightweight **discrete-event simulation**
(`asyncfl/async_engine.py`): a min-heap of (PULL, ARRIVAL) events per client,
ordered by simulated time. Local training is real (actual PyTorch gradient
steps on real data), but the *scheduling* — who trains when, how long it takes,
and how much staleness a returning update carries — is driven by the event
queue rather than real OS threads. This was a deliberate fix during
development: an earlier real-multithreaded version suffered from Python GIL
contention that inflated Async-FL's measured time relative to Sync-FL's
idealized "max of sequential per-client times" model, which wasn't a fair
comparison. The event-simulation approach uses the *same* per-client duration
model (`asyncfl/client.py`: real measured compute time + a simulated
per-device extra delay) for both engines, so Async vs Sync differ only in
**scheduling policy** (non-blocking vs barrier), which is the thing the thesis
is actually about. Parameters are passed around as Flower's NDArrays
(`List[np.ndarray]`) throughout, so the code stays interoperable with real
`flwr.client`/`flwr.common` utilities if this is later wired up for genuine
multi-process/multi-machine deployment.

## Known bug fixed during development

The DP step originally clipped the **entire absolute weight vector** to
`clip_norm` before adding noise, rather than clipping the **update delta**
(trained weights minus the pulled global weights). Since a full LSTM+dense
weight vector's L2 norm is far larger than `clip_norm=1.0`, this silently
crushed every local update toward zero on every round, and both engines
converged to a degenerate single-class predictor (confirmed: 903/903 test
predictions were the same class). Fixed to clip/noise `updated - global`, per
report §1.4 ("noise to clipped gradients") and standard DP-SGD practice; after
the fix, predictions span multiple classes and accuracy is in a plausible
range for a small simulation budget.

## Running it

```
.venv\Scripts\python.exe run_experiment.py
```

Writes `runs/<timestamp>/{async_result.json, sync_result.json, dashboard.png}`.
Hyperparameters (staleness weighting `alpha0`/`beta`, total updates/rounds,
device profiles, DP/quantization settings) are in `asyncfl/config.py`.

## Ablation study

```
.venv\Scripts\python.exe run_ablation.py
```

Runs C1 Sync/no privacy, C2 Async/no privacy, C3 +DP, C4 +DP+HE (real CKKS via
TenSEAL), C5 +DP+HE+quantization, plus the Sync mirrors S4 (+DP), S5 (+DP+HE) and
S1 (full stack), and the S2/S3 AES-256-GCM variants — 3 seeds each, 8 runs in parallel (~20 min), with a 5 Mbps uplink model
(`ExperimentConfig.uplink_mbps`) so payload size shows up in latency. Writes per-run
JSON and `ablation_report.pdf` to `runs/ablation_<timestamp>/`; rebuild only the PDF
with `--report-only runs/ablation_<timestamp>`.

## Asynchrony experiments (straggler, dropout, bandwidth)

```
.venv\Scripts\python.exe run_async_experiments.py --workers 4
.venv\Scripts\python.exe async_figures.py runs\async_exp_<timestamp> ..\ThesisReport
```

`run_async_experiments.py` runs 72 jobs (3 experiments x 4 levels x Sync/Async x
seeds 42, 43, 44), about 75 minutes with 4 workers, and writes one JSON per run plus
`manifest.json` (every run's configuration and the batch parallelism) to
`runs/async_exp_<timestamp>/`. Add `--only straggler|dropout|bandwidth` to run one
experiment, `--resume <dir>` to finish an interrupted batch, and `--smoke` for a
two-minute pipeline check (40 attempts; its numbers are not results).

- **Straggler**: no privacy; the slow device class's extra delay is 0.6, 2, 5, 10 s
  (`ExperimentConfig.slow_extra_delay_s`); fast/medium classes unchanged.
- **Dropout**: no privacy; each update attempt is lost with probability 0, 0.1, 0.2,
  0.3 (`dropout_prob`), drawn from a per-client stream seeded by (seed, client).
  Sync closes a round at a 1.5 s deadline (`sync_timeout_s`) when a report is
  missing or late. Both methods get 750 update *attempts*.
- **Bandwidth**: DP + CKKS (= C4 async / S5 sync) at 5, 20, 50, 100 Mbps.

`async_figures.py` builds `images/gen/async_{straggler,dropout,bandwidth}.pdf`,
the table rows `generated/tab_async_*.tex`, the number macros
`generated/numbers_async.tex` and `summary_all_runs.csv` (one row per seed-paired run).
All times are *simulated* wall-clock times (measured compute and crypto time + modelled
device delay + payload/bandwidth); each run's laptop execution time is stored
separately as `wall_s` and is not used in any result.

## Privacy attacks (MIA, AIA, PIA)

```
.venv\Scripts\python.exe run_attacks.py --workers 12
```

Trains C1, C2, C3, C5, S1 and two stronger-DP variants (D1: noise x0.1, D2: x0.2), 3 seeds
each (~20 min with 12 workers), then attacks every final model: membership inference
(threshold + combined attacks on the global model), attribute inference of Soil_color
(model inversion vs no-model baselines) and property inference by the honest-but-curious
server (meta-classifier on decrypted updates: is a client's data mostly Black soil?).
See `asyncfl/attacks.py` for the threat model. Writes per-run JSON to
`runs/attacks_<timestamp>/`, figures (PDF + PNG) to `../Attack/`, and the results report to
`../Attack_Results_Report.pdf`; rebuild both with `--report-only runs/attacks_<timestamp>`.

## Layout

```
asyncfl/
  data.py           # load CSV, partition by district, oversample, tensorize
  model.py          # CropLSTM + NDArrays <-> state_dict helpers
  client.py         # local training/eval, simulated device profiles
  config.py         # ExperimentConfig + DeviceProfileSpec defaults
  privacy.py        # DP clip+noise, quantization, AES-256-GCM, CKKS (TenSEAL)
  async_engine.py   # FedAsync — discrete-event, staleness-weighted (core)
  sync_engine.py    # FedAvg baseline — barrier-synchronized, uses flwr.aggregate
  plots.py          # Async vs Sync comparison dashboard
  ablation_report.py # ablation tables + charts -> PDF
  attacks.py        # MIA / AIA / PIA privacy attacks
  attack_report.py  # attack figures + results PDF
run_experiment.py    # entry point
run_ablation.py      # ablation study entry point
run_async_experiments.py # straggler / dropout / bandwidth experiments
async_figures.py     # figures, tables, macros for those experiments
run_attacks.py       # privacy-attack study entry point
data/raw/            # dataset CSV
runs/                # experiment outputs (JSON metrics + dashboard PNG)
```

## Honest limitations

- This is a **single-machine simulation**, not a distributed deployment —
  "async" here means non-blocking *scheduling logic* verified via a
  discrete-event model, not real network sockets between real devices.
- Energy and per-update latency are **simulated proxies** (device power
  profile × measured compute time + 0.02 J per KB transmitted; latency =
  measured compute and encryption time + simulated device delay + payload /
  uplink bandwidth), not hardware measurements — useful for relative Async-vs-Sync comparison,
  not absolute Joule/ms figures.
- CKKS is used to encrypt and decrypt updates, but aggregation is done on the
  decrypted values, so the server still sees individual updates — the
  "curious aggregator" protection HE could offer is not realized here.
- Accuracy is bounded by the small simulation budget (`total_updates`/
  `sync_rounds` in `config.py`); raise these for a more fully-converged model.
