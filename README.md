# NeuroAudio

Event-driven audio classification on **ESC-50**, comparing a conventional ANN
baseline with a spiking neural network (SNN) fed by several spike encoders —
same audio, same features, same splits, same evaluation code.

Implements the NeuroAudio solution architecture (`uploads/NeuroAudio.md`):
preprocessing → features → spike encoding → ANN/SNN → classification →
evaluation → NeuroBench-style export, plus streaming simulation, checkpointed
inference and a CLI.

> **Scope note.** Everything here runs on CPU with PyTorch/snnTorch. Spike
> counts, firing rates, neuron updates and synaptic operations are reported as
> *activity* counters — they are **not** energy measurements, and no energy
> figure is claimed anywhere.

---

## Quick start

```bash
pip install -e ".[snn,viz]"            # numpy/scipy/torch/torchaudio/librosa/soundfile/sklearn + snntorch, matplotlib
python tools/download_esc50.py --root data/esc50   # fetch the 2000 ESC-50 clips
neuroaudio train --arch snn --encoder latency --epochs 50 --data data/esc50
neuroaudio predict runs/<run_dir> sample.wav --top-k 5
neuroaudio evaluate runs/<run_dir> --data data/esc50 --all-splits
neuroaudio stream runs/<run_dir> clip.wav --window 2.0 --overlap 0.5
```

Python API (the four calls the spec asks for):

```python
import neuroaudio as na

model = na.AudioClassifier(architecture="snn", encoder="latency")
model.train(dataset="esc50", data_root="data/esc50", epochs=50)
print(model.evaluate().accuracy)

pred = na.AudioClassifier.load("runs/<run_dir>").predict("sample.wav")
print(pred.label, pred.confidence)
```

---

## Pipeline

| stage | module | notes |
|---|---|---|
| Dataset | `_core/data/dataset.py` | ESC-50 metadata as the single source of truth; official folds; `split.audit()` fails on any clip overlap |
| Preprocessing | `_core/audio/preprocessing.py` | mono, 22 050 Hz, peak normalisation (0.95), fixed 5.0 s pad/truncate |
| Features | `_core/audio/features.py` | log-Mel (default 64 × 216) or MFCC (40 × 216); `n_fft/hop/win = 512` |
| Encoding | `_core/encoding/encoders.py` | `rate`, `latency`, `population`, `delta`, `threshold` + Sensor2Spike adapter; fit on train only |
| ANN | `_core/models/ann.py` | MLP `input → 256 → 128 → 50` (optional CNN baseline); CE loss, val-based selection |
| SNN | `_core/models/snn.py` | Linear → LIF → Linear → LIF → readout LIF + rate decoder; BPTT with fast-sigmoid surrogate; snnTorch or native backend |
| Training | `_core/models/training.py` | AdamW + cosine schedule, early stopping on validation accuracy |
| Inference | `_core/inference/classifier.py` | one `predict()` path for files, arrays and stream windows; `manifest.json` + `model.pt` checkpoints |
| Streaming | `_core/inference/streaming.py` | overlapping windows, consensus, stability, per-window latency percentiles |
| Evaluation | `_core/evaluation/` | accuracy/precision/recall/F1/confusion, params & footprint, latency/throughput, SynOps/neuron updates |
| Export | `_core/export/neurobench.py` | NeuroBench-style JSON records (`energy: null` by design) |

`neuroaudio/api.py` is the public façade (`AudioClassifier`, `EvalResult`,
`DatasetRegistry`); everything under `_core` is internal.

---

## Split protocol (documented, no leakage)

Default ESC-50 protocol (`AudioClassifier.train(...)`):

| split | folds | clips |
|---|---|---|
| train | 1, 2, 3 | 1200 |
| val | 4 | 400 (model selection / early stopping) |
| test | 5 | 400 (touched once) |

* Validation and test are disjoint folds; `Split.audit()` raises if any clip ID
  appears twice.
* Feature statistics (z-score for the ANN), encoder ranges (`fit`) and SNN
  activity calibration are computed **from the training clips only**.
* `run_dir/dataset.json` + `manifest.json` record the exact protocol, fold
  numbers, encoder/feature configs, seeds and code-independent hyper-parameters.
* Because CPU-only training on 1200 clips is data-starved for spiking networks,
  `tools/run_fold_experiments.py` additionally provides the standard
  5-fold cross-validation protocol (train on 4 official folds, test on the
  held-out one) and reports mean ± std across folds.

---

## Spike encoding

All encoders share one interface:

```python
enc = na.build_encoder({"encoder": "latency", "steps": 100, "neurons_per_channel": 8})
enc.fit(train_features)          # (N, C, T) -> learns ranges from TRAIN only
spikes = enc.encode(features)    # (N, steps, neurons) uint8 {0,1}
enc.get_state() / na.encoder_from_state(state)   # checkpoint round-trip
```

| encoder | neurons / channel | code |
|---|---|---|
| `rate` | 1 | amplitude → firing rate (deterministic error diffusion or Poisson) |
| `latency` | `neurons_per_channel` (default 8) | Gaussian tuning curves, time-to-first-spike |
| `population` | `neurons_per_channel` (default 8) | Gaussian receptive-field population |
| `delta` | 2 | sigma-delta: up/down neurons on temporal changes |
| `threshold` | 1 | threshold crossing with refractory period |
| `sensor2spike` | varies | adapter over the third-party Sensor2Spike package (see below) |

`tools/verify_sensor2spike.py` runs every Sensor2Spike coder through the
interface and verifies `fit → encode → get_state → from_state` round-trips.

Measured on 4 ESC-50 clips (log-Mel 64 bands, 40 steps) — spike counts are
activity, not energy:

| encoder | width | spikes / clip |
|---|---|---|
| native `rate` | 64 | 1 405 |
| native `latency` (8/channel) | 512 | 512 |
| native `population` (8/channel) | 512 | 5 860 |
| native `delta` | 128 | 1 848 |
| native `threshold` | 64 | 58 |
| `sensor2spike` rate | 64 | 2 560 |
| `sensor2spike` latency | 1 024 | 40 960 |
| `sensor2spike` population | 1 024 | 25 598 |
| `sensor2spike` delta | 128 | 87 |
| `sensor2spike` threshold | 64 | 64 |

All ten round-trip exactly through `get_state()`/`encoder_from_state()`
(`runs/sensor2spike.json`).

### Sensor2Spike

[`sensor2spike`](https://github.com/katepallewarprathmesh-sketch/sensor2spike)
is an independent NumPy sensor-to-spike library (**not** an Innatera product).
It is integrated through the same stable encoder interface — install it
optionally (`pip install git+…/sensor2spike`) and select
`encoder="sensor2spike"` with `encoder_name=` one of its coders. The adapter
maps audio frames `(C, T)` to the package's `(samples, channels)` layout with
`fs = frames / duration`, `dt_ms = duration*1000/steps`, and fits ranges on the
training clips only.

### Innatera / Talamo (external, login-gated)

Innatera's Talamo SDK (Pulsar/SNN deployment: `talamo.pipeline.Pipeline`,
`IFEncoder`, `MaxRateDecoder`, `Snn`, `RoundAndClamp`, `pipe.to(Soc())`) is
documented in the **Innatera Dev Portal**, which requires a registered developer
account (`https://developer.innatera.com` redirects to `/login`; the `talamo`
package is not on PyPI). Nothing in this repository depends on it; the SNN
module is backend-agnostic (`snnTorch` or the native LIF) precisely so a Talamo
backend can be slotted in when credentials/weights are available.

---

## Neural models

**ANN (primary baseline)** — flattened log-Mel (13 824 dims) → Linear(256) → ReLU
→ Dropout → Linear(128) → ReLU → Dropout → Linear(50). Optional compact CNN
(`ANNConfig(kind="cnn")`) for a second baseline.

**SNN** — encoder spikes `(N, steps, F)` are sliced into `time_slices` channel
groups, fed through Linear → LIF → Linear → LIF → Linear → **readout LIF**
(LIF layers use snnTorch's `Leaky` with reset-by-subtraction, or an identical
native implementation with a fast-sigmoid surrogate gradient). Logits combine
the readout membrane (leaky integrator) with the readout spike rate:

```
out_mem ← β·out_mem + (1-β)·readout_current
rate    ← running mean of readout spikes
logits   = decode[0]·out_mem + decode[1]·rate        (decode is learned)
```

`SNNModel.calibrate_activity()` performs a data-dependent initialisation: it
bisects a per-layer weight scale so every LIF layer starts at a target firing
rate (~0.15, readout 0.10) on training spikes. A dense LIF stack is otherwise
either silent (zero gradient) or saturated (input-independent code); the
calibration result is frozen into the weights and stored in the checkpoint.

Membrane state is reset per sample, so batching never leaks state between
clips; `SNNModel.step()` exposes the same dynamics for streaming.

---

## Evaluation & metrics

Per split the report contains

* classification: accuracy, macro/weighted precision, recall, F1, per-class
  scores, confusion matrix (`runs/<run>/results/*.json`, `*_confusion.png`);
* cost: parameter count, weight footprint (MB), peak RSS, model-only latency
  and throughput (features/encoding measured separately);
* neuromorphic (SNN): encoder spikes/sample, spike density, mean firing rate,
  neuron updates, exact SynOps = Σ fan-in × input spikes, ANN-equivalent MACs
  and their ratio;
* training history (`history.json`, `*_training.png`).

Reports are exported to NeuroBench-style records (`runs/neurobench.json`) with
`measured.energy = null`.

---

## Streaming simulation

```python
res = na.AudioClassifier.load(run).stream("clip.wav", window_s=2.0, overlap=0.5)
res.consensus()        # (label, vote share)
res.stability()        # 1 - normalised label changes
res.latency_summary()  # mean/p50/p95/max per window (ms)
```

Windows are processed through the same path as whole-file inference; no
microphone or hardware is involved.

---

## Tests

```bash
pytest -q            # 74 tests: unit, integration, numerical, experimental
```

* **unit** — dataset loading/IDs/folds, resampling/padding/truncation,
  feature shapes, encoder output shapes & binarity, ANN/SNN forward dims,
  LIF state behaviour, decoding;
* **integration** — audio → features → encoding → model → prediction →
  checkpoint reload (bit-identical probabilities), ANN/SNN training, streaming;
* **numerical** — encoder and feature reproducibility, state round-trips,
  sample-independent membrane state, seed-repeatable training, rate bounds,
  NaN-safety;
* **experimental** — identical test samples across models, encoder comparison
  on the same features, metric consistency, profiling/energy-null rule,
  parameter budgets.

---

## Experiments

```bash
python tools/run_experiments.py --data data/esc50 --out runs       # protocol sweep
python tools/run_fold_experiments.py --data data/esc50 --out runs/folds   # 5-fold CV
python tools/verify_sensor2spike.py --data data/esc50              # adapter check
```

Artefacts: `runs/summary.json`, `runs/comparison.md`, `runs/neurobench.json`,
`runs/streaming.json`, `runs/sensor2spike.json`, `runs/folds/summary.json`,
`runs/folds/fold_table.md`, `runs/folds_population/summary.json`, plus one
directory per run.

---

## Results (CPU, this repository's runs)

### Default protocol — train folds 1-3 / val fold 4 / test fold 5

| run | arch | encoder | params | val acc | test acc | macro F1 | spikes/sample | mean FR | SynOps/MACs | infer ms/sample | train s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ann_logmel | ann | — | 1,781,106 | 0.312 | **0.253** | 0.212 | — | — | — | 0.055 | 17 |
| ann_logmel_seed1 | ann | — | 1,781,106 | 0.210 | **0.193** | 0.151 | — | — | — | 0.055 | 14 |
| ann_logmel_seed2 | ann | — | 1,781,106 | 0.263 | **0.212** | 0.166 | — | — | — | 0.055 | 14 |
| snn_delta | snn | delta | 15,735 | 0.037 | **0.022** | 0.003 | 3187 | 0.089 | 0.173 | 1.795 | 57 |
| snn_latency | snn | latency | 28,023 | 0.203 | **0.168** | 0.124 | 512 | 0.217 | 0.153 | 3.341 | 77 |
| snn_population | snn | population | 28,023 | 0.300 | **0.253** | 0.217 | 8103 | 0.241 | 0.353 | 1.210 | 446 |
| snn_rate | snn | rate | 13,687 | 0.145 | **0.120** | 0.078 | 1532 | 0.196 | 0.298 | 0.891 | 62 |
| snn_rate_seed1 | snn | rate | 13,687 | 0.098 | **0.095** | 0.052 | 1532 | 0.187 | 0.284 | 0.862 | 33 |
| snn_rate_seed2 | snn | rate | 13,687 | 0.085 | **0.083** | 0.035 | 1532 | 0.174 | 0.271 | 0.921 | 32 |
| snn_threshold | snn | threshold | 13,687 | 0.102 | **0.052** | 0.030 | 62 | 0.193 | 0.271 | 1.086 | 56 |

### 5-fold cross-validation over the official folds

| architecture | folds | held-out accuracy (mean ± std) | macro F1 (mean ± std) | parameters | train time (s) |
|---|---|---|---|---|---|
| ANN | 5 | 0.2505 ± 0.0230 | 0.2142 ± 0.0199 | 3,578,546 | 141 |
| SNN (`rate`) | 5 | 0.2115 ± 0.0276 | 0.1768 ± 0.0230 | 43,703 | 1540 |
| SNN (`population`) | 5 | **0.3025** ± 0.0409 | 0.2761 ± 0.0378 | 72,375 | 1432 |

**Reading the numbers.** At equal budget the population-coded SNN is on par with
to slightly ahead of the matched ANN while carrying ~2 % of its parameters; the
`rate`-coded SNN trails it, and `delta`/`threshold` codings do not have enough
informative events per 5 s clip in this CPU budget. Seed-to-seed spread
(~0.02-0.04 top-1) overlaps the ANN/SNN difference, so the honest claim is
*parity at a fraction of the parameters*, not a decisive accuracy win. SynOps
and firing rates quantify activity only — **no energy claim is made**.

Full tables, per-class scores, confusion matrices and training curves:
`runs/comparison.md`, `runs/folds/fold_table.md`, `runs/<run>/results/`.

---

## Repository layout

```
neuroaudio/
  api.py                 public façade (AudioClassifier, EvalResult, registry)
  cli.py                 console script: train/evaluate/predict/stream/info/encoders
  _core/
    data/                ESC-50 dataset, feature cache, splits
    audio/               preprocessing, log-Mel/MFCC features
    encoding/            spike encoders + Sensor2Spike adapter
    models/              LIF, ANN, SNN, training loops
    inference/           checkpointed pipeline, streaming
    evaluation/          metrics, profiling, reports & plots
    export/              NeuroBench-style records
tests/                   unit / integration / numerical / experimental
tools/                   dataset download, experiment sweeps, adapter verification
```
