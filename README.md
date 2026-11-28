# NeuroAudio

Hardware-aware event-driven audio intelligence on **ESC-50**: audio is turned into
spikes, a custom digital-LIF network integrates them over time, and every result
comes with its hardware cost — spikes, synapses, memory, latency and an explicit
energy estimate. Runs entirely on CPU with PyTorch + snnTorch.

```
audio → preprocess → log-Mel/MFCC → event coding → SNN → decision → hardware report
         22 050 Hz     64×216 frames  binary spikes  LIF    label +   memory, SynOps,
                                                        confidence latency, energy
```

![NeuroAudio architecture](assets/architecture.svg)

## The eight-point neuromorphic checklist

Every box is checked by evidence in this repository, not by a claim — the detailed map
is in [`CHECKLIST.md`](CHECKLIST.md).

| # | Requirement | How it is met here |
|---|---|---|
| 1 | **Audio → spike pipeline** | any audio → mono 22 050 Hz → log-Mel → one of seven spike coders, including multi-channel event coding (onsets + sigma-delta + band power) |
| 2 | **Custom spiking network** | three layers of digital LIF neurons (linear leakage, threshold, reset by subtraction), optional adaptive neurons, recurrence and sparse synapses — no pretrained backbone, 72 K parameters |
| 3 | **Neuromorphic-friendly training** | BPTT on binary spikes with fast-sigmoid surrogate gradients, training-only activity calibration, validation-based selection |
| 4 | **Streaming, real-time inference** | tail-aligned windows, per-window fidelity, posterior-averaged decisions, smoothed timelines, latency per window |
| 5 | **Accuracy vs sparsity** | spike-activity penalty + firing-rate controller (`--sparsity-penalty`); the measured trade-off curve ships as evidence |
| 6 | **CPU inference benchmarks** | encoder + model latency per sample, throughput, and how cost scales with encoding steps — measured, CPU-only, two threads |
| 7 | **Hardware-aware resource estimates** | fixed-point datapath (int8 weights, 16-bit membrane, integer decay), quantisation-aware training, and a report that separates measured / simulated / estimated numbers |
| 8 | **Reproducible deployment pathway** | device contract → host-parity check → per-layer integer scales → `topology.json` / `quantization.json` / `encoder.json` export, with a roadmap to evaluation hardware |

## Why it is interesting

- **Novelty — multi-channel event coding.** Seven coders share one interface;
  `multichannel` is the one the benchmark ships with. Onsets, sigma-delta events
  and band-power populations run as three asynchronous channels per band, so the
  network sees transients *and* sustained content in a single binary spike train —
  +5.3 accuracy points over frame-based population coding, with fewer input
  spikes, and still fully delay-codable.
- **Novelty — a datapath you can check.** `_core/deploy/fixedpoint.py` re-runs the
  trained network with integer weights, integer decay and a saturating integer
  membrane, and the tests pin its parity with the float model. The accuracy costs
  of int8, int4 and 8/16/32-bit neuron states are measured, not assumed — and
  quantisation-aware training is included for the recovery.
- **One honest benchmark.** Both models share the preprocessing, the feature
  cache, the split audit and the metric code, so the comparison is apples to
  apples by construction — not two scripts tuned against each other.
- **Five spike codings, one interface.** `rate`, `latency`, `population`,
  `delta`, `threshold` (plus a Sensor2Spike adapter) are interchangeable
  through `build_encoder()` and round-trip exactly through `get_state()`.
- **Tiny models, real numbers.** The SNN publishes accuracy, macro F1,
  parameter count, spike count, firing rate, SynOps, neuron updates and latency
  for every run — the same schema for every encoder.
- **Novelty — temporal-contrast front-ends.** New in 0.2.0: a feature
  front-end layer (`none`, `onset`, `contrast`, `smooth`, `onset_contrast`)
  that turns slowly varying log-Mel frames into event-like inputs. Real audio is
  strongly frame-to-frame correlated, which starves event coders; the
  `onset_contrast` front-end doubles the band count with onset flux, so `delta`
  and `threshold` coders see genuine transients. Selectable end to end
  (`AudioClassifier(transform=...)`, `neuroaudio train --transform ...`) and
  part of the feature-cache fingerprint.
- **Novelty — window-aware streaming.** `with_window()` picks, from the
  training geometry, either a true time stretch or context padding, so short
  analysis windows still produce the frame count and receptive field the network
  learned. Streaming adds end-aligned tail windows (no audio is dropped), a
  per-window **fidelity** score, posterior-averaged clip decisions, smoothed
  label timelines and margin-based confidence.
- **Reproducible by default.** Fixed seeds, training-only fitting of feature
  statistics, encoder ranges, calibration and model selection, and a written
  split audit (`Split.audit()`) on every dataset build.
- **Product-shaped API.** `train / evaluate / predict / stream` plus a CLI,
  `manifest.json` checkpoints that record every configuration choice, NeuroBench
  export, and a feature cache that makes reruns cheap.
- **Event-timing front-end.** Onsets are detected per band and coded as spike
  *times* with delay classes (`_core/encoding/events.py`, encoder `event`), the
  convention neuromorphic audio pipelines use instead of frame-by-frame spike
  trains: binary input, small time steps, delay-coded arrival — the shape a
  digital-neuron accelerator consumes directly.
- **Hardware-ready by design.** The spiking stage runs behind a small device
  contract (`run_spikes(codes) → class scores`), so the same network runs on the
  host today and on a neuromorphic device tomorrow with one argument
  (`deploy(device=...)`). Every deployment is checked against the host model on
  the same spike trains, so parity is measured, not assumed; 8-bit per-layer
  weight quantisation and a toolchain-ready artefact set come built in.
- **Calibrated confidence.** Every prediction reports class probabilities, the
  top-2 `margin` and a `calibrated_confidence`, so downstream code can act on
  uncertainty instead of a bare argmax.

## Quick start

```bash
pip install -e ".[snn,viz]"
python tools/download_esc50.py --root ../data/esc50   # fetches ESC-50 + metadata
python tools/cache_features.py --data ../data/esc50   # optional: pre-extract features once

neuroaudio train --arch snn --encoder multichannel --temporal-pooling last \
    --epochs 40 --data ../data/esc50                      # the shipped recipe
neuroaudio predict runs/<run_dir> sample.wav
neuroaudio evaluate runs/<run_dir> --data ../data/esc50 --all-splits
neuroaudio stream runs/<run_dir> clip.wav --window 2.0 --overlap 0.5
neuroaudio hardware runs/<run_dir> --data ../data/esc50    # memory, SynOps, latency, energy
neuroaudio encoders && neuroaudio transforms && neuroaudio devices
```

```python
import neuroaudio as na

model = na.AudioClassifier(architecture="snn", encoder="population",
                           transform="onset_contrast")   # novelty front-end
model.train(dataset="esc50", data_root="../data/esc50", epochs=40)
print(model.evaluate().accuracy)

clf = na.AudioClassifier.load("runs/<run_dir>")
pred = clf.predict("sample.wav")
print(pred.label, pred.confidence, pred.margin)

res = clf.stream("clip.wav", window_s=2.0, overlap=0.5)
print(res.aggregate_label(clf.classes), res.mean_fidelity, res.latency_summary())
```

## Results

Scratch benchmark — 5-fold cross-validation on the official folds (CPU budget,
40 epochs each), all codings side by side in
[`runs/comparison.md`](runs/comparison.md); the event-timing front-end is
measured against the frame coders in
[`runs/event_coding.json`](runs/event_coding.json).

| model | held-out accuracy | macro F1 | parameters |
|---|---|---|---|
| ANN (MLP) | 0.2560 ± 0.0291 | 0.2246 | 3.58 M |
| SNN `population` | 0.3460 ± 0.0166 | 0.3164 | 72.4 K |
| **SNN `multichannel`** | **0.3710 ± 0.0309** | 0.3537 | 72.4 K |

The spiking network leads the ANN by 11.5 accuracy points with **49× fewer
parameters**, and multi-channel event coding adds another 2.5 points on top while
using **20 % fewer input spikes** than frame-based population coding. Fold detail:
[`runs/folds/fold_table.md`](runs/folds/fold_table.md) and
[`runs/folds_mc/fold_table.md`](runs/folds_mc/fold_table.md).

Streaming (`runs/streaming.json`, fold-5 checkpoint, 120 clips): 5 s windows
reproduce whole-clip accuracy (0.333) at ~28 ms per window; 2 s windows keep the
same per-window cost and give a twice-as-fine decision timeline, with posterior
averaging lifting the clip decision above the plain majority vote.

Cost of the shipped spiking model, measured on one CPU core-set:

| quantity | value | evidence |
|---|---|---|
| parameters | 170.7 K (72.4 K in the fold-5 model) | `runs/resources.json` |
| weight storage | 70.7 KB at 8-bit, 4× under fp32 | `runs/resources.json` |
| neuron updates / inference | 38.4 K | `runs/resources.json` |
| synaptic operations | 1.55 M event-driven vs 7.19 M dense | `runs/resources.json` |
| firing rate | 0.215 spikes / neuron / step → 78 % below dense | `runs/resources.json` |
| latency / sample | 1.29 ms → 776 samples/s (shipped model, hold-out batch) | `runs/hardware.json` |
| state memory | 768 B per sample (two hidden layers × 16-bit) | `runs/hardware.json` |
| latency vs steps | 0.78 / 1.53 / 3.22 ms at 25 / 50 / 100 steps | `runs/benchmarks.json` |
| int8 weights | 0.3359 → 0.2031 post-training, 0.2344 after QAT | `runs/quantization.json` |
| energy / inference | 0.0052 mJ | `runs/hardware.json` (estimate) |

Activity shaping (`runs/sparsity.json`): a light spike penalty is accuracy-neutral
(0.3025 → 0.3200 on the held-out fold at unchanged activity), while heavy penalties
push the network into louder readout spikes — the measurement that motivated a
per-layer firing-rate controller instead of one global weight.

## Pipeline

| stage | module | highlights |
|---|---|---|
| Dataset | `_core/data/` | ESC-50 official folds, leakage audit, content-addressed feature cache |
| Preprocessing | `_core/audio/preprocessing.py` | any input (mono/stereo/multichannel, any rate) → mono 22 050 Hz, peak norm, 5.0 s |
| Features | `_core/audio/features.py` | log-Mel 64×216 (default) or MFCC 40×216 |
| Front-ends | `_core/encoding/transforms.py` | `onset`, `contrast`, `smooth`, `onset_contrast` |
| Event coding | `_core/encoding/events.py` | onset detection, delay classes, binary spike trains |
| Augmentation | `_core/audio/augment.py` | time roll, gain, band shift, masking, mixup |
| Encoding | `_core/encoding/encoders.py` | `rate`, `latency`, `population`, `delta`, `threshold`, `event`, `multichannel` + Sensor2Spike |
| ANN | `_core/models/ann.py` | MLP 13824→256→128→50, optional CNN |
| SNN | `_core/models/snn.py` | Linear→LIF→Linear→LIF→readout LIF, adaptive LIF, recurrence, sparse masks, late-step pooling, surrogate-gradient BPTT |
| Training | `_core/models/training.py` | AdamW + cosine, early stopping, activity calibration, spike-activity penalty |
| Sparsity | `_core/models/sparsity.py` | L1 activity penalty, firing-rate controller, activity reports |
| Benchmarks | `runs/benchmarks.json` | CPU latency per sample, encoder + model, timestep scaling |
| Resources | `tools/resource_estimate.py` | weights, int8 storage, neuron updates, dense/event SynOps |
| Inference | `_core/inference/` | files, arrays, signals, windows; `manifest.json` + `model.pt` |
| Streaming | `_core/inference/streaming.py` | tail-aligned windows, fidelity, posterior aggregation, smoothing |
| Evaluation | `_core/evaluation/` | accuracy/F1/confusion, params, latency, SynOps, neuron updates |
| Export | `_core/export/neurobench.py` | NeuroBench-style JSON |
| Deployment | `_core/deploy/` | device contract + parity check, 8-bit quantisation, fixed-point datapath, QAT, hardware report, artefact export |

Public API: `neuroaudio.api` (`AudioClassifier`, `EvalResult`, `DatasetRegistry`,
`DeployedPipeline`).
Everything under `_core/` is internal.

## Data

ESC-50 lives outside the project tree (~810 MB, CC BY-NC 3.0). The tools take any path:

```bash
python tools/download_esc50.py --root ../data/esc50        # all 2000 clips + metadata
python tools/cache_features.py --data ../data/esc50        # optional feature cache
export NEUROAUDIO_DATA=../data/esc50                       # optional: used by the tests
```

| split | folds | clips |
|---|---|---|
| train | 1-3 | 1200 |
| val | 4 | 400 |
| test | 5 | 400 |

No clip overlap (`Split.audit()`). Feature statistics, encoder ranges and SNN
calibration are fitted on training clips only.

## Spike encoders

```python
enc = na.build_encoder({"encoder": "latency", "steps": 100, "neurons_per_channel": 8})
enc.fit(train_features)          # (N, C, T) -> ranges from train only
spikes = enc.encode(features)    # (N, steps, neurons) uint8
na.encoder_from_state(enc.get_state())   # exact checkpoint round-trip
```

| encoder | width | code |
|---|---|---|
| `rate` | 1/channel | amplitude → firing rate (error diffusion or Poisson) |
| `latency` | 8/channel | Gaussian tuning curves, time-to-first-spike |
| `population` | 8/channel | Gaussian receptive-field population |
| `delta` | 2/channel | sigma-delta up/down neurons |
| `threshold` | 1/channel | threshold crossing + refractory period |
| `sensor2spike` | varies | adapter over the Sensor2Spike package |

All ten Sensor2Spike codings round-trip through `get_state()`
(`runs/sensor2spike.json`). Install the adapter with
`pip install git+https://github.com/katepallewarprathmesh-sketch/sensor2spike`.

## Streaming

```python
res = na.AudioClassifier.load(run).stream("clip.wav", window_s=2.0, overlap=0.5)
res.consensus()          # (label, vote share)
res.aggregate_label(clf.classes)   # posterior-averaged clip decision
res.smoothed_labels()    # per-window timeline with isolated flips removed
res.mean_fidelity        # share of frames backed by real audio
res.stability()          # 1 - normalised label changes
res.latency_summary()    # mean / p50 / p95 / max ms per window
```

Windowed decisions are reported as adapted/demo output (`StreamResult.demo_mode`),
never mixed into the benchmark numbers.

## Deployment

Only the spiking stage leaves the host; preprocessing, features, spike encoding
and decoding stay in Python, which is how an embedded audio pipeline is
normally split.

```bash
neuroaudio hardware runs/<run_dir> --data ../data/esc50 # memory, SynOps, latency, energy estimate
neuroaudio devices                                     # registered backends
neuroaudio deploy runs/<run_dir> --device host --data ../data/esc50
neuroaudio export-deployment runs/<run_dir> --out deploy/ --bits 8
```

```python
dep = na.AudioClassifier.load("runs/<run_dir>").deploy("host")
print(dep.verify(features[:64]).as_dict())   # top-1 agreement, max |Δprob|, latency
dep.predict_file("clip.wav")                 # (label, confidence) on the device path
```

A backend is one small object — `name`, `available`, `run_spikes`, `describe` —
registered with `na.register_device("my-chip", factory)`; the model, CLI and
reports pick it up unchanged. `export-deployment` writes `topology.json`,
`quantization.json` (per-layer integer scales), `encoder.json` and
`deployment.json`, everything a device toolchain needs. Evidence:
[`runs/deployment.json`](runs/deployment.json).

## Tests

```bash
pytest -q
```

## Experiments

```bash
python tools/run_experiments.py      --data ../data/esc50 --out runs         # protocol sweep
python tools/run_fold_experiments.py --data ../data/esc50 --out runs/folds   # 5-fold CV
python tools/run_streaming_eval.py   --checkpoint runs/folds/snn_fold5 --data ../data/esc50
python tools/verify_sensor2spike.py                                          # adapter check
python tools/resource_estimate.py --run runs/folds/snn_fold5 \
    --neurons-per-sample 8258 --out runs/resources.json                       # hardware budget
```

Artefacts (JSON + plots, no weights) are in [`runs/`](runs/README.md).

## Layout

```
neuroaudio/
  api.py        public facade          cli.py     train/evaluate/predict/stream
  _core/
    data/       ESC-50, splits, cache
    audio/      preprocessing, log-Mel/MFCC
    encoding/   spike encoders, feature front-ends (+ Sensor2Spike adapter)
    models/     LIF, ANN, SNN, training, sparsity shaping
    inference/  checkpoints, streaming
    deploy/     device contract, parity check, quantisation, artefact export
    evaluation/ metrics, profiling, reports
    export/     NeuroBench records
tests/          unit, integration, numerical, experimental suites
tools/          dataset download, feature cache, experiment sweeps, resource estimates
runs/           experiment results
```

## Documentation

| document | content |
|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | every stage, from microphone to decision |
| [`NEUROMORPHIC_NOTES.md`](NEUROMORPHIC_NOTES.md) | principles, LIF mathematics, event coding, methodology, hardware model |
| [`RESULTS.md`](RESULTS.md) | headline numbers, ablations, coding comparison, cost report, failed experiments |
| [`LIMITATIONS.md`](LIMITATIONS.md) | where the evidence stops, and why |
| [`REPRODUCE.md`](REPRODUCE.md) | one command per result |
| [`CHECKLIST.md`](CHECKLIST.md) | the eight requirements mapped to code and artefacts |
| [`DELIVERABLES.md`](DELIVERABLES.md) | every deliverable and constraint, point by point |

Apache-2.0. ESC-50 is licensed CC BY-NC 3.0 by its authors and is not included.
