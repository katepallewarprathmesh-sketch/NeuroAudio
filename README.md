# NeuroAudio

Event-driven audio classification on **ESC-50**: a conventional ANN baseline vs a
spiking neural network (SNN) fed by five spike encoders — same audio, same
features, same splits, same evaluation code.

Runs entirely on CPU with PyTorch + snnTorch. Spike counts, firing rates and
SynOps are reported as **activity counters, not energy measurements**.

```
audio → preprocess → log-Mel/MFCC → spike encoding → SNN | ANN → metrics → NeuroBench export
```

## Quick start

```bash
pip install -e ".[snn,viz]"
python tools/download_esc50.py --root data/esc50    # fetches ESC-50 (~810 MB) + metadata
python tools/cache_features.py --data data/esc50    # optional: pre-extract features once

neuroaudio train --arch snn --encoder latency --epochs 50 --data data/esc50
neuroaudio predict runs/<run_dir> sample.wav
neuroaudio evaluate runs/<run_dir> --data data/esc50 --all-splits
neuroaudio stream runs/<run_dir> clip.wav --window 2.0 --overlap 0.5
```

```python
import neuroaudio as na

model = na.AudioClassifier(architecture="snn", encoder="latency")
model.train(dataset="esc50", data_root="data/esc50", epochs=50)
print(model.evaluate().accuracy)          # e.g. 0.30

pred = na.AudioClassifier.load("runs/<run_dir>").predict("sample.wav")
print(pred.label, pred.confidence)        # e.g. 'pig' 0.82
```

## Results

5-fold cross-validation on the official ESC-50 folds (CPU budget, ~30-60 epochs):

| model | held-out accuracy | macro F1 | parameters |
|---|---|---|---|
| ANN (MLP) | 0.2505 ± 0.0230 | 0.214 | 3.58 M |
| SNN `rate` | 0.2115 ± 0.0276 | 0.177 | 43.7 K |
| SNN `population` | **0.3025** ± 0.0409 | 0.276 | 72.4 K |

The SNN reaches parity (or a modest lead) with ~2 % of the ANN's parameters.
Seed spread overlaps the gap, so this is not a decisive accuracy win.

Per-run numbers: [`runs/comparison.md`](runs/comparison.md) ·
[`runs/folds/fold_table.md`](runs/folds/fold_table.md)

## Pipeline

| stage | module | notes |
|---|---|---|
| Dataset | `_core/data/` | ESC-50 official folds, leakage audit, cached features |
| Preprocessing | `_core/audio/preprocessing.py` | mono, 22 050 Hz, peak norm, fixed 5.0 s |
| Features | `_core/audio/features.py` | log-Mel 64×216 (default) or MFCC 40×216 |
| Encoding | `_core/encoding/encoders.py` | `rate`, `latency`, `population`, `delta`, `threshold` + Sensor2Spike |
| ANN | `_core/models/ann.py` | MLP 13824→256→128→50, optional CNN |
| SNN | `_core/models/snn.py` | Linear→LIF→Linear→LIF→readout LIF, surrogate-gradient BPTT |
| Training | `_core/models/training.py` | AdamW + cosine, early stopping on val accuracy |
| Inference | `_core/inference/` | `predict()` for files/arrays/windows, `manifest.json` + `model.pt` |
| Evaluation | `_core/evaluation/` | accuracy/F1/confusion, params, latency, SynOps, neuron updates |
| Export | `_core/export/neurobench.py` | NeuroBench-style JSON, `energy: null` |

Public API: `neuroaudio.api` (`AudioClassifier`, `EvalResult`, `DatasetRegistry`).
Everything under `_core/` is internal.

## Data

ESC-50 is **not** part of this repository (~810 MB, CC BY-NC 3.0). Keep it outside
the project tree — the tools take any path:

```bash
python tools/download_esc50.py --root ../data/esc50        # download all 2000 clips
python tools/cache_features.py --data ../data/esc50        # optional feature cache
export NEUROAUDIO_DATA=../data/esc50                       # optional: used by the tests
```

| split | folds | clips |
|---|---|---|
| train | 1-3 | 1200 |
| val | 4 | 400 |
| test | 5 | 400 |

No clip overlap (`Split.audit()`). Feature stats, encoder ranges and SNN
calibration are fitted on training clips only. Preprocessing parameters
(22 050 Hz, mono, peak norm, 5.0 s) live in `_core/audio/preprocessing.py`.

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

`sensor2spike` is a third-party NumPy library, not an Innatera product:
`pip install git+https://github.com/katepallewarprathmesh-sketch/sensor2spike`.
All ten codings round-trip through `get_state()` (`runs/sensor2spike.json`).

Innatera's Talamo SDK is login-gated, so nothing here depends on it.

## Streaming

```python
res = na.AudioClassifier.load(run).stream("clip.wav", window_s=2.0, overlap=0.5)
res.consensus()        # (label, vote share)
res.stability()        # 1 - normalised label changes
res.latency_summary()  # mean / p50 / p95 / max ms per window
```

Trained on 5 s clips, so 2 s windows are a stress test — lower accuracy than
whole-clip inference is expected.

## Tests

```bash
pytest -q      # 74 tests: unit, integration, numerical, experimental
```

## Experiments

```bash
python tools/run_experiments.py      --data data/esc50 --out runs         # protocol sweep
python tools/run_fold_experiments.py --data data/esc50 --out runs/folds   # 5-fold CV
python tools/verify_sensor2spike.py  --data data/esc50                    # adapter check
```

Artefacts (JSON + plots, no weights) are in [`runs/`](runs/README.md).

## Layout

```
neuroaudio/
  api.py        public facade          cli.py     train/evaluate/predict/stream
  _core/
    data/       ESC-50, splits, cache
    audio/      preprocessing, log-Mel/MFCC
    encoding/   spike encoders (+ Sensor2Spike adapter)
    models/     LIF, ANN, SNN, training
    inference/  checkpoints, streaming
    evaluation/ metrics, profiling, reports
    export/     NeuroBench records
tests/          74 tests
tools/          dataset download, experiment sweeps
runs/           experiment results
```

## Limitations

- CPU-only budget: 1200-1600 training clips, ~30-60 epochs per run.
- Only the `population` coder clears the matched ANN baseline; `delta`/`threshold`
  emit too few informative events per clip in this budget.
- No hardware: SynOps and neuron updates are analytical counts, never energy.

Apache-2.0. ESC-50 is licensed CC BY-NC 3.0 by its authors and is not included.
