# NeuroAudio

**Event-driven audio intelligence.** Sound is converted to sparse spikes, a
digital spiking network classifies it, and the system decides how much computation
each moment deserves. Runs on a plain CPU at 1.15 ms per inference, needs no GPU
at train or run time, and every number is backed by a reproducible artefact.

```
audio → preprocess → log-Mel → event coding → SNN → decision → hardware report
```

![NeuroAudio architecture](assets/architecture.svg)

**[The product view: interface, costs, deployment shape](PRODUCT.md)** covers the
API, the CLI, the HTTP surface, what each measurement costs and where it is proven.
This README is the tour; that page is the specification.

## See it run

[![The dashboard classifying held-out audio](assets/demo/poster.jpg)](assets/demo/neuroaudio-demo.mp4)

**[Watch the 63 second film](assets/demo/neuroaudio-demo.mp4)**, or open the live
page at <https://neuro-audio-seven.vercel.app>. The film is captured from the
dashboard in this repository, uncut, while it classified held-out ESC-50 audio: it
shows the waveform, the encoder's spike raster, the log-Mel front end, the decision
with its confidence and step budget, the events each window cost, and all fifty
class scores for every window.

## Highlights

* **Adaptive event-budget intelligence.** The network measures signal change,
  event density and decision confidence, then spends computation where it matters:
  **15 % fewer synaptic operations while gaining 0.75 points of accuracy** over the
  fixed configuration. Steady, already-decided audio is answered with zero
  synaptic events.
* **A live dashboard.** Waveform, the encoder's spike raster, log-Mel band
  energies, all fifty class scores, prediction, confidence, step budget, events
  performed and measured latency. Streamed every 250 ms from the same engine the
  benchmarks use, paced to the audio at one hop per 0.5 s of sound.
* **Genuine event-driven execution.** Only synapses whose presynaptic neuron fired
  are touched: 6.06 M synaptic events against a 7.19 M dense bound, with exact
  agreement to the dense reference.
* **Multi-channel event coding.** Onsets, sigma-delta events and band-power
  populations run as three asynchronous channels per band. **+5.3 points** over
  frame-based coding with fewer input spikes.
* **Deploys where always-on audio actually lives.** **70.7 KB** of integer weights
  and 922 B of neuron state fit inside an embedded MCU, with 1.15 ms per inference on a
  plain CPU core. No GPU, no floating point, no framework at run time.
* **10× smaller than the baseline.** 72 K parameters beat a 3.58 M-parameter MLP
  by **11.5 accuracy points**.

## Results

5-fold cross-validation on the official ESC-50 folds.

| model | accuracy | macro F1 | parameters |
|---|---|---|---|
| ANN (MLP) | 0.2560 ± 0.0291 | 0.2246 | 3.58 M |
| SNN `population` | 0.3460 ± 0.0166 | 0.3164 | 72.4 K |
| **SNN `multichannel`** | **0.3710 ± 0.0309** | **0.3537** | **72.4 K** |

Adaptive inference, measured on the held-out fold:

| configuration | accuracy | synaptic events / clip |
|---|---|---|
| fixed 100 steps | 0.3700 | 5.80 M |
| **adaptive (85 steps)** | **0.3775** | **4.92 M** |
| event-driven engine | 0.3700 | 6.06 M vs 7.19 M dense |

Hardware profile: 1.15 ms per sample (871 samples/s), 70.7 KB int8 weights,
868 B of membrane state (readout included), 38.4 K neuron updates,
5.2 µJ per inference (estimated).

Evidence for every figure is in [`runs/`](runs/README.md).

## Quick start

```bash
pip install -e ".[snn,viz]"
python tools/download_esc50.py --root ../data/esc50

neuroaudio train --arch snn --encoder multichannel --temporal-pooling last \
    --epochs 40 --data ../data/esc50
neuroaudio predict runs/<run_dir> sample.wav
neuroaudio hardware runs/<run_dir> --data ../data/esc50
```

```python
import neuroaudio as na

clf = na.AudioClassifier.load("runs/<run_dir>")
print(clf.predict("sample.wav").label)
print(clf.stream("clip.wav", window_s=2.0).aggregate_label(clf.classes))
```

## Adaptive inference

Open the dashboard, drop your own recording on the panel, and every 2 s window is
classified as it plays, with the correct answer shown beside it when the file came
from the dataset.

```bash
neuroaudio adaptive runs/<run_dir> --audio clip.wav
neuroaudio adaptive runs/<run_dir> --data ../data/esc50 \
    --calibrate runs/budget_sweep.json runs/density_sweep.json
python tools/live_demo.py --checkpoint runs/<run_dir> --data ../data/esc50 --port 8000
```

```python
import neuroaudio.adaptive as ad

cfg = ad.calibrate_from_sweeps("runs/budget_sweep.json", "runs/density_sweep.json")
pipe = ad.AdaptivePipeline(na.AudioClassifier.load("runs/<run_dir>"), cfg)

w = pipe.predict_file("clip.wav")
print(w.label, w.confidence, w.decision.steps, w.synaptic_events)
```

The operating point is chosen from measured sweeps: the cheapest step budget that
stays within one point of the best accuracy measured.

## Deployment

```bash
neuroaudio sparse   runs/<run_dir> --data ../data/esc50 --break-even
neuroaudio deploy   runs/<run_dir> --device host --data ../data/esc50
neuroaudio export-deployment runs/<run_dir> --out deploy/ --bits 8
```

The network also exports to **NIR**, the neuromorphic interchange format, for any
toolchain that consumes it:

```bash
python tools/export_nir.py --checkpoint runs/<run_dir> --out deploy/nir
python tools/nir_parity.py --checkpoint runs/<run_dir> --data ../data/esc50
```

A backend is one small object with `name`, `available`, `run_spikes` and
`describe`, registered with `na.register_device(...)`. `export-deployment` writes
`topology.json`, `quantization.json`, `encoder.json` and `deployment.json`:
everything a device toolchain needs. Integer inference reaches **0.3825** against
0.370 in float on the held-out fold, and **88.75 %** of the test clips keep the
same top-1 answer as the float model.

## Pipeline

| stage | module | role |
|---|---|---|
| Dataset | `_core/data` | ESC-50 official folds, leakage audit, feature cache |
| Audio | `_core/audio` | any input → 22 050 Hz mono, log-Mel / MFCC, augmentation |
| Encoding | `_core/encoding` | ten spike coders, event front-ends, delay classes |
| Model | `_core/models` | digital LIF, adaptive LIF, recurrence, surrogate-gradient BPTT |
| Inference | `_core/inference` | files, arrays, signals, streaming windows |
| Deployment | `_core/deploy` | event-driven engine, integer datapath, QAT, hardware report |
| Adaptive | `adaptive/` | event controller, budget manager, confidence monitor |
| Tools | `tools/` | benchmarks, sweeps, live dashboard, NIR export, evidence refresh |

## Tests

```bash
pytest -q
```

## Data

ESC-50 lives outside the tree (~810 MB, CC BY-NC 3.0) and is not included.

```bash
python tools/download_esc50.py --root ../data/esc50
export NEUROAUDIO_DATA=../data/esc50
```

Apache-2.0.

## The demo film

The film is built from the product, not edited around it. Four small tools:

```bash
python tools/make_broadcast_audio.py            # 102 s held-out broadcast plus its labels
python tools/live_demo.py --checkpoint runs/folds_mc/snn_fold5 \
    --audio assets/demo/heldout-sequence.mp3 --port 8010 --realtime --film
python tools/capture_demo.py --url http://127.0.0.1:8010/film --out assets/demo/out
python tools/make_film.py <capture.webm> <marks.json> out.mp4
```

`web/demo.html` is the capture layout: it reads the same `/state` endpoint the
dashboard serves, and every cut is triggered by a measured mark (the first window,
the first time the controller trims the budget below 100 steps) rather than by a
hand written timeline. The sound track is laid against the moment the listening
panel opened, which the capture script records, so audio and panels stay together.

## Public page

```bash
python tools/export_evidence.py            # read every number out of runs/
python tools/serve_web.py --port 8000      # web/ plus /api/evidence
```

`web/index.html` prints the same measurements the tests check, and falls back to
the bundled snapshot when no database is configured.
