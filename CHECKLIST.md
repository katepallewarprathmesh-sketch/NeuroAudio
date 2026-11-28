# Neuromorphic engineering checklist

Eight things a spiking audio project has to show to be taken seriously as
neuromorphic engineering — each one, and where this repository shows it.

| # | Requirement | Where it lives | Evidence |
|---|---|---|---|
| 1 | **Audio → spike pipeline** | `_core/audio/` (preprocess, log-Mel/MFCC), `_core/encoding/` (seven coders incl. multi-channel event coding) | `runs/event_coding.json`, `runs/ablations.json` |
| 2 | **Custom spiking network** | `_core/models/snn.py` — `Linear → LIF → Linear → LIF → readout LIF`, digital neurons with linear leakage, adaptive LIF, recurrence, sparse masks, per-layer calibration | `runs/comparison.md`, `runs/ablations.json` |
| 3 | **Neuromorphic-friendly training** | `_core/models/training.py` — BPTT through fast-sigmoid surrogate gradients, activity calibration on training data only, label smoothing, gradient clipping, early stopping | `runs/folds/summary.json` |
| 4 | **Streaming, real-time inference** | `_core/inference/streaming.py` — tail-aligned windows, fidelity score, posterior aggregation, label smoothing, per-window latency | `runs/streaming.json` |
| 5 | **Accuracy vs sparsity** | `_core/models/sparsity.py` + `--sparsity-penalty` — L1 spike-activity shaping and a target-firing-rate controller | `runs/sparsity.json`, `runs/sparsity.png` |
| 6 | **CPU inference benchmarks** | `runs/benchmarks.json` — encoder + model latency per sample, timestep scaling | `runs/benchmarks.png`, `runs/benchmarks_steps.png` |
| 7 | **Hardware-aware resource estimates** | `_core/deploy/fixedpoint.py` (integer weights, 16-bit membrane, integer decay), `_core/deploy/qat.py`, `_core/deploy/hardware.py`, `neuroaudio hardware` | `runs/hardware.json`, `runs/quantization.json`, `runs/resources.json` |
| 8 | **Reproducible deployment pathway** | `_core/deploy/` — device contract, parity check, 8-bit per-layer quantisation, artefact export; `runs/deployment.json` | `runs/deployment.json` |

## 1 · Audio → spike pipeline

Any input format is normalised to mono 22 050 Hz, log-Mel 64×216, then coded by
one of six interchangeable coders (`rate`, `latency`, `population`, `delta`,
`threshold`, `event`) behind a single interface with exact state round-trip. The
onset-event front-end emits binary spike times with delay classes — the input
shape a digital-neuron accelerator consumes directly.

## 2 · Custom spiking network

Three spiking layers of digital LIF neurons: linear leakage, threshold,
refractory reset, optional bias. No pretrained trunk, no convolutional backbone —
the network is small on purpose (72 K parameters for the fold-5 model) so it can
be mapped onto a fixed point datapath.

## 3 · Neuromorphic-friendly training

Backpropagation-through-time on binary spikes with a fast-sigmoid surrogate
gradient (the shape used in spiking-hardware training literature), fitted on
training clips only. Activity calibration scales each layer's initial drive so the
stack starts responsive instead of silent or saturated — the failure mode that
makes naive SNNs look broken.

## 4 · Streaming, real-time inference

`stream()` turns a long recording into overlapping windows, adds end-aligned tail
windows so no audio is dropped, scores each window's fidelity, averages posteriors
into one clip decision and reports latency per window. Windowed output is flagged
as demo-mode and never mixed into benchmark accuracy.

## 5 · Accuracy vs sparsity

Spike activity is the cost model of an event-driven chip, so it is trained for,
not just reported. `runs/sparsity.json` records the measured trade-off across
penalty strengths; `SparsityController` closes the loop on a target firing rate.
Strong penalties raise readout activity rather than lowering it — the optimiser
trades hidden silence for louder output spikes — which is exactly why the
per-layer controller exists instead of one global weight.

## 5b · Coding and architecture ablations

Thirteen variants are measured on one split: adaptive LIF, recurrence, structured
synapse sparsity, late-step pooling, multi-channel coding, each alone and
combined. Multi-channel coding (+5.3 points) and late-step pooling (+2.0) carry
the gain; adaptive LIF and recurrence cost accuracy at this budget and ship as
options with their numbers attached (`runs/ablations.json`).

## 6 · CPU inference benchmarks

Encoder and model latency are measured per sample on a CPU-only machine with two
threads, for the MLP baseline and for three spiking codings, plus a step-count
sweep showing cost scaling with unrolled timesteps.

## 7 · Hardware-aware resource estimates

`tools/resource_estimate.py` reads a checkpoint manifest and reports parameter
count, per-layer shapes, integer vs fp32 storage, neuron updates, dense SynOps and
the event-driven SynOps implied by measured firing rates.

`_core/deploy/fixedpoint.py` goes further: it *executes* the integer datapath
(int8 weights with per-channel scales, 16-bit saturating membrane, integer decay,
integer threshold compare and reset) and the tests pin its parity against the
float model. `_core/deploy/qat.py` adds quantisation-aware fine-tuning, and
`neuroaudio hardware` produces the full report. Headline for the shipped model:
70.7 KB of int8 weights, 38.4 K neuron updates, 5.77 M event-driven synaptic
operations (20 % below the dense bound at a 0.80 firing rate), 1.29 ms per sample
and a 0.0052 mJ analytical energy estimate — every figure labelled measured,
simulated or estimated.

## 8 · Reproducible deployment pathway

The spiking stage sits behind a small device contract (`run_spikes(codes) → class
scores`); `deploy(device=...)` swaps implementations, `verify()` measures top-1
agreement and probability drift against the host model on the same spike trains,
and `export-deployment` writes `topology.json`, `quantization.json`, `encoder.json`
and `deployment.json` for a device toolchain.

## Reproducing every artefact

```bash
python tools/run_fold_experiments.py --data ../data/esc50 --out runs/folds   # points 2, 3
python tools/run_fold_experiments.py --data ../data/esc50 --out runs/folds_mc \
    --kinds snn --encoder multichannel --temporal-pooling last --epochs 40   # 1, 2, 5
python tools/run_streaming_eval.py --checkpoint runs/folds/snn_fold5 --data ../data/esc50  # 4
python tools/resource_estimate.py --run runs/folds/snn_fold5 --neurons-per-sample 8258 \
    --out runs/resources.json                                                # 7
neuroaudio hardware runs/folds_mc/snn_fold5 --data ../data/esc50 --out runs/hardware.json  # 7
python tools/hardware_report.py --run runs/folds_mc/snn_fold5 --data ../data/esc50 \
    --out runs/hardware.json                                                # 7
neuroaudio deploy runs/folds/snn_fold5 --device host --data ../data/esc50    # 8
neuroaudio export-deployment runs/folds/snn_fold5 --out deploy/ --bits 8     # 8
```
