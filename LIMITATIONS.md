# Limitations, failed experiments and open questions

Written on purpose. A spiking-audio project is only useful to a hardware team if
it says where the evidence stops.

## 1. Accuracy is far from solved

ESC-50 with 1 200 training clips (folds 1–3) and a 72 K-parameter dense LIF
network lands in the 30–40 % band across folds. The best single-fold recipe in
this repository reaches 0.3725 (val 0.4350) and the 5-fold recipe is in
`runs/folds_mc/`. Published audio-CNN systems reach the 80–90 % band with
pretrained backbones and tens of millions of parameters — that is a different
design point (and outside this project's constraints). The remaining gap is
mostly *capacity and data*, not coding.

## 2. What was tried and did not work

| attempt | result | interpretation |
|---|---|---|
| onset-only event coding as the whole front-end | 0.0425 test (2.9 spikes/clip) | too sparse for a dense LIF stack; a linear probe on the *same* spikes reaches 1.0 train accuracy, so the information exists but the network cannot integrate it in 100 steps |
| adaptive LIF (`--neuron adaptive`) | −8.8 points | threshold adaptation suppresses sustained firing the dense readout integrates |
| recurrent hidden synapses + event coding | −3.5 points | extra capacity overfits the 1 200 training clips |
| structured 50 % synapse sparsity | +3.5 points (within noise) | pruning is free here, but it is not a *gain*; single seed |
| heavier sparsity penalties (0.2, 1.0) | −5 to −26 points | the optimiser buys silence in hidden layers by making the readout louder |
| feature-space augmentation (roll, gain, band shift, SpecMask) | 0.3025 → 0.1800 | destroys time-frequency correspondence the event coders depend on |
| 8 power neurons per band | −9.5 points | wider population code adds input spikes without adding information |

## 3. Methodological limits

* **Ablations are single-seed.** The multi-channel coding gain (+5.3 points) and
  the pooling gain (+2.0) are large but need seed error bars; the 5-fold
  cross-validation run is the one with a spread.
* **Fold-5 test set is used repeatedly in the ablation study.** The 5-fold run is
  the clean estimate; the ablation table is exploratory and should be read as
  such.
* **Only 20 epochs** for ablations, 40 for cross-validation. The learning-rate
  schedule and early stopping are tuned to that budget.
* **No per-class analysis yet** — confusions between similar classes (e.g. the
  crackling/rain/wind family) dominate the error and are unexamined.

## 4. Hardware claims

* **The engine is not event-driven at the level of the matrix multiply.** The
  model reports spike counts and derives event-driven SynOps from them, but the
  execution uses dense matmul. A true event-driven engine would apply only the
  spikes that fire; that is a follow-up, and the sparse-synapse masks are the
  first step towards it.
* **Energy is an estimate**, from declared per-operation costs (45 nm CMOS
  literature figures). It is not a measurement and must not be quoted as one.
  `energy_is_estimate: true` is in every report.
* **The integer datapath is simulated in NumPy.** With a wide format (16-bit
  weights, 32-bit state) it reproduces the float model exactly (max logit drift
  < 1e-2, identical decisions in the tests). Int8 is where the cost appears:
  post-training int8 drops a hold-out batch from 0.336 to 0.203, and the
  quantisation-aware fine-tune recovers it to 0.234. Neuron-state precision
  (8 vs 16 vs 32 bits) barely matters; weight resolution is the bottleneck.
* **QAT needs a longer schedule than three epochs to matter.** The fine-tune
  moves weights onto the integer grid and improves the int8 model, but the
  network was trained without quantisation noise, so the recovery is partial.
* **No vendor hardware has been used.** The device contract, export artefacts
  and integer path are shaped for a neuromorphic toolchain, but nothing here has
  run on an evaluation board.
* **`learn_beta` interacts with deployment**: snnTorch stores a compressed decay,
  so exporters must read the effective value (`_core/deploy/fixedpoint.py` does).

## 5. Engineering limits

* CPU-only, 2 threads, ~2 GB RAM: one training at a time, batch 64, and a full
  5-fold run takes tens of minutes per fold.
* The feature cache is content-addressed but local; a fresh checkout re-extracts
  features once (~20 min on 2 cores).
* Streaming is evaluated offline (windowed), not against a live microphone
  stream; latency measured per window is host latency.
* Dataset is not redistributed (CC BY-NC 3.0); scripts fetch it.

## 6. Open questions worth answering next

1. Does event-driven execution (sparse matmul / thresholded accumulation) change
   the latency ranking between codings?
2. Do the multi-channel and pooling gains survive 3 seeds and 5 folds?
3. Can a convolutional or recurrent front-end beat the dense LIF stack at the
   same spike budget?
4. How much accuracy does per-layer target-rate control cost when it is trained
   against (not measured after)?
5. What does the same network do on real evaluation hardware — and does the
   integer path transfer without retuning?
