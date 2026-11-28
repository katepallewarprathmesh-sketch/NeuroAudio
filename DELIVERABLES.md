# Deliverables status

| # | Deliverable | Status | Where |
|---|---|---|---|
| 1 | Complete working repository | **done** | this tree; `pytest` green; clean-clone verified |
| 2 | Reproducible SNN training pipeline | **done** | `neuroaudio train`, `tools/run_fold_experiments.py`, [`REPRODUCE.md`](REPRODUCE.md) |
| 3 | Multiple audio event encoders | **done** | 7 coders in `_core/encoding/encoders.py` (+ Sensor2Spike adapter) |
| 4 | Custom temporal SNN architecture | **done** | `_core/models/snn.py`, `_core/models/neurons.py` (LIF + adaptive LIF, recurrence, sparse masks, pooling) |
| 5 | Improved classification performance | **done** | 0.3710 ± 0.0309 CV with multi-channel coding vs 0.3460 baseline, 0.2560 ANN ([`RESULTS.md`](RESULTS.md)) |
| 6 | Streaming audio inference demo | **done** | `_core/inference/streaming.py`, `neuroaudio stream`, `runs/streaming.json` |
| 7 | Hardware-aware fixed-point inference | **done** | `_core/deploy/fixedpoint.py`, `neuroaudio hardware` |
| 8 | Quantisation and sparsity experiments | **done** | `runs/quantization.json`, `runs/sparsity.json`, `_core/deploy/qat.py` |
| 9 | Memory and computational cost reports | **done** | `runs/hardware.json`, `runs/resources.json`, `tools/resource_estimate.py` |
| 10 | Hardware energy estimation methodology | **done** | `_core/deploy/hardware.py` (declared per-operation costs, labelled estimate) |
| 11 | Complete experimental results | **done** | `runs/` — 5-fold CV, 13-variant ablations, coding comparison, sparsity, benchmarks, quantisation |
| 12 | Professional technical documentation | **done** | [`ARCHITECTURE.md`](ARCHITECTURE.md), [`NEUROMORPHIC_NOTES.md`](NEUROMORPHIC_NOTES.md), [`RESULTS.md`](RESULTS.md), [`LIMITATIONS.md`](LIMITATIONS.md), [`REPRODUCE.md`](REPRODUCE.md), [`CHECKLIST.md`](CHECKLIST.md) |
| 13 | Architecture diagram | **done** | [`assets/architecture.svg`](assets/architecture.svg) |
| 14 | Hardware deployment roadmap | **done** | [`ROADMAP.md`](ROADMAP.md) — "Next steps" (event-driven engine, multi-seed checks, vendor toolchain) |

## Requirements checklist, point by point

**Non-negotiable constraints**

| requirement | how it is met |
|---|---|
| CPU only, no GPU | every experiment above ran on 2 CPU threads |
| no neuromorphic chip / FPGA | device contract + simulated integer datapath only |
| no pretrained audio/vision models | network is trained from scratch; no backbone imports anywhere |
| SNN is the primary architecture | the ANN is a baseline only |
| hardware orientation | fixed-point path, QAT, resource + energy estimates, export artefacts |
| reproducibility | fixed seeds, training-only fitting, manifests, cached features, [`REPRODUCE.md`](REPRODUCE.md) |
| honest reporting | measured / simulated / estimated labels, [`LIMITATIONS.md`](LIMITATIONS.md) |

**Functional requirements**

| area | requirement | where |
|---|---|---|
| audio | ESC-50 + external WAV, streaming | `_core/data/`, `_core/audio/`, `_core/inference/streaming.py` |
| audio | log-Mel, MFCC, onset detection, configurable frames/hop | `_core/audio/features.py`, `_core/encoding/events.py` |
| encoding | latency, rate, population, onset, multi-channel, configurable resolution | `_core/encoding/encoders.py` (+ `steps` on every coder) |
| encoding | accuracy, spikes/sample, information preservation, compute per coder | `runs/event_coding.json`, `runs/ablations.json`, `runs/sensor2spike.json` |
| SNN | LIF, adaptive LIF, surrogate gradients, learnable decay/threshold, sparse connectivity, temporal integration, recurrence, temporal pooling | `_core/models/` |
| learning | from scratch, seeds, loss/schedule/early stopping, class balance, no leakage | `_core/models/training.py`, `Split.audit()` |
| hardware | weight quantisation (INT8 and INT4), fixed-point states, configurable thresholds, sparse synapses, memory/SynOps/latency/energy, export format | `_core/deploy/` |

**Do-not list**

| not wanted | status |
|---|---|
| inflated accuracy | no test-set tuning; ablations are labelled exploratory; CV is the headline |
| pretrained backbones | removed from the project entirely |
| hidden leakage | fit-on-train only, audited splits, documented |
| test-set hyperparameter tuning | fold 4 selects, fold 5 reports; QAT fine-tunes on training clips only |
| unverified hardware claims | no silicon claims; energy explicitly an estimate |
| unnecessary complexity | 72 K parameters; heavy variants measured and rejected when they lose |
| GPU dependence | none |
| buying hardware | not needed |
| accuracy at the cost of neuromorphic identity | binary spikes, LIF dynamics, event coding, integer datapath end to end |
