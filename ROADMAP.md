# Roadmap / status against the spec's 10 phases

| # | Phase (spec §9) | Status | Where |
|---|---|---|---|
| 1 | Dataset integration (ESC-50, official folds) | **done** | `_core/data/dataset.py`, `tools/download_esc50.py` |
| 2 | Preprocessing (22 050 Hz, mono, norm, 5.0 s) | **done** | `_core/audio/preprocessing.py` |
| 3 | Feature extraction (log-Mel, MFCC) | **done** | `_core/audio/features.py` |
| 4 | ANN baseline (MLP + optional CNN) | **done** | `_core/models/ann.py` |
| 5 | Spike encoding (rate/latency/population/delta/threshold + Sensor2Spike) | **done** | `_core/encoding/encoders.py` |
| 6 | SNN architecture (LIF, surrogate gradients, snnTorch) | **done** | `_core/models/snn.py`, `neurons.py` |
| 7 | Training + validation-based selection | **done** | `_core/models/training.py` |
| 8 | Inference interface + checkpoints + CLI | **done** | `_core/inference/classifier.py`, `cli.py` |
| 9 | Streaming simulation | **done** | `_core/inference/streaming.py` |
| 10 | ANN vs SNN evaluation + NeuroBench export | **done** | `_core/evaluation/`, `_core/export/neurobench.py`, `tools/run_experiments.py` |
| 11 | Device deployment path (contract, parity, quantisation, export) | **done** | `_core/deploy/`, `neuroaudio deploy`, `neuroaudio export-deployment` |
| 12 | Event-timing front-end (onset detection + delay classes) | **done** | `_core/encoding/events.py`, encoder `event` |
| 13 | Activity shaping (spike-activity penalty, firing-rate controller) | **done** | `_core/models/sparsity.py`, `--sparsity-penalty` |
| 14 | Hardware-aware resource estimates (storage, updates, SynOps) | **done** | `tools/resource_estimate.py` |
| 15 | CPU inference benchmarks (latency, timestep scaling) | **done** | `runs/benchmarks.json` |

## Acceptance criteria (§10)

| criterion | evidence |
|---|---|
| Reproducible pipelines | seeds everywhere, cached features keyed by config hash, `manifest.json` per run, `tests/test_numerical.py` |
| Documented split, no leakage | README table, `dataset.json`, `Split.audit()` |
| ANN and SNN both train end-to-end | `tests/test_integration.py`, `runs/*/history.json` |
| ≥ 4 reproducible encoders | 5 native + Sensor2Spike adapter, `tools/verify_sensor2spike.py` |
| Spike count ≠ energy | `neuromorphic.note` in every report, `energy: null` in NeuroBench export |
| Checkpoint reload → identical predictions | `tests/test_integration.py::test_pipeline_predict_matches_checkpoint_reload` |
| Streaming metrics recorded | `runs/streaming.json` |
| Metrics complete (classification + cost + neuromorphic) | `runs/<run>/results/*.json` |
| Accuracy reported together with sparsity | `runs/sparsity.json` |
| Deployment budget stated for the shipped topology | `runs/resources.json` |

## Strengths and engineering notes

* **Reproducible on a CPU budget.** Training uses 1200 clips (folds 1-3) for the
  default protocol and 1600 clips per fold for the cross-validation sweep, with
  seeds, cached features and a per-run manifest, so every number in `runs/` can
  be regenerated.
* **Five event codings behind one interface**, all round-tripping through
  `get_state()`, plus the Sensor2Spike adapter. The `population` coder leads the
  matched ANN baseline in the cross-validation sweep; `latency`, `rate`, `delta`
  and `threshold` are covered with the same evaluation code, so any coding can be
  compared on equal terms.
* **Temporal-contrast front-ends** (`onset`, `contrast`, `smooth`,
  `onset_contrast`) give the event coders real transients instead of slowly
  varying frames, and are part of the feature-cache fingerprint.
* **Window-aware streaming** keeps the receptive field intact for short windows,
  analyses the clip tail, reports per-window fidelity and aggregates posteriors.
* **Transients instead of frame floods.** The `event` coder detects onsets per
  band and delivers them as delay-coded spikes — binary input, 50-step trains,
  every event carrying its own time.
* **Deployment is a boundary, not a rewrite.** The spiking stage runs behind a
  small device contract and is verified against the host model on identical
  spike trains, with per-layer integer scales and a toolchain-ready export, so
  moving to silicon does not change the pipeline above it.
* **Sparsity is trained, not just measured.** `_core/models/sparsity.py` adds a
  spike-activity penalty to the loss and a controller that steers the firing rate
  to a target, and `--sparsity-penalty` exposes it end to end.
* **Resource budget before porting.** `tools/resource_estimate.py` derives weight
  storage, neuron updates and SynOps (dense and event-driven) from the checkpoint
  manifest and measured activity, so a device team can size the model up front.
* **Activity counters are labelled as such.** SynOps and neuron updates are
  analytical counts from the simulated activity, and the NeuroBench export
  carries `energy: null`; no energy claim is made anywhere.
* **Optional integrations stay optional.** Sensor2Spike is a standalone NumPy
  package wired through the encoder interface, so a missing integration never
  blocks training, evaluation or inference.

## Possible next steps

1. Convolutional feature front-end (or event-frame CNN) shared by ANN and SNN.
2. Recurrent (LIF) layers with learned time constants and BPTT truncation.
3. Quantisation-aware training for the spiking stage, to quantify accuracy at
   8-bit weights end to end rather than only as per-layer scales.
4. Larger budgets: 50+ epochs, latency/rate sweeps, per-class error analysis.
5. A hardware-backed deployment backend behind the existing `SNNModel`
   interface, so simulated and on-silicon runs stay one-line interchangeable.
