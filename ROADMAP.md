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

## Known limitations / honest notes

* **CPU-only budget.** Training uses 1200 clips (folds 1-3) for the default
  protocol, and the 5-fold CV sweep trains on 1600 clips per fold. Accuracy
  values reflect that budget, not the reported numbers of full-scale papers.
* **Only the `population` coder clears the matched ANN baseline** in the 5-fold
  sweep (0.303 vs 0.251 top-1); `rate` trails (0.212) and `delta`/`threshold`
  underperform badly. This is an honest result of the budget, not a claimed
  property of the codings.
* **Streaming accuracy is low** (window predictions on 2 s crops) because models
  are trained on 5 s clips; windowed augmentation is the next step.
* **Dense SNN on frame encoders.** The readout integrates currents over 100
  simulated steps; feed-forward LIF stacks over dense spike trains are fragile,
  which is why `SNNModel.calibrate_activity()` exists. Encoders with strong
  temporal structure (`rate`, `population`) train best in this regime.
* **No hardware.** Nothing is measured on neuromorphic silicon; SynOps and
  neuron updates are analytical counts from the imported activity.
* **Sensor2Spike** is an external third-party package (optional dependency),
  integrated through the encoder interface; its coder-specific parameters are
  passed through `encoder_params`.
* **Innatera Talamo** is login-gated (Dev Portal); no code here depends on it.

## Possible next steps

1. Convolutional feature front-end (or event-frame CNN) shared by ANN and SNN.
2. Recurrent (LIF) layers with learned time constants and BPTT truncation.
3. Fixed-point/quantised SNN inference (`RoundAndClamp`-style) to quantify
   accuracy loss at 8-bit weights, mirroring a Talamo deployment step.
4. Larger budgets: 50+ epochs, latency/rate sweeps, per-class error analysis.
5. Talamo backend (if dev-portal credentials are provided) behind the existing
   `SNNModel` interface.
