# runs/ — experiment evidence

JSON + PNG only; model weights (`*.pt`) are excluded by `.gitignore` and are
reproduced by re-running `tools/`.

| path | content |
|---|---|
| `summary.json` | per-run metrics for every model in the protocol sweep |
| `comparison.md` | one table, all six runs (auto-generated) |
| `neurobench.json` | NeuroBench-style records (`energy: null` — no energy claims) |
| `streaming.json` | streaming benchmark: whole-clip vs window vote vs posterior, fidelity, latency |
| `<run>/manifest.json` | exact configuration of that checkpoint (features, encoder, transform, seed) |
| `<run>/experiment.{json,md}`, `*.png` | metrics, confusion matrix, training curves |
| `folds/fold_table.md` | 5-fold cross-validation summary |
| `folds/<arch>_fold<k>/` | per-fold run artefacts |
| `sensor2spike.json` | adapter round-trip evidence for all ten codings |
| `deployment.json` | device boundary, host-parity result and quantisation settings |
| `event_coding.json` | matched comparison of raw-frame coders vs onset-event coding |
| `sparsity.json`, `sparsity.png` | accuracy vs spike-activity trade-off across penalty strengths |
| `benchmarks.json`, `benchmarks*.png` | CPU latency per sample (encoder + model) and timestep scaling |
| `resources.json` | hardware-aware resource budget: storage, neuron updates, SynOps, event savings |
| `ablations.json` | 13-variant ablation: coding, adaptive LIF, recurrence, sparsity, pooling |
| `folds_mc/fold_table.md` | 5-fold result for the shipped multi-channel recipe |
| `hardware.json` | memory, SynOps, latency, energy estimate, integer-format comparison |
| `quantization.json` | post-training int8 vs quantisation-aware fine-tuning, measured |

Reproduce:

```bash
python tools/run_experiments.py      --data ../data/esc50 --out runs
python tools/run_fold_experiments.py --data ../data/esc50 --out runs/folds --epochs 40
python tools/run_streaming_eval.py   --checkpoint runs/folds/snn_fold5 --data ../data/esc50
python tools/verify_sensor2spike.py
python tools/resource_estimate.py --run runs/folds/snn_fold5 --neurons-per-sample 8258 \
    --out runs/resources.json
python tools/hardware_report.py --run runs/folds_mc/snn_fold5 --data ../data/esc50 \
    --out runs/hardware.json
python tools/run_fold_experiments.py --data ../data/esc50 --out runs/folds_mc \
    --kinds snn --encoder multichannel --temporal-pooling last --epochs 40
neuroaudio deploy runs/folds/snn_fold5 --device host --data ../data/esc50
```
| `sparse_exec.json` | dense vs event-driven execution: parity, synaptic events, latency, break-even density |
| `adaptive.json` | adaptive vs fixed encoding/budget/gating, plus the sliding-window arm |
| `budget_sweep.json` | accuracy vs simulation-step budget (the controller's ceiling) |
| `density_sweep.json` | accuracy vs encoder event density (the controller's safe range) |
| `class_analysis.json` | per-class precision/recall/F1, confusions and confidence of errors |
| `seeds.json` | three-seed validation of the coding configurations |
| `baseline/` | frozen fold-1 reference checkpoint (gzipped) with config, split and SHA-256 |
| `folds_mc_qat/` | the 5-fold sweep repeated with quantisation-aware fine-tuning |
