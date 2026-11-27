# Run artefacts

| path | what |
|---|---|
| `summary.json`, `comparison.md`, `neurobench.json`, `streaming.json`, `sensor2spike.json` | aggregate results of the default-protocol sweep |
| `<tag>/` (e.g. `snn_population/`) | one trained model: `manifest.json`, `history.json`, `dataset.json`, `experiment.json`, `model.pt`, `results/<split>.json` + confusion/training plots |
| `folds/` | 5-fold cross-validation (`summary.json`, `fold_table.md`, one dir per fold/architecture) |
| `folds_population/` | 5-fold CV for the population-coded SNN |

Model weights (`model.pt`, 8-15 MB each) are kept only for the runs used by the
examples (`ann_logmel`, `snn_population`, `snn_rate`, `snn_latency`,
`folds/ann_fold1`, `folds/snn_fold1`, `folds_population/snn_fold1`) to keep the
repository small; every other run's weights are reproducible by re-running
`tools/run_experiments.py` or `tools/run_fold_experiments.py` (both resume from
`summary.json`).
