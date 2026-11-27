# Experiment artefacts

Aggregate results of the CPU-based ANN/SNN study, kept in the repository so the
numbers in the top-level README can be reviewed without re-running anything.

| path | what |
|---|---|
| `summary.json` | every run of the default-protocol sweep |
| `comparison.md` | ANN vs SNN and encoder-vs-encoder table |
| `neurobench.json` | NeuroBench-style records (`energy: null` by design) |
| `streaming.json` | windowed-inference accuracy, stability, latency |
| `sensor2spike.json` | encoder-interface verification for the Sensor2Spike adapter |
| `folds/`, `folds_population/` | 5-fold cross-validation summaries and per-fold reports |
| `<tag>/` | one run: `manifest.json`, `history.json`, `dataset.json`, `experiment.json`, `results/<split>.json` and plots |

Model weights (`model.pt`) are git-ignored: they are 0.06-14 MB each and every
one of them is reproducible with `tools/run_experiments.py` or
`tools/run_fold_experiments.py` (both resume from `summary.json`). A single small
checkpoint, `snn_rate/model.pt`, is the one used by the `predict` example.
