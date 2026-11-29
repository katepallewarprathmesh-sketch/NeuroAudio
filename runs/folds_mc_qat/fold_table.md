| architecture | folds | held-out accuracy (mean ± std) | macro F1 (mean ± std) | parameters | train time (s) |
|---|---|---|---|---|---|
| SNN | 5 | 0.3705 ± 0.0262 | 0.3503 ± 0.0289 | 72,375 | 3554 |

Protocol: 5-fold cross-validation over the official ESC-50 folds; in each round the held-out fold is never used for training, model selection or encoder/normalisation fitting.
