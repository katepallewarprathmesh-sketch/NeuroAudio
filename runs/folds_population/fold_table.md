| architecture | folds | held-out accuracy (mean ± std) | macro F1 (mean ± std) | parameters | train time (s) |
|---|---|---|---|---|---|
| SNN | 5 | 0.3025 ± 0.0409 | 0.2761 ± 0.0378 | 72,375 | 1432 |

Protocol: 5-fold cross-validation over the official ESC-50 folds; in each round the held-out fold is never used for training, model selection or encoder/normalisation fitting.
