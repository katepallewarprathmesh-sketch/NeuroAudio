| architecture | folds | held-out accuracy (mean ± std) | macro F1 (mean ± std) | parameters | train time (s) |
|---|---|---|---|---|---|
| SNN | 5 | 0.3710 ± 0.0309 | 0.3537 ± 0.0248 | 72,375 | 2865 |

Protocol: 5-fold cross-validation over the official ESC-50 folds; in each round the held-out fold is never used for training, model selection or encoder/normalisation fitting.
