| architecture | folds | held-out accuracy (mean ± std) | macro F1 (mean ± std) | parameters | train time (s) |
|---|---|---|---|---|---|
| ANN | 5 | 0.2475 ± 0.0220 | 0.2150 ± 0.0206 | 3,578,546 | 160 |
| SNN | 5 | 0.3460 ± 0.0166 | 0.3164 ± 0.0098 | 72,375 | 1859 |

Protocol: 5-fold cross-validation over the official ESC-50 folds; in each round the held-out fold is never used for training, model selection or encoder/normalisation fitting.
