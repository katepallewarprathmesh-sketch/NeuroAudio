| architecture | folds | held-out accuracy (mean ± std) | macro F1 (mean ± std) | parameters | train time (s) |
|---|---|---|---|---|---|
| ANN | 5 | 0.2505 ± 0.0230 | 0.2142 ± 0.0199 | 3,578,546 | 141 |
| SNN | 5 | 0.2115 ± 0.0276 | 0.1768 ± 0.0230 | 43,703 | 1540 |

Protocol: 5-fold cross-validation over the official ESC-50 folds; in each round the held-out fold is never used for training, model selection or encoder/normalisation fitting.
