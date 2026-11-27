| run | arch | encoder | params | val acc | **test acc** | macro F1 | spikes/sample | mean FR | SynOps | SynOps/MACs | infer ms/sample | train s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ann_logmel | ann | — | 1781106 | 0.312 | **0.253** | 0.212 | — | — | — | — | 0.055 | 17 |
| ann_logmel_seed1 | ann | — | 1781106 | 0.210 | **0.193** | 0.151 | — | — | — | — | 0.055 | 14 |
| ann_logmel_seed2 | ann | — | 1781106 | 0.263 | **0.212** | 0.166 | — | — | — | — | 0.055 | 14 |
| snn_delta | snn | delta | 15735 | 0.037 | **0.022** | 0.003 | 3,187 | 0.0888 | 34,242,400 | 0.173 | 1.795 | 57 |
| snn_latency | snn | latency | 28023 | 0.203 | **0.168** | 0.124 | 512 | 0.2175 | 54,471,936 | 0.153 | 3.341 | 77 |
| snn_population | snn | population | 28023 | 0.300 | **0.253** | 0.217 | 8,103 | 0.2414 | 125,579,968 | 0.353 | 1.210 | 446 |
| snn_rate | snn | rate | 13687 | 0.145 | **0.120** | 0.078 | 1,532 | 0.1960 | 51,327,552 | 0.298 | 0.891 | 62 |
| snn_rate_seed1 | snn | rate | 13687 | 0.098 | **0.095** | 0.052 | 1,532 | 0.1866 | 48,852,288 | 0.284 | 0.862 | 33 |
| snn_rate_seed2 | snn | rate | 13687 | 0.085 | **0.083** | 0.035 | 1,532 | 0.1737 | 46,578,560 | 0.271 | 0.921 | 32 |
| snn_threshold | snn | threshold | 13687 | 0.102 | **0.052** | 0.030 | 62 | 0.1931 | 46,689,936 | 0.271 | 1.086 | 56 |

Notes: split = official ESC-50 protocol (train folds 1-3 / val fold 4 / test fold 5); spike counts, firing rates and SynOps are activity counters — they are **not** energy measurements. Inference latency is model-only (features and spike encoding excluded).
