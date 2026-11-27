| run | arch | encoder | params | val acc | **test acc** | macro F1 | spikes/sample | mean FR | SynOps | SynOps/MACs | infer ms/sample | train s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ann_logmel | ann | — | 1781106 | 0.282 | **0.217** | 0.180 | — | — | — | — | 0.059 | 18 |
| snn_delta | snn | delta | 15735 | 0.037 | **0.022** | 0.003 | 3,187 | 0.0888 | 34,242,400 | 0.173 | 1.824 | 61 |
| snn_latency | snn | latency | 28023 | 0.203 | **0.168** | 0.124 | 512 | 0.2175 | 54,471,936 | 0.153 | 2.536 | 70 |
| snn_population | snn | population | 28023 | 0.300 | **0.253** | 0.217 | 8,103 | 0.2414 | 125,579,968 | 0.353 | 1.344 | 68 |
| snn_rate | snn | rate | 13687 | 0.145 | **0.120** | 0.078 | 1,532 | 0.1960 | 51,327,552 | 0.298 | 0.918 | 58 |
| snn_threshold | snn | threshold | 13687 | 0.102 | **0.052** | 0.030 | 62 | 0.1931 | 46,689,936 | 0.271 | 1.227 | 59 |

Notes: split = official ESC-50 protocol (train folds 1-3 / val fold 4 / test fold 5); spike counts, firing rates and SynOps are activity counters — they are **not** energy measurements. Inference latency is model-only (features and spike encoding excluded).
