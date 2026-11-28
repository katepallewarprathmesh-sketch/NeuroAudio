# Results

Every number here is reproducible from this repository; the artefact path is given
next to each table. Measured, simulated and estimated results are labelled.

## Headline (5-fold cross-validation, official ESC-50 folds, CPU, 20 epochs)

| model | coding | pooling | accuracy | parameters | artefact |
|---|---|---|---|---|---|
| ANN (MLP) | — | — | 0.2560 ± 0.0291 | 3.58 M | `runs/folds/fold_table.md` |
| SNN baseline | population | mean | 0.3460 ± 0.0166 | 72.4 K | `runs/folds/fold_table.md` |
| **SNN multi-channel events** | multichannel | late-step | **0.3710 ± 0.0309** | 72.4 K | `runs/folds_mc/fold_table.md` |

## Architecture ablations (fold 4 val / fold 5 test, 20 epochs, seed 0)

`runs/ablations.json`

| variant | val | test | firing rate | input spikes/clip |
|---|---|---|---|---|
| baseline LIF, population coding, mean pooling | 0.3875 | 0.3025 | 0.244 | 32.0 |
| adaptive LIF | 0.2650 | 0.2150 | 0.265 | 32.0 |
| recurrent hidden synapses | 0.3800 | 0.3125 | 0.224 | 32.0 |
| structured sparse synapses (50 %) | 0.3950 | 0.3375 | 0.267 | 32.0 |
| late-step temporal pooling | 0.3975 | 0.3325 | 0.245 | 32.0 |
| adaptive + recurrent | 0.2375 | 0.2100 | 0.265 | 32.0 |
| **multi-channel event coding** | 0.4425 | 0.3550 | 0.225 | 26.2 |
| multi-channel, onset budget 6 | 0.4400 | 0.3550 | 0.231 | 26.5 |
| multi-channel, 8 power neurons | 0.3225 | 0.2600 | 0.254 | 36.1 |
| multi-channel + recurrent | 0.4250 | 0.3375 | 0.213 | 26.2 |
| multi-channel + sparse synapses | 0.4225 | 0.3525 | 0.252 | 26.2 |
| **multi-channel + late-step pooling** | 0.4350 | **0.3725** | 0.221 | 26.2 |
| multi-channel + late pooling + sparse + recurrent | 0.4375 | 0.3325 | 0.217 | 26.2 |

What the table says:

* **Coding beats architecture.** The front-end that carries transients, change
  *and* level is worth more than any change inside the network (+5.3 points), and
  it does so with 20 % fewer input spikes.
* **Temporal pooling is the cheapest structural win** (+2.0 points on top of the
  coding, zero extra parameters).
* **Sparse synapses are free.** 50 % of hidden synapses pruned costs nothing in
  accuracy, which is exactly what a constrained neuromorphic core wants.
* **Adaptive LIF and recurrence are not free wins** in this budget. Both add
  temporal memory; both trade away the sustained firing the readout integrates.
  They ship as options with their measured numbers attached.

## Spike-coding comparison (matched protocol)

`runs/event_coding.json`, `runs/coding2.json`

| coding | input spikes/clip | test accuracy |
|---|---|---|
| raw frames + latency | 1.0 | 0.2675 |
| population | 32.0 | 0.3025 |
| rate | 47.9 | 0.1400 |
| onset events only (delay classes 2) | 2.9 | 0.0425 |
| onset events only (delay classes 4) | 1.5 | 0.0325 |
| **multi-channel events** | 26.2 | **0.3550** |

Onsets alone are too sparse for a dense LIF stack (a few hundred spikes per clip
against 38 400 membrane updates). Multi-channel coding keeps the event character
and restores the information the network needs.

## Accuracy vs sparsity

`runs/sparsity.json`, `runs/sparsity.png`

| spike penalty | test accuracy | readout firing rate |
|---|---|---|
| 0.00 | 0.3025 | 0.244 |
| 0.05 | 0.3200 | 0.252 |
| 0.20 | 0.2500 | 0.406 |
| 1.00 | 0.0450 | 0.423 |

Light shaping is accuracy-neutral; heavy shaping pushes the optimiser into louder
readout spikes instead of silence — the reason `SparsityController` acts per
layer on a target rate rather than on one global weight.

## Hardware-oriented report (simulated / estimated, labelled)

`runs/resources.json`, `runs/deployment.json`, `runs/hardware.json`

| quantity | value | kind |
|---|---|---|
| parameters (fold-5 model) | 72.4 K | measured |
| weight storage, int8 / fp32 | 70.7 KB / 282.7 KB | estimated |
| neuron updates per inference | 38.4 K | measured |
| synaptic operations, dense / event-driven | 7.19 M / 1.55 M | measured + estimated |
| firing rate | 0.215 | measured |
| latency per sample (2 threads) | 4.40 ms (model + encoder) | measured |
| host/device top-1 agreement | 1.000 | measured |
| latency per sample (shipped model) | 1.29 ms, 776 samples/s | measured |
| float accuracy (hold-out batch) | 0.3359 | measured |
| int8 weights, post-training | 0.2031 (−13.3 points) | simulated |
| int8 weights after QAT (3 epochs) | 0.2344 (+3.1 points recovered) | simulated |
| INT4 weights | 0.2344 | simulated |
| energy per inference | 0.0052 mJ | estimated, `energy_is_estimate: true` |

Quantisation is the one place where the network resists: its weights are tightly
clustered, so symmetric per-channel int8 throws away resolution
(`runs/quantization.json`). Quantisation-aware fine-tuning recovers part of the
loss; the honest conclusion is that 8-bit deployment needs QAT **during**
training, not post-training rounding.

## Failed and rejected experiments

Kept on purpose — these are results too.

| experiment | outcome | why it failed |
|---|---|---|
| feature-space augmentation (roll, gain, band shift, SpecMask) | 0.3025 → 0.1800 | destroys the time-frequency correspondence the event coders rely on |
| onset-event coding as the only channel | 0.0425 | 2.9 spikes/clip starves a dense LIF stack (a linear probe on the same spikes reaches 1.0 train accuracy, so the information is there) |
| adaptive LIF | −8.8 points | threshold adaptation suppresses sustained firing the readout integrates |
| recurrence + event coding | −3.5 points | extra capacity overfits 1 200 training clips |
| heavier sparsity penalties | −25 points at 0.2 | optimiser trades hidden silence for louder readout spikes |
| pretrained CNN / audio backbones | rejected | off-thesis for a spiking, hardware-aligned system |
