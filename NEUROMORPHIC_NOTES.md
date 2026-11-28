# Neuromorphic notes: principles, neurons, event coding, methodology

Reference material for the two questions that decide whether a spiking audio
system is real neuromorphic engineering or a classifier with spikes bolted on:
*how is the signal turned into events*, and *what does a neuron actually
integrate*.

## 0. Principles this project is built on

1. **Computation is events, not frames.** Information is carried by *when* a
   neuron fires. A frame-by-frame classifier with spikes glued to its input is
   not an event-driven system; the encoders here produce binary spike trains and
   the network integrates them over time.
2. **Cost is activity.** An event-driven processor pays per synaptic event and
   per membrane update, not per multiply-accumulate. Sparsity is therefore a
   first-class metric — reported, trained for, and used to estimate memory and
   energy.
3. **State is local.** Every neuron has a membrane (and optionally an adaptation)
   state, updated with a leak, a threshold and a reset. That is what makes
   streaming inference possible: the network can be stepped one time bin at a
   time with the same code path it trains with.
4. **Integer datapaths, not float datapaths.** Weights are symmetric integers
   with per-layer scales, membrane states are 16-bit, decay is an integer
   fraction. The accuracy cost of that move is measured, not assumed.
5. **Honest numbers.** Measured, simulated and estimated results are labelled.
   No silicon claims, no energy claims without a declared cost model, no
   test-set tuning.

## 1. LIF neuron, mathematically

Discrete leaky integrate-and-fire with linear leakage, one step:

```
mem[t] = beta · mem[t-1] + x[t]                  integrate with leak
spk[t] = Θ(mem[t] - theta)                       fire
mem[t] = mem[t] - spk[t] · theta                 reset by subtraction
```

`beta ∈ (0, 1)` is the membrane decay per step (`beta = exp(-dt / tau)` for a
time constant `tau`), `theta` the firing threshold. The reset-by-subtraction form
keeps the residual above threshold, which is what a fixed-point datapath does
with a single subtract — no reset gate, no division.

**Surrogate gradient.** `Θ` has zero derivative almost everywhere, so training
uses the fast-sigmoid surrogate (Zenke & Ganguli, 2018):

```
forward :  Θ(u)
backward:  1 / (1 + slope · |u|)^2      (slope = 25 in this repository)
```

**Adaptive LIF (ALIF).** A second state `b[t]` raises the threshold after each
spike, so a neuron has short-term memory and stops firing during sustained drive:

```
thr[t] = theta + b[t-1]
b[t]   = rho · b[t-1] + increment · spk[t]
```

Two states, two decays, one comparison — still integer friendly. It is exposed as
`--neuron adaptive`.

**Rate decoding.** The readout layer accumulates evidence two ways over the
simulation window: a leaky membrane mean (`mem_acc = beta·mem_acc + (1-beta)·I`)
and the readout spike rate. Logits are a learned mixture of both, which behaves
better than last-step-only decoding on audio.

## 2. Encoding methods

All coders map `(channels, frames)` features to `(steps, neurons)` binary spikes.

| coder | rule | information kept | spikes |
|---|---|---|---|
| rate | `p ∝ amplitude`, error-diffused or Poisson | level | high |
| latency | time-to-first-spike of Gaussian tuning curves | level + order | 1 per neuron |
| population | Gaussian receptive fields, error-diffused | level (fine) | medium |
| delta | sigma-delta up/down on the reconstruction error | change | medium |
| threshold | crossing + refractory | change | low |
| event | per-band onset detection, delay-coded arrival | transients + timing | very low |
| multichannel | onsets + sigma-delta + band power | transients, change, level | medium |

Delay coding: an onset at frame `f` is emitted on the input neuron for
`f`'s delay class, as a `burst_steps`-long pulse, so the *time* of the event is
part of the code rather than being smeared over a rate. Only one spike per neuron
per step is allowed, exactly like a hardware delay line.

**Multi-channel coding** offsets three independent event streams per band into one
spike tensor. It exists because onsets alone are too sparse for a dense LIF stack
(a few hundred spikes per clip), while frame-by-frame rate coding saturates the
first layer with near-duplicate inputs. Combining both families recovers
transient *and* sustained information at a lower spike budget than population
coding.

## 3. Experimental methodology

* **Data**: ESC-50 (2 000 clips, 50 classes). 5-fold cross-validation over the
  official folds for headline numbers; fold 5 held out, fold 4 as validation for
  the ablation studies. No clip appears in two splits (`Split.audit()`).
* **Leakage control**: feature statistics, encoder ranges, SNN activity
  calibration, quantisation scales and model selection are all fitted on
  training data only. No test-set tuning: the ablation table reports the
  validation-selected checkpoint, and the test column is evaluated once.
* **Budget**: CPU-only, 2 threads. Ablations: 20 epochs, batch 64, hidden
  (256, 128), population or multichannel coding, 100 steps unless stated.
  Seeds fixed at 0.
* **Metrics**: accuracy, macro F1, parameters, spikes per sample, firing rate,
  neuron updates, synaptic operations, latency. Reported together, every time.
* **Negative results are kept**: augmentation, adaptive LIF, recurrence, the
  onset-only coder and heavy sparsity penalties all appear in the results with
  their measured numbers (see `RESULTS.md`).

## 4. Hardware model

The integer datapath (`_core/deploy/fixedpoint.py`) mirrors the float model step
by step:

```
current  = W_q · spikes                      integer MACs, per-channel scale
mem      = (decay_q · mem) >> decay_bits + current_q
spike    = mem > theta_q
mem      = mem - spike · theta_q             saturating 16-bit state
```

Resource accounting (`_core/deploy/hardware.py`) converts measured activity into
memory (weights + state), synaptic operations (dense bound and event-driven
bound) and an energy *estimate* from declared per-operation costs. The three
classes of number — measured, simulated, estimated — are labelled in every
report.
