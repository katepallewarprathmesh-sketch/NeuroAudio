# NeuroAudio architecture

Audio → events → spiking network → decision, with every stage measured for cost.

```
            ┌──────────────────────────────────────────────────────────────┐
 microphone │  preprocess → log-Mel/MFCC → event coding → SNN → decision    │
   / file   │  22 050 Hz    64×216 frames   binary spikes   LIF stack      │
            └──────────────────────────────────────────────────────────────┘
                     │                  │               │            │
              streaming windows   6 coders +      adaptive LIF,  membrane +
             (real-time mode)   multi-channel    recurrence,      rate decode
                 onset events    sparse synapses
                                        │
                             fixed-point path, quantisation,
                             resource + energy estimates
```

## 1. Signal processing (host side)

`_core/audio/preprocessing.py` normalises any input (mono/stereo/multichannel, any
sample rate, any duration) to mono 22 050 Hz, peak-normalised, 5.0 s.
`_core/audio/features.py` produces log-Mel (64×216) or MFCC (40×216). Frame size
and hop are configurable; both are part of the feature-cache fingerprint, so a
cached feature set can never be silently mixed with a different geometry.

Streaming (`_core/inference/streaming.py`) keeps the receptive field intact for
short windows by padding with real context or stretching time, adds end-aligned
tail windows so no audio is dropped, and reports a per-window fidelity score.

## 2. Event encoding (the neuromorphic front-end)

Every coder implements one interface (`fit` on training data, `encode` to binary
`(N, steps, neurons)` uint8, exact `get_state()` round-trip):

| coder | neurons / channel | principle |
|---|---|---|
| `rate` | 1 | amplitude → firing rate, error diffusion or Poisson |
| `latency` | 8 | Gaussian tuning curves, time-to-first-spike |
| `population` | 8 | Gaussian receptive-field population |
| `delta` | 2 | sigma-delta up/down neurons |
| `threshold` | 1 | threshold crossing + refractory period |
| `event` | 2 × delay classes | onset detection + delay-coded spike times |
| `multichannel` | delay classes + 2 + 4 | onsets **and** sigma-delta **and** band power |

`multichannel` is the coding the benchmark ships with: acoustic information
arrives on asynchronous channels (a transient happened, the band is still moving,
the band is this loud), so the network sees transients *and* sustained content in
one binary spike train — with fewer input spikes than a frame-by-frame population
code.

## 3. Spiking network (`_core/models/`)

`Linear → LIF → Linear → LIF → readout LIF → membrane + rate decode`

* **Neuron**: digital LIF with linear leakage (`mem = beta·mem + x`), threshold,
  reset by subtraction. `AdaptiveLifLayer` adds a second state (a threshold
  offset that rises with firing), giving short-term memory at the cost of one
  extra state per neuron.
* **Back-ends**: snnTorch or an in-house reference implementation with a
  fast-sigmoid surrogate gradient; the unit tests check they produce identical
  spike trains. **Note for deployment**: snnTorch compresses the decay
  (`beta = sigmoid(rho)`), so a *trained* `learn_beta` model must be exported with
  the effective decay, which the fixed-point path reads directly from the layer.
* **Synapses**: dense, optionally structured-sparse (a per-output prune mask
  baked into the weights and re-applied each step) and optionally recurrent
  (previous-step spikes feed the same layer's membrane).
* **Temporal pooling**: mean over all steps, or late-step pooling (the last
  quarter of the simulation), which gave the largest single accuracy gain on
  audio.
* **Decoding**: class evidence is a mixture of a leaky membrane accumulator and
  the readout spike rate, averaged over sliding time slices — an explicit rate
  decoder, the same convention a digital readout uses.
* **Activity calibration** (training data only): each layer's weight scale is
  bisected so the stack starts at a target firing rate, which is the difference
  between "spiking network trains" and "spiking network is silent".

## 4. Learning (`_core/models/training.py`)

Backpropagation-through-time on binary spikes, AdamW + cosine schedule, gradient
clipping, label smoothing, validation-based early stopping, fixed seeds, cached
features. Optional spike-activity penalty (`_core/models/sparsity.py`) with a
firing-rate controller. Quantisation-aware fine-tuning (`_core/deploy/qat.py`)
trains against the integer weight grid with a straight-through estimator before
deployment.

## 5. Hardware-aware inference (`_core/deploy/`)

| module | what it does |
|---|---|
| `fixedpoint.py` | integer datapath: integer weights, 16-bit membrane, integer decay, saturating states |
| `qat.py` | fake-quant linear layers + fine-tune against the integer grid |
| `hardware.py` | memory, SynOps, latency and energy accounting with declared assumptions |
| `backends.py` | device contract, host parity check, 8-bit per-layer weights, artefact export |

Every number in a hardware report carries its kind: **measured** (latency, spike
activity), **simulated** (integer datapath accuracy), **estimated** (memory,
synaptic operations, energy). Energy is always an estimate from declared
per-operation costs; no silicon claim is made anywhere in this repository.

## 6. Decision and control (`neuroaudio/api.py`, `cli.py`)

`AudioClassifier` exposes `train / evaluate / predict / stream / deploy`, with a
CLI over the same surface, `manifest.json` checkpoints that record every
configuration choice, class probabilities + top-2 margin + calibrated confidence,
and a wake-up style decision (`stream()` returns per-window labels and the
aggregated decision, so a downstream controller can act on confidence).
