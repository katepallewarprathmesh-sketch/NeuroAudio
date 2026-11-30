# NeuroAudio

Always-on audio intelligence for constrained hardware. Sound becomes spikes, a
spiking network classifies it, and a controller decides how much computation each
moment deserves. Runs on one CPU core today; sized against a published
neuromorphic array.

This page is the product view: what you can call, what it costs, and which file
proves each number. The research view, including the negative results and the open
questions, lives in the repository notes.

---

## One command

```bash
pip install -e ".[snn,viz]"
neuroaudio train --arch snn --encoder multichannel --epochs 40
neuroaudio evaluate runs/<run_dir>
```

Three lines from a checkout to a trained, evaluated, event-budgeted classifier.

## One call

```python
from neuroaudio import AudioClassifier

clf = AudioClassifier.load("runs/folds_mc/snn_fold5")
pred = clf.predict("doorbell.wav")
pred.label            # 'door_wood_knock'
pred.confidence       # 0.31
pred.latency_ms       # measured on this machine, this call
```

```bash
python tools/live_demo.py --checkpoint runs/folds_mc/snn_fold5 \
    --audio doorbell.wav --port 8010 --realtime
# GET /state returns the decision, the events it cost, the spike raster,
# the band energies, the controller's step budget, and the measured latency
# POST /upload classifies a recording and returns the same state
```

The dashboard, the demo film and the film's narration are all produced by these two
endpoints. There is no separate demo path.

## Interface surface

| Surface | What it is | Where |
|---|---|---|
| Python API | `AudioClassifier`: train, evaluate, predict, predict_features | `neuroaudio/api.py` |
| CLI | `neuroaudio train`, `evaluate`, `explain`, `benchmark` | `neuroaudio/cli.py` |
| HTTP | `GET /state`, `POST /upload`, `GET /audio`, `GET /film` | `tools/live_demo.py` |
| Batch | fixed-point and event-driven execution, no framework at run time | `neuroaudio/_core/deploy/` |
| Export | NIR graph, with an independent parity check of the exported graph | `neuroaudio/_core/export/`, `tools/export_nir.py` |

## What it costs, as measured

| Property | Value | Artefact |
|---|---|---|
| Inference latency, one CPU core | 1.148 ms, 870.9 samples/s | `runs/hardware.json` |
| INT8 weight footprint | 72,372 B | `runs/hardware.json` |
| Neuron state per inference | 922 B | `runs/hardware.json` |
| Synaptic events per window, adaptive | 4.92 M at 85 steps, 5.80 M at 100 | `runs/budget_sweep.json` |
| Event savings against the dense bound | 18 to 27 percent per window | `runs/adaptive.json` |
| Fit against a published digital array | 338 neurons, 47,808 synapses, 11 of 12 cores, for the 128 neuron encoder | `runs/pulsar_fit_trained.json` |
| Encoder width, which sets that fit | 128 neurons fits, the 512 neuron encoder used by the shipped checkpoints does not | `runs/encoder_budget.json` |
| Fixed point vs float agreement | 89.25 percent top-1, 0.3825 held-out accuracy at 32-bit state | `runs/quantization.json` |
| Accuracy, five-fold cross-validation | 0.3710 plus or minus 0.0309 | `runs/folds_mc/fold_table.md` |

Every row is a file in the repository, produced by a tool in `tools/`, and the
README links the command that regenerates it.

## Deployment shape

The model is a two-layer spiking network with a 50-way readout: 338 neurons and
47,808 synapses with a 128 neuron encoder, integer weights, fixed-point membrane
state. That is inside the digital budget of a Pulsar class part (384 neurons, 49,152
synapses, 12 cores), and the fit is checked against the datasheet rather than
assumed: `tools/pulsar_fit.py`.

The encoder is what decides that fit. The multi-channel event encoder used by the
shipped checkpoints produces 512 input neurons, which needs 121,536 first-layer
synapses and therefore does not fit the same part; the population encoder at two
neurons per band produces 128 and does. Both are measured in
`runs/encoder_budget.json`, and the fitting front end is the one being trained now.

Today it executes on the host: `neuroaudio/_core/deploy/sparse_exec.py` runs the
network event by event, touching only the synapses whose pre-neuron spiked, with
weights and state in fixed point. Moving it onto a neuromorphic part means
registering a backend that consumes the same exported graph
(`neuroaudio/_core/deploy/backends.py`); the graph, the weights and the parity check
are already there. No vendor compiler has been run and no neuromorphic silicon has
been touched, so nothing on this page depends on either.

## The controller

Adaptive event-budget intelligence, the piece that makes the network affordable at
always-on duty cycle:

1. monitor the encoder's activity and the network's firing rate,
2. compare the current decision's confidence with its own recent history,
3. spend the full budget when the answer is not settled, trim it when it is,
4. report what each decision cost beside what it decided.

The budget sweep, the adaptive arm and the fixed-policy baseline are all in
`runs/`, measured over the same held-out clips with the same weights.

## Licence and data

Code is MIT. The demo audio is ESC-50 (CC BY-NC 3.0, Piczak 2015), fold 5, mixed
only for the demo. No pretrained weights are used anywhere in the pipeline.
