#!/usr/bin/env python3
"""What each encoder costs in silicon, for the shipped network geometry.

    python tools/encoder_budget.py --out runs/encoder_budget.json

The first layer of a spiking network is wired to the encoder's output neurons, so
the encoder's width sets the synapse count before any hidden layer is chosen. This
tool measures that width for every encoder in the package and prices the whole
network against the digital budget of a Pulsar class part (384 neurons, 49,152
synapses, 32 neurons per core, 256 max pre-inputs) from the datasheet.

It exists because the synapse count in `runs/pulsar_fit_trained.json` is computed
for a 128 neuron encoder, and a 512 neuron encoder does not fit the same array.
Saying which encoder a budget belongs to is the difference between a measurement
and a claim.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATASHEET = {"neurons": 384, "synapses": 49_152, "cores": 12, "neurons_per_core": 32,
             "max_pre_inputs": 256}

# two geometries, because they answer different questions:
#   shipped     what the fold checkpoints were trained at, and it does not fit
#   fittable    the widest stack the digital array holds at the shipped encoder,
#               which was trained and measured (runs/accuracy_screen.json, fit192)
GEOMETRIES = {"shipped": (256, 128), "fittable": (192, 96)}
CLASSES = 50


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/encoder_budget.json")
    ap.add_argument("--n-mels", type=int, default=64)
    ap.add_argument("--geometry", default="shipped,fittable")
    args = ap.parse_args(argv)

    from neuroaudio._core.audio.features import build_extractor
    from neuroaudio._core.encoding.encoders import build_encoder

    cfg = {"kind": "logmel", "n_mels": args.n_mels, "n_mfcc": 40, "n_fft": 512,
           "hop_length": 512, "win_length": 512, "sample_rate": 22050, "duration": 5.0}
    extractor = build_extractor(cfg)
    wave = (np.random.RandomState(0).randn(22050 * 5).astype(np.float32) * 0.1)
    feats = extractor.extract_waveform(wave)
    batch = np.stack([feats] * 8)

    geometries = [g.strip() for g in args.geometry.split(",") if g.strip()]
    rows = []
    # every encoder sizes itself differently: population coding has a neuron count
    # per channel, the multi-channel event encoder has a power population and a
    # delay fan out, rate and delta are one neuron per channel. Ask each one.
    for name, extra in [("rate", {}), ("threshold", {}), ("delta", {}),
                        ("multichannel", {"power_neurons": 1}),
                        ("multichannel", {"power_neurons": 2}),
                        ("multichannel", {"power_neurons": 4}),
                        ("population", {"neurons_per_channel": 2}),
                        ("population", {"neurons_per_channel": 4}),
                        ("population", {"neurons_per_channel": 8}),
                        ("latency", {})]:
        enc = build_encoder({"encoder": name, "steps": 100, **extra})
        enc.fit(batch)
        spikes = enc.encode(batch[0])
        width = int(enc.num_neurons)
        for geom in geometries:
            hidden = GEOMETRIES[geom]
            fan = [width, hidden[0], hidden[1]]
            posts = [hidden[0], hidden[1], CLASSES]
            layer_synapses = [f * p for f, p in zip(fan, posts)]
            total = sum(layer_synapses)
            neurons = sum(posts)
            rows.append({
                "encoder": name, **extra, "geometry": geom,
                "hidden": list(hidden),
                "knob": ", ".join(f"{k}={v}" for k, v in extra.items()) or "default",
                "encoder_neurons": width,
                "spikes_per_window": int(spikes.sum()),
                "layer_synapses": layer_synapses,
                "synapses": total,
                "neurons": neurons,
                "cores": -(-neurons // DATASHEET["neurons_per_core"]),
                "fits_neurons": neurons <= DATASHEET["neurons"],
                "fits_synapses": total <= DATASHEET["synapses"],
                "fit_fraction": round(total / DATASHEET["synapses"], 3),
                "pre_inputs_ok": max(fan) <= DATASHEET["max_pre_inputs"],
            })

    out = ROOT / args.out
    out.write_text(json.dumps({
        "datasheet": DATASHEET,
        "geometry": {"hidden": {k: list(v) for k, v in GEOMETRIES.items()},
                     "classes": CLASSES,
                     "note": "shipped is what the fold checkpoints were trained at; "
                             "fittable is the widest stack the array holds at the "
                             "shipped encoder, and it was trained (fit192)"},
        "encoders": rows,
        "reading": ("an encoder of w neurons costs w * hidden[0] synapses in the first "
                    "layer. At the shipped widths, a 512 neuron encoder needs 98,304 "
                    "synapses against a 49,152 budget, so the 48k fit belongs to a 128 "
                    "neuron encoder, not to the shipped one."),
    }, indent=1))

    print(f"{'encoder':<26}{'geom':>10}{'neurons':>8}{'synapses':>10}{'cores':>6}{'fit':>5}")
    for r in rows:
        tag = f"{r['encoder']} {r['knob']}"
        print(f"{tag:<26}{r['geometry']:>10}{r['neurons']:>8}{r['synapses']:>10}"
              f"{r['cores']:>6}{'yes' if r['fits_synapses'] else 'no':>5}")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
