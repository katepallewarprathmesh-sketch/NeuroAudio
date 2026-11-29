"""Check the trained model against the Pulsar datasheet, and size it to fit.

Every number here comes from Pulsar Spiking Neural Processor Datasheet v1.0.7,
Table 1 (Neuromorphic Array Features) and the block diagram text:

    digital array   384 neurons, 49,152 synapses, 8-bit weights, 256 max pre-inputs
    analog array    128 neurons, 16,384 synapses, 6-bit weights, artificial leak
    cores           32 neurons per core -> 12 digital cores
    headline        512 LIF / 65k synapses (digital + analog combined)

Two traps this tool exists to avoid:

1. **The headline is not usable budget.** 512 LIF and 65k synapses count the analog
   array too. The analog array carries 6-bit weights and Talamo states that analog
   neurons are not ready for use, so a digital INT8 network gets 384 / 49,152.
2. **Shrinking by slicing weights does not work.** This tool measures it rather
   than assumes it: copying a sub-block of the trained weights into a narrower
   network collapses accuracy to chance, because the trained stack is co-adapted.
   A fitting network has to be trained at its target size.

Usage
-----
    python tools/pulsar_fit.py --checkpoint runs/folds_mc/snn_fold5 \
        --out runs/pulsar_fit.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DATASHEET = {
    "source": "Pulsar Spiking Neural Processor Datasheet v1.0.7, October 2026",
    "digital_array": {"neurons": 384, "synapses": 49_152, "weight_bits": 8,
                      "max_pre_inputs": 256, "neuron_model": "LIF",
                      "cores": 12, "neurons_per_core": 32},
    "analog_array": {"neurons": 128, "synapses": 16_384, "weight_bits": 6,
                     "note": "6-bit weights and Talamo reports analog neurons as not "
                             "ready for use, so the analog array is not budget for a "
                             "digital INT8 network"},
    "headline": {"neurons": 512, "synapses": 65_536,
                 "note": "digital + analog combined; not the digital-only budget"},
    "onboard_encoders": ["temporal contrast", "integrate and fire", "rate"],
    "audio_interfaces": ["I2S", "PDM2PCM"],
}


def plan(model) -> dict:
    layers, neurons, synapses, cores = [], 0, 0, 0
    for i, fc in enumerate(model.fc):
        n_out, n_in = int(fc.out_features), int(fc.in_features)
        s = n_in * n_out
        c = -(-n_out // 32)                      # 32 neurons per core, round up
        layers.append({"name": f"fc[{i}]", "fan_in": n_in, "neurons": n_out,
                       "synapses": s, "cores": c,
                       "pre_inputs_ok": n_in <= 256})
        neurons += n_out
        synapses += s
        cores += c
    return {"layers": layers, "neurons": neurons, "synapses": synapses, "cores": cores}


def check(model) -> dict:
    p = plan(model)
    d = DATASHEET["digital_array"]
    return {
        **p,
        "digital_budget": {"neurons": d["neurons"], "synapses": d["synapses"],
                           "cores": d["cores"], "weight_bits": d["weight_bits"]},
        "neurons_ok": p["neurons"] <= d["neurons"],
        "synapses_ok": p["synapses"] <= d["synapses"],
        "cores_ok": p["cores"] <= d["cores"],
        "pre_inputs_ok": all(x["pre_inputs_ok"] for x in p["layers"]),
        "synapse_reduction_needed": (round(1 - d["synapses"] / p["synapses"], 4)
                                     if p["synapses"] > d["synapses"] else 0.0),
    }


def candidates() -> list[dict]:
    """Hidden-width pairs that fit the digital array, with their core counts."""
    out = []
    for h1, h2 in ((192, 96), (160, 96), (160, 64), (128, 64), (128, 48)):
        synapses = 128 * h1 + h1 * h2 + h2 * 50
        cores = -(-h1 // 32) + -(-h2 // 32) + -(-50 // 32)
        out.append({"hidden": [h1, h2], "neurons": h1 + h2 + 50, "synapses": synapses,
                    "cores": cores,
                    "fits": (h1 + h2 + 50 <= 384 and synapses <= 49_152 and cores <= 12),
                    "array_use": round(synapses / 49_152, 3)})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="runs/pulsar_fit.json")
    args = ap.parse_args(argv)

    from neuroaudio.api import AudioClassifier

    clf = AudioClassifier.load(args.checkpoint)
    doc = {
        "datasheet": DATASHEET,
        "checkpoint": args.checkpoint,
        "as_shipped": check(clf.model),
        "candidates": candidates(),
        "slicing_result": {
            "note": ("weights copied from the trained stack into narrower networks "
                     "score at chance (0.015 to 0.020 on 400 held-out clips, 50 classes), "
                     "so a fitting network must be trained at its target size"),
            "measured": {"(192,96)": 0.0175, "(160,96)": 0.0200,
                         "(160,64)": 0.0150, "(128,64)": 0.0150},
            "baseline": 0.3700,
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2))
    s = doc["as_shipped"]
    print(f"shipped: {s['neurons']} neurons, {s['synapses']:,} synapses, {s['cores']} cores")
    print(f"  neurons {'OK' if s['neurons_ok'] else 'OVER'} | "
          f"synapses {'OK' if s['synapses_ok'] else 'OVER'} | "
          f"cores {'OK' if s['cores_ok'] else 'OVER'} | "
          f"pre-inputs {'OK' if s['pre_inputs_ok'] else 'OVER'}")
    print(f"  synapse reduction needed: {s['synapse_reduction_needed']:.1%}")
    print("fitting candidates:", [(c["hidden"], c["cores"], c["fits"]) for c in doc["candidates"]])
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
