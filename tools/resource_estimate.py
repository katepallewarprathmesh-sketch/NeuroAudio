"""Hardware-aware resource estimate for a spiking checkpoint.

Answers the question a device team asks before porting anything: *how much of
the chip does this model actually use?* Every figure is derived from the network
geometry recorded in ``manifest.json`` and from measured spike activity, never
from datasheet numbers, so the estimate is reproducible on any machine and needs
no weights::

    python tools/resource_estimate.py --run runs/folds/snn_fold5 \
        --neurons-per-sample 3389 --out runs/resources.json

Reported quantities
-------------------
weights     parameters, per-layer shapes, integer vs fp32 storage
memory      weight bytes plus the activation buffer of one inference step
synops      synaptic operations per inference, dense worst case and event-driven
updates     neuron (membrane) updates per inference
breakdown   input / hidden / readout, so the dense readout cost stays visible
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

__all__ = ["estimate_from_manifest", "main"]


def _geometry(model_config: dict) -> tuple[list[int], int]:
    widths = [int(model_config["input_dim"])] + [int(w) for w in model_config["hidden"]]
    widths.append(int(model_config["num_classes"]))
    return widths, int(model_config["num_classes"])


def estimate_from_manifest(manifest: dict, *, steps: int | None = None,
                           weight_bits: int = 8,
                           neurons_per_sample: int | None = None) -> dict:
    """Turn a checkpoint manifest into a resource budget."""
    model_config = manifest["model_config"]
    widths, num_classes = _geometry(model_config)
    steps = int(steps or (manifest.get("encoder_config") or {}).get("steps", 100))

    layers = []
    params = 0
    synops_per_step = 0
    for i in range(len(widths) - 1):
        fan_in, fan_out = widths[i], widths[i + 1]
        is_readout = i == len(widths) - 2
        layer_params = fan_in * fan_out + fan_out
        params += layer_params
        synops_per_step += fan_in * fan_out
        layers.append({
            "name": "readout" if is_readout else f"hidden{i + 1}",
            "fan_in": fan_in,
            "fan_out": fan_out,
            "weights": layer_params,
            "dense_operations": fan_in * fan_out * steps,
        })

    weight_bytes = params * weight_bits / 8
    # membrane updates happen in the hidden LIF layers (the readout is a spike
    # counter), which is exactly how the model's own counters account for them
    updates_per_step = sum(widths[1:-1]) or sum(widths[1:])
    doc = {
        "architecture": manifest.get("architecture", "snn"),
        "encoder": (manifest.get("encoder_config") or {}).get("encoder"),
        "timesteps": steps,
        "widths": widths,
        "parameter_count": int(params),
        "layers": layers,
        "storage": {
            "weight_bits": weight_bits,
            "weight_kb_int": round(weight_bytes / 1024, 2),
            "weight_kb_fp32": round(params * 4 / 1024, 2),
            "compression_vs_fp32": round((params * 4) / weight_bytes, 2),
            "activation_bytes_per_step": int(sum(widths)),
        },
        "per_inference": {
            "neuron_updates": int(updates_per_step * steps),
            "dense_synaptic_operations": int(synops_per_step * steps),
            "dense_macs_equivalent": int(2 * synops_per_step * steps),
            "event_driven_synaptic_operations": None,
        },
        "notes": [
            "dense_synaptic_operations is the worst case: every synapse of every step.",
            "event_driven_synaptic_operations counts only synapses whose presynaptic "
            "neuron fired; supply measured activity to derive it.",
            "storage assumes uniform per-layer integer scaling (one scale per layer).",
            "neuron_updates counts hidden-layer membrane updates only.",
        ],
    }

    if neurons_per_sample:
        updates = max(updates_per_step * steps, 1)
        rate = min(max(float(neurons_per_sample) / updates, 0.0), 1.0)
        doc["per_inference"]["measured_hidden_spikes"] = int(neurons_per_sample)
        doc["per_inference"]["measured_spike_rate"] = round(rate, 4)
        doc["per_inference"]["event_driven_synaptic_operations"] = int(
            round(synops_per_step * steps * rate)
        )
        doc["per_inference"]["activity_savings_vs_dense"] = round(1.0 - rate, 3)
        doc["per_inference"]["effective_macs_equivalent"] = int(
            round(2 * synops_per_step * steps * rate)
        )
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="checkpoint directory with manifest.json")
    ap.add_argument("--out", default="runs/resources.json")
    ap.add_argument("--steps", type=int, default=None, help="override the encoder step count")
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--neurons-per-sample", type=int, default=None,
                    help="measured hidden spikes for one sample (enables the event budget)")
    args = ap.parse_args(argv)

    manifest = json.loads((Path(args.run) / "manifest.json").read_text())
    doc = estimate_from_manifest(manifest, steps=args.steps, weight_bits=args.bits,
                                 neurons_per_sample=args.neurons_per_sample)
    doc["run_dir"] = str(args.run)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, separators=(",", ":"), default=float))
    print(json.dumps(doc["per_inference"], indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
