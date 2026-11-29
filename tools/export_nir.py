"""Export the trained network to NIR, the neuromorphic interchange format.

Why this exists
---------------
Every vendor toolchain (Innatera's Talamo included) takes a model in some neutral
exchange format and compiles it for a specific chip. NIR is the format the
neuromorphic community standardised on, and Innatera is one of the parties behind
it. Emitting NIR is the concrete, checkable first step of a port. It is not a
claim that the model runs on any device: a compiler for the target part has to
accept it, and that has not been attempted here.

What is emitted
---------------
A ``NIRGraph`` with the same topology as the shipped model:

    Input -> [Linear -> LIF] x2 -> Linear -> LIF (readout) -> Output

Weights and biases come from the checkpoint. Neuron state decay comes from the
trained per-layer ``beta`` (the model learns it, so these are not defaults). The
membrane threshold is 1.0 and the reset is subtraction, which both formats share.

Usage
-----
    python tools/export_nir.py --checkpoint runs/folds_mc/snn_fold5 --out deploy/nir

Writes ``model.nir`` (the graph) plus ``nir_report.json``: topology, parameter
counts, beta values, and an explicit device-fit estimate against the published
SNP T1 class budget (~500 neurons, ~60k synapses). The fit check exists because a
model that does not fit is a build error you want to see at export time rather
than in a vendor compiler.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Published SNP T1 class budget, from Innatera's public material. Used only for
# the fit estimate below; it is not a compiler constraint we can verify locally.
SNP_T1_NEURONS = 500
SNP_T1_SYNAPSES = 60_000


def _beta(layer) -> float:
    return float(layer.state_dict()["_impl.beta"].reshape(-1)[0])


def build_nir(model) -> "nir.NIRGraph":
    """Map the shipped SNN onto a NIR graph, layer for layer."""
    import nir

    nodes: dict[str, object] = {}
    edges: list[tuple[str, str]] = []

    fcs = list(model.fc)
    lifs = list(model.lif) + [model.out_lif]

    prev = "input"
    nodes["input"] = nir.Input(input_type={"input": np.array([fcs[0].in_features])})
    for i, (fc, lif) in enumerate(zip(fcs, lifs)):
        lin = f"linear{i}"
        neu = f"lif{i}"
        # NIR's Linear has no bias term; Affine is the biased equivalent. The
        # bias must stay a bias (a constant input current), not the leak
        # potential, which multiplies v in the neuron dynamics.
        nodes[lin] = nir.Affine(
            weight=fc.weight.detach().cpu().numpy().astype(np.float32),
            bias=(fc.bias.detach().cpu().numpy().astype(np.float32)
                  if fc.bias is not None else np.zeros(fc.out_features, dtype=np.float32)),
        )
        leak = np.zeros(fc.out_features, dtype=np.float32)
        # one digital LIF neuron per output of the linear layer
        nodes[neu] = nir.LIF(
            tau=np.full(fc.out_features, _tau_from_beta(_beta(lif)), dtype=np.float32),
            r=np.full(fc.out_features, 1.0, dtype=np.float32),
            v_leak=leak,
            v_threshold=np.full(fc.out_features, _threshold(lif), dtype=np.float32),
            v_reset=np.zeros(fc.out_features, dtype=np.float32),
        )
        edges += [(prev, lin), (lin, neu)]
        prev = neu

    nodes["output"] = nir.Output(output_type={"output": np.array([fcs[-1].out_features])})
    edges.append((prev, "output"))
    return nir.NIRGraph(nodes=nodes, edges=edges)


def _threshold(layer) -> float:
    try:
        return float(layer.state_dict()["_impl.threshold"].reshape(-1)[0])
    except Exception:  # noqa: BLE001 - threshold is 1.0 by construction
        return 1.0


def _tau_from_beta(beta: float, dt: float = 1.0) -> float:
    """Invert ``beta = exp(-dt / tau)``.

    The trained network learned ``beta > 1`` for both hidden layers, i.e. an
    *anti-leaky* integrator: the membrane retains all of its charge and gains a
    little each step. That is legal snnTorch but it is not what any leaky
    neuron defines, so it is reported rather than silently clamped. The NIR
    graph gets the closest leaky value (a very long time constant) and the
    report carries ``integrator_layers`` so the gap is visible.
    """
    if beta >= 1.0:
        return 1e7
    beta = max(beta, 1e-3)
    return float(-dt / np.log(beta))


def fit_estimate(plan: dict) -> dict:
    neurons = sum(plan["neurons"].values())
    synapses = sum(plan["synapses"].values())
    return {
        "neurons": neurons,
        "synapses": synapses,
        "snap_t1_budget": {"neurons": SNP_T1_NEURONS, "synapses": SNP_T1_SYNAPSES},
        "fits_published_budget": bool(neurons <= SNP_T1_NEURONS and synapses <= SNP_T1_SYNAPSES),
        "neuron_overhead": round(neurons / SNP_T1_NEURONS, 3),
        "synapse_overhead": round(synapses / SNP_T1_SYNAPSES, 3),
        "note": ("The published SNP T1 class budget is an order-of-magnitude figure. "
                 "A real check is the vendor compiler's, not this one."),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="deploy/nir")
    args = ap.parse_args(argv)

    import nir

    from neuroaudio.api import AudioClassifier

    clf = AudioClassifier.load(args.checkpoint)
    model = clf.model
    graph = build_nir(model)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    nir_path = out / "model.nir"
    nir.write(str(nir_path), graph)

    plan = {"neurons": {}, "synapses": {}, "beta": {}, "tau": {}}
    lifs = list(model.lif) + [model.out_lif]
    for i, (fc, lif) in enumerate(zip(model.fc, lifs)):
        b = _beta(lif)
        plan["neurons"][f"lif{i}"] = int(fc.out_features)
        plan["synapses"][f"linear{i}"] = int(fc.in_features) * int(fc.out_features)
        plan["beta"][f"lif{i}"] = round(b, 4)
        plan["tau"][f"lif{i}"] = round(_tau_from_beta(b), 3)

    integrators = [k for k, v in plan["beta"].items() if v >= 1.0]
    report = {
        "checkpoint": str(args.checkpoint),
        "integrator_layers": integrators,
        "integrator_note": ("beta >= 1 in the trained checkpoint: these layers keep their "
                            "charge instead of leaking. Exported as a very long tau, which "
                            "is the closest leaky equivalent, not an exact match."),
        "format": "NIR",
        "nir_version": getattr(nir, "__version__", None),
        "topology": [n for n, _ in graph.edges],
        "parameters": int(sum(p.numel() for p in model.parameters())),
        **plan,
        "device_fit": fit_estimate(plan),
        "scope": ("Exported for interchange only. No vendor compiler has been run and "
                  "no hardware has been touched."),
    }
    (out / "nir_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("format", "nir_version", "device_fit")}, indent=2))
    print(f"wrote {nir_path} and {out / 'nir_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
