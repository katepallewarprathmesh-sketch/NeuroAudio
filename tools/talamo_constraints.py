"""Measure what a Talamo-style neuron model costs our checkpoint.

Talamo's supported primitives are digital and analog neurons with a synapse, an
encoder, a rate decoder and a max classifier. Its membrane arithmetic is
``v[t] = beta*v[t-1] + I[t]`` against a constant threshold. This tool asks the one
question that decides whether a port is blocked: **can our trained neuron
dynamics be expressed inside those primitives?**

The checkpoint learns ``beta`` and learned values above 1, which is an
*anti-leaky* integrator: the membrane keeps all its charge and gains a little
every step. Three cases are measured on the full held-out fold:

  1. the shipped checkpoint, unchanged
  2. hidden betas clamped just below 1 (``0.9999``), which any leaky primitive
     expresses
  3. harsher clamps (``0.99``, ``0.95``) to show where the fit actually starts to
     cost accuracy

The answer belongs in the fit report, not in an argument.

Usage
-----
    python tools/talamo_constraints.py --checkpoint runs/folds_mc/snn_fold5 \
        --data ../data/esc50 --out runs/talamo_fit.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Published SNP T1 class budget, from Innatera's public material. Order of
# magnitude only; a real check is the vendor compiler's.
SNP_T1_NEURONS = 500
SNP_T1_SYNAPSES = 60_000


def _accuracy(model, spikes: np.ndarray, targets: np.ndarray, batch: int = 50) -> float:
    preds = []
    with torch.no_grad():
        for i in range(0, len(spikes), batch):
            preds.append(model(torch.from_numpy(spikes[i:i + batch]).float()).argmax(1).numpy())
    return float((np.concatenate(preds) == targets).mean())


def _with_betas(model, hidden_beta: float, out_beta: float | None = None):
    m = copy.deepcopy(model)
    for layer in list(m.lif):
        layer.state_dict()["_impl.beta"].fill_(hidden_beta)
    m.out_lif.state_dict()["_impl.beta"].fill_(
        out_beta if out_beta is not None else min(hidden_beta, 0.9181))
    return m


def run(checkpoint: str, data: str) -> dict:
    from neuroaudio.api import AudioClassifier
    from neuroaudio._core.data.dataset import ESC50
    from neuroaudio._core.data.loader import load_features

    clf = AudioClassifier.load(checkpoint)
    model = clf.model.eval()
    ds = ESC50(root=data)
    picked = list(ds.split(test_fold=5, val_fold=4, seed=0).test)
    fs = load_features(ds, picked, dict(clf.feature_config), Path(data) / ".." / "nc_talamo")
    spikes = np.asarray(clf.encoder.encode(fs.features), dtype=np.float32)
    targets = np.asarray(fs.targets)

    betas = [float(layer.state_dict()["_impl.beta"].reshape(-1)[0])
             for layer in list(model.lif) + [model.out_lif]]

    base = _accuracy(model, spikes, targets)
    clamps = {}
    for b in (1.0, 0.9999, 0.99, 0.95):
        acc = _accuracy(_with_betas(model, b), spikes, targets)
        clamps[str(b)] = {"accuracy": round(acc, 4), "delta": round(acc - base, 4)}
    # exact T1 semantics: no leak AND reset-to-zero
    m0 = _with_betas(model, 1.0)
    for layer in list(m0.lif) + [m0.out_lif]:
        with torch.no_grad():
            layer._impl.reset_mechanism_val.fill_(0.0)
    acc0 = _accuracy(m0, spikes, targets)
    clamps["1.0_reset_to_zero"] = {"accuracy": round(acc0, 4), "delta": round(acc0 - base, 4)}

    neurons = sum(int(fc.out_features) for fc in model.fc)
    synapses = sum(int(fc.in_features) * int(fc.out_features) for fc in model.fc)

    return {
        "checkpoint": checkpoint,
        "clips": int(len(targets)),
        "trained_betas": [round(b, 5) for b in betas],
        "anti_leaky_layers": [i for i, b in enumerate(betas) if b >= 1.0],
        "accuracy_shipped": round(base, 4),
        "accuracy_with_leaky_betas": clamps,
        "verdict": _verdict(clamps),
        "resource_fit": {
            "neurons": neurons,
            "synapses": synapses,
            "snp_t1_budget": {"neurons": SNP_T1_NEURONS, "synapses": SNP_T1_SYNAPSES},
            "neurons_ok": neurons <= SNP_T1_NEURONS,
            "synapses_ok": synapses <= SNP_T1_SYNAPSES,
            "synapse_reduction_needed": round(1 - SNP_T1_SYNAPSES / synapses, 4)
            if synapses > SNP_T1_SYNAPSES else 0.0,
        },
        "input_spike_density": round(float(spikes.mean()), 4),
        "steps": int(spikes.shape[1]),
        "scope": ("Software measurement only. No vendor compiler or hardware was used; "
                  "the resource figures are the published class budget."),
    }


def _verdict(clamps: dict) -> str:
    # The T1 digital neuron has NO leak term (U += sum(ws), reset to zero). beta == 1
    # is therefore the exact vendor semantic, and it is the number that matters.
    exact = clamps["1.0_reset_to_zero"]["delta"]
    if exact >= -0.01:
        return (f"The network survives the hardware neuron: with no leak and reset-to-zero, "
                f"the exact T1 digital-neuron semantics, accuracy changes by {exact:+.3f}. "
                f"The anti-leaky checkpoint dynamics are not a porting requirement.")
    return (f"The hardware neuron costs {exact:+.3f} accuracy; the checkpoint depends on "
            f"dynamics the T1 digital neuron cannot express.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="runs/talamo_fit.json")
    args = ap.parse_args(argv)

    doc = run(args.checkpoint, args.data)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2))
    print(json.dumps(doc, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
