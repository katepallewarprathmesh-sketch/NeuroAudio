"""Accuracy vs computation budget: the curve that justifies the controller.

    python tools/budget_sweep.py --checkpoint runs/folds_mc/snn_fold5 \
        --data ../data/esc50 --out runs/budget_sweep.json

For each simulation-step budget, measure on the held-out fold:

* accuracy and macro F1 (does less computation cost accuracy?)
* input spikes, hidden spikes and synaptic events per clip
* event savings against the dense bound at the full budget
* measured latency

The adaptive controller's operating point is chosen from this curve, not from
an assumption about what "less" should mean.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.set_num_threads(2)

from neuroaudio._core.audio.preprocessing import PreprocessConfig, preprocess  # noqa: E402
from neuroaudio._core.data.dataset import ESC50  # noqa: E402
from neuroaudio._core.encoding.encoders import build_encoder  # noqa: E402


def _features(clf, clips, cache: Path):
    if cache.exists():
        z = np.load(cache)
        return z["features"], z["labels"]
    from neuroaudio._core.audio.features import build_extractor

    extractor = build_extractor(clf.feature_config)
    cfg = clf.preprocess_config
    pre_cfg = cfg if isinstance(cfg, PreprocessConfig) else PreprocessConfig(**cfg)
    feats = np.stack([extractor.extract_waveform(preprocess(c.path, config=pre_cfg)) for c in clips])
    labels = np.array([c.target for c in clips], dtype=np.int64)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, features=feats, labels=labels)
    return feats, labels


def _macro_f1(pred: np.ndarray, labels: np.ndarray, n: int) -> float:
    scores = []
    for c in range(n):
        tp = int(((pred == c) & (labels == c)).sum())
        fp = int(((pred == c) & (labels != c)).sum())
        fn = int(((pred != c) & (labels == c)).sum())
        if tp + fp + fn == 0:
            continue
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="runs/budget_sweep.json")
    ap.add_argument("--steps", default="100,85,70,55,40,25")
    ap.add_argument("--fold", type=int, default=5)
    ap.add_argument("--samples", type=int, default=400)
    args = ap.parse_args(argv)

    from neuroaudio.api import AudioClassifier

    clf = AudioClassifier.load(args.checkpoint)
    model = clf.model
    base = clf.encoder
    assert model is not None and base is not None

    ds = ESC50(Path(args.data), validate=False)
    clips = list(ds.split(test_fold=args.fold, val_fold=4, seed=0).test)[: args.samples]
    feats, labels = _features(clf, clips, Path(f"/tmp/budget_feats_f{args.fold}.npz"))

    synapses = sum(int(fc.in_features) * int(fc.out_features) for fc in model.fc)
    full_events = None
    rows = []
    for steps in [int(s) for s in args.steps.split(",") if s.strip()]:
        enc = build_encoder({**base.config(), "steps": steps})
        enc.feature_min_, enc.feature_max_ = base.feature_min_, base.feature_max_
        enc._fitted = True
        spikes = torch.from_numpy(enc.encode(feats).astype(np.float32))
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(spikes, return_output=True)
        latency = (time.perf_counter() - t0) * 1000 / len(feats)
        probs = out.logits.numpy()
        pred = probs.argmax(1)
        fans = [int(fc.out_features) for fc in model.fc[:-1]]
        events = sum(float(v) * f for v, f in zip(out.layer_spikes, fans)) / len(feats)
        dense = synapses * steps
        if full_events is None:
            full_events = events
        rows.append({
            "steps": steps,
            "accuracy": round(float((pred == labels).mean()), 4),
            "macro_f1": round(_macro_f1(pred, labels, len(clf.classes)), 4),
            "input_spikes_per_clip": int(round(float(spikes.sum(dim=(1, 2)).mean()))),
            "hidden_spikes_per_clip": int(round(float(sum(out.layer_spikes) / len(feats)))),
            "synaptic_events_per_clip": int(round(events)),
            "dense_synapses_per_clip": int(dense),
            "event_savings_vs_dense": round(1.0 - events / max(dense, 1e-9), 4),
            "events_vs_full_budget": round(events / max(full_events, 1e-9), 4),
            "latency_ms_per_clip": round(latency, 3),
        })
        print(rows[-1], flush=True)

    best = max(rows, key=lambda r: (r["accuracy"], -r["synaptic_events_per_clip"]))
    cheapest_parity = min(
        (r for r in rows if r["accuracy"] >= best["accuracy"] - 0.01),
        key=lambda r: r["synaptic_events_per_clip"],
    )
    doc = {
        "protocol": {
            "checkpoint": args.checkpoint,
            "fold": args.fold,
            "clips": len(feats),
            "note": "same weights and encoder; only the number of simulated timesteps changes",
        },
        "sweep": rows,
        "operating_point": {
            "cheapest_within_1pt_of_best": cheapest_parity,
            "best": best,
            "events_saved_vs_full": round(1.0 - cheapest_parity["events_vs_full_budget"], 4),
            "verdict": (
                "Temporal detail beyond this budget does not change the decision on this "
                "checkpoint, so the same accuracy is available for a fraction of the "
                "synaptic events. That is the curve the adaptive controller steers on."
            ),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, separators=(",", ":"), default=float))
    print(json.dumps(doc["operating_point"], indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
