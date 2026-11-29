"""Per-class error analysis for a trained checkpoint.

    python tools/class_analysis.py --checkpoint runs/folds_mc/snn_fold5 \
        --data ../data/esc50 --out runs/class_analysis.json

For each ESC-50 class on the held-out fold: precision, recall, F1, support, the
classes it is most often confused with, and the confidence of its errors. The
output also ranks the worst classes and the worst confusion pairs, which is what
tells you whether the remaining error is acoustic (genuinely similar sounds) or
structural (a class the encoding cannot represent).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.set_num_threads(2)

from neuroaudio.api import AudioClassifier  # noqa: E402
from neuroaudio._core.data.dataset import ESC50  # noqa: E402


def _features(clf, clips):
    from neuroaudio._core.audio.features import build_extractor
    from neuroaudio._core.audio.preprocessing import PreprocessConfig, preprocess

    extractor = build_extractor(clf.feature_config)
    cfg = clf.preprocess_config
    pre_cfg = cfg if isinstance(cfg, PreprocessConfig) else PreprocessConfig(**cfg)
    return np.stack([
        extractor.extract_waveform(preprocess(c.path, config=pre_cfg)) for c in clips
    ])


def analyse(probs: np.ndarray, labels: np.ndarray, classes: tuple[str, ...], fold: int) -> dict:
    pred = probs.argmax(1)
    n = len(labels)
    per_class = {}
    for idx, name in enumerate(classes):
        support = int((labels == idx).sum())
        predicted = int((pred == idx).sum())
        correct = int(((pred == idx) & (labels == idx)).sum())
        precision = correct / predicted if predicted else 0.0
        recall = correct / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        # what this class is mistaken for
        misses = pred[(labels == idx) & (pred != idx)]
        confusions = {classes[j]: int((misses == j).sum()) for j in np.unique(misses)}
        confused = sorted(confusions.items(), key=lambda kv: -kv[1])[:3]
        confidence_when_right = probs[(labels == idx) & (pred == idx)][:, idx]
        confidence_when_wrong = probs[(labels == idx) & (pred != idx)].max(1) if misses.size else np.array([])
        per_class[name] = {
            "support": support,
            "predicted": predicted,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "top_confusions": dict(confused),
            "mean_confidence_correct": round(float(confidence_when_right.mean()), 4) if confidence_when_right.size else None,
            "mean_confidence_wrong": round(float(confidence_when_wrong.mean()), 4) if confidence_when_wrong.size else None,
        }

    # worst confusion pairs across the whole fold
    pairs = {}
    for true_idx, pred_idx in zip(labels, pred):
        if true_idx != pred_idx:
            key = (classes[true_idx], classes[pred_idx])
            pairs[key] = pairs.get(key, 0) + 1
    worst_pairs = [
        {"true": t, "predicted": p, "count": c}
        for (t, p), c in sorted(pairs.items(), key=lambda kv: -kv[1])[:12]
    ]
    ranked = sorted(per_class.items(), key=lambda kv: kv[1]["f1"])
    return {
        "fold": fold,
        "samples": n,
        "accuracy": round(float((pred == labels).mean()), 4),
        "macro_f1": round(float(np.mean([v["f1"] for v in per_class.values()])), 4),
        "per_class": per_class,
        "worst_f1": [{"class": k, **v} for k, v in ranked[:10]],
        "best_f1": [{"class": k, **v} for k, v in ranked[-5:]],
        "worst_confusion_pairs": worst_pairs,
        "reading": [
            "Low-F1 classes with high support are structural: the encoding or the network "
            "cannot separate them, and that is where an architecture change can help.",
            "Classes whose errors concentrate on one neighbour are acoustic confusions "
            "(rain/wind/crackling-fire style families); more temporal context is the lever, "
            "not more capacity.",
            "A high mean confidence on wrong predictions marks overconfident errors, which "
            "matters for a wake-up/decision layer that thresholds on confidence.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="runs/class_analysis.json")
    ap.add_argument("--fold", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N clips (0 = all)")
    args = ap.parse_args(argv)

    clf = AudioClassifier.load(args.checkpoint)
    ds = ESC50(Path(args.data), validate=False)
    split = ds.split(test_fold=args.fold, val_fold=None, val_fraction_within_train=0.15, seed=0)
    clips = list(split.test)
    if args.limit:
        clips = clips[: args.limit]
    feats = _features(clf, clips)
    labels = np.array([c.target for c in clips], dtype=np.int64)

    spikes = clf.encoder.encode(feats).astype(np.float32)
    probs = clf.predict_proba_spikes(torch.from_numpy(spikes)) if hasattr(clf, "predict_proba_spikes") else None
    if probs is None:
        clf.model.eval()
        with torch.no_grad():
            logits = clf.model(torch.from_numpy(spikes))
        z = logits - logits.max(dim=1, keepdim=True).values
        probs = torch.softmax(z, dim=1).numpy()

    doc = analyse(probs, labels, clf.classes, args.fold)
    doc["checkpoint"] = args.checkpoint
    doc["encoder"] = (clf.encoder_config or {}).get("encoder")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, separators=(",", ":"), default=float))
    print(f"accuracy {doc['accuracy']:.4f} | macro F1 {doc['macro_f1']:.4f}")
    for row in doc["worst_f1"][:8]:
        print(f"  {row['class']:<18} F1 {row['f1']:.3f}  support {row['support']:2d}  "
              f"confused with {list(row['top_confusions'])[:2]}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
