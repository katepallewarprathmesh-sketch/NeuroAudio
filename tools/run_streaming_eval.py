"""Streaming benchmark for a trained checkpoint.

Reports clip-level accuracy three ways so the numbers stay comparable:

* ``whole_clip``  , the standard non-streaming decision (reference point);
* ``window``      , every window classified on its own, then a majority vote;
* ``posterior``   , clip decision by averaging window posteriors.

Windows shorter than the trained input duration run in adapted (demo) mode and
are labelled as such in the output; ``mean_fidelity`` says how much of each
decision is backed by real audio rather than context padding.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from neuroaudio._core.audio.preprocessing import load_audio
from neuroaudio.api import AudioClassifier


def _rows(data_root: Path, fold: str, limit: int) -> list[dict]:
    meta = data_root / "meta" / "esc50.csv"
    with meta.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["fold"] == fold]
    return rows[:limit] if limit else rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--fold", default="5")
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--window", type=float, nargs="+", default=[5.0, 2.0])
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--out", default="runs/streaming.json")
    args = ap.parse_args()

    data_root = Path(args.data)
    clf = AudioClassifier.load(args.checkpoint)
    pipe = clf._require_trained()
    classes = clf.classes
    sr = pipe.preprocess_config.sample_rate
    rows = _rows(data_root, args.fold, args.limit)

    whole = 0
    for row in rows:
        whole += clf.predict(data_root / "audio" / row["filename"]).label == row["category"]

    report: dict[str, object] = {
        "checkpoint": str(args.checkpoint),
        "fold": args.fold,
        "clips": len(rows),
        "whole_clip_accuracy": round(whole / max(len(rows), 1), 4),
        "windows": {},
    }

    for window_s in args.window:
        view = pipe.with_window(window_s, args.overlap)
        size = int(round(window_s * sr))
        hop = max(1, int(round(size * (1.0 - args.overlap))))
        vote = posterior = 0
        fidelities, stability, latencies, windows_per_clip = [], [], [], []
        for row in rows:
            path = data_root / "audio" / row["filename"]
            y = load_audio(path, pipe.preprocess_config)
            if y.shape[0] <= size:
                starts = [0]
            else:
                starts = list(range(0, y.shape[0] - size + 1, hop))
                if starts[-1] + size < y.shape[0]:
                    starts.append(y.shape[0] - size)  # end-aligned tail window
            labels, probs = [], []
            windows_per_clip.append(len(starts))
            for start in starts:
                chunk = y[start : start + size]
                coverage = min(1.0, chunk.shape[0] / size)
                pred = view.predict_signal(chunk, sr)
                labels.append(pred.label)
                probs.append(pred.probabilities)
                latencies.append(pred.latency_ms)
                fidelities.append(coverage)
            vote += max(set(labels), key=labels.count) == row["category"]
            post = classes[int(np.argmax(np.mean(np.stack(probs), axis=0)))]
            posterior += post == row["category"]
            stability.append(
                1.0 - sum(a != b for a, b in zip(labels, labels[1:])) / max(len(labels) - 1, 1)
            )

        lat = np.asarray(latencies)
        key = f"{window_s:g}s"
        report["windows"][key] = {
            "window_s": window_s,
            "overlap": args.overlap,
            "demo_mode": view.demo_mode,
            "vote_accuracy": round(vote / max(len(rows), 1), 4),
            "posterior_accuracy": round(posterior / max(len(rows), 1), 4),
            "mean_fidelity": round(float(np.mean(fidelities)), 4),
            "mean_stability": round(float(np.mean(stability)), 4),
            "windows_per_clip": round(float(np.mean(windows_per_clip)), 2),
            "latency_ms": {
                "mean": round(float(lat.mean()), 3),
                "p50": round(float(np.percentile(lat, 50)), 3),
                "p95": round(float(np.percentile(lat, 95)), 3),
                "max": round(float(lat.max()), 3),
            },
        }
        print(
            f"window {window_s:g}s demo={view.demo_mode} "
            f"vote={report['windows'][key]['vote_accuracy']} "
            f"posterior={report['windows'][key]['posterior_accuracy']} "
            f"fidelity={report['windows'][key]['mean_fidelity']} "
            f"p50={report['windows'][key]['latency_ms']['p50']} ms"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, separators=(",", ":"), default=float))
    print(f"wrote {out}")
    print(f"whole-clip reference accuracy: {report['whole_clip_accuracy']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
