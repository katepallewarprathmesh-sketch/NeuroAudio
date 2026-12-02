#!/usr/bin/env python3
"""Check the chain the way the SDK checks it: chunk by chunk, streamed.

    python tools/stream_parity.py --checkpoint runs/folds_mc/snn_fold5 --samples 60

Why this tool exists
--------------------
The Innatera flow ends with step 4: run the application on the chip, send it data
from the host, compare the results with Python. That comparison is only meaningful
if the Python side can produce the same answer from audio that arrives in small
pieces instead of one 5 second file, because on the part the sensor hands the
application windows as they come.

So this measures three numbers on the same held out fold:

  1. file accuracy, the number every other table here quotes
  2. streamed accuracy, the same clips fed through the streaming path in 1 s
     windows at 50 percent overlap, majority vote, which is what an application
     with a live sensor would do
  3. the mean confidence of the window that decided each clip

If (2) collapses against (1), the model is leaning on a 5 second context it will
never have on a board, and that is a porting problem worth knowing before a
compiler is involved. If the two agree, the pipeline is position independent and
the host side of the SDK's step 4 is already in place.

The streaming path is the one the demo dashboard uses (`Pipeline.with_window`),
not a new one written for this measurement.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="runs/folds_mc/snn_fold5")
    ap.add_argument("--data", default="/var/tmp/esc50")
    ap.add_argument("--out", default="runs/stream_parity.json")
    ap.add_argument("--samples", type=int, default=60,
                    help="clips per class is 8 in ESC-50 folds; this caps the total")
    ap.add_argument("--window", type=float, default=1.0)
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--fold", type=int, default=5)
    args = ap.parse_args(argv)

    import librosa
    import torch

    torch.set_num_threads(1)
    from neuroaudio.api import AudioClassifier
    from neuroaudio._core.data.dataset import ESC50

    clf = AudioClassifier.load(args.checkpoint)
    ds = ESC50(args.data)
    split = ds.split(test_fold=args.fold, val_fold=4)
    # stratified cap: every class keeps at least one clip so the accuracy means
    # something, and the same clips are used for the file and the streamed pass
    test = list(split.test)
    by_class: dict[int, list] = {}
    for sample in test:
        by_class.setdefault(int(sample.target), []).append(sample)
    chosen = []
    per_class = max(1, args.samples // max(1, len(by_class)))
    for target in sorted(by_class):
        chosen.extend(by_class[target][:per_class])
    files = [s.path for s in chosen]
    labels = [int(s.target) for s in chosen]

    pipe = clf._require_trained()
    stream = pipe.with_window(args.window, args.overlap)
    sr = int(pipe.preprocess_config.sample_rate)

    file_ok = stream_ok = 0
    conf_sum = 0.0
    per_clip = []
    for path, target in zip(files, labels):
        y, _ = librosa.load(str(path), sr=sr, mono=True)
        whole = pipe.predict_array(pipe.extractor.extract_waveform(
            y[: int(round(sr * pipe.preprocess_config.duration))]))
        win = max(1, int(round(args.window * sr)))
        hop = max(1, int(round(win * (1.0 - args.overlap))))
        votes: dict[str, float] = {}
        best_conf = 0.0
        for start in range(0, max(1, y.size - win + 1), hop):
            piece = y[start: start + win]
            if piece.size < win // 2:
                break
            p = stream.predict_signal(piece, sr)
            votes[p.label] = votes.get(p.label, 0.0) + p.confidence
            best_conf = max(best_conf, p.confidence)
        streamed = max(votes, key=votes.get) if votes else whole.label
        name = ds.classes[int(target)]
        file_ok += whole.label == name
        stream_ok += streamed == name
        conf_sum += best_conf
        per_clip.append({"clip": Path(path).name, "file": whole.label,
                         "streamed": streamed, "truth": name,
                         "windows": len(votes)})

    n = len(per_clip)
    out = {
        "checkpoint": args.checkpoint,
        "fold": args.fold,
        "clips": n,
        "file_accuracy": round(file_ok / n, 4),
        "stream_accuracy": round(stream_ok / n, 4),
        "window_s": args.window,
        "overlap": args.overlap,
        "mean_winning_window_confidence": round(conf_sum / n, 4),
        "per_clip": per_clip,
        "protocol": ("held out fold, same clips as every other table; streaming is "
                     "1 s windows at 50 percent overlap with a confidence weighted "
                     "majority vote, using Pipeline.with_window"),
    }
    dest = ROOT / args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print(f"[stream] file {out['file_accuracy']}  streamed {out['stream_accuracy']}  "
          f"({n} clips, {args.window} s windows at {int(args.overlap * 100)} percent)",
          flush=True)
    print(f"[stream] wrote {dest}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
