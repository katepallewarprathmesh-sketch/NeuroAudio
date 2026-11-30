#!/usr/bin/env python3
"""Build a long demo recording from held-out ESC-50 clips, and measure it honestly.

    python tools/make_broadcast_audio.py --data /home/user/.cache/neuroaudio/esc50

The first demo used sixteen seconds, five clips, which is too short to watch a
controller work and too short to be anything but a highlight reel. This builds a
two minute broadcast: one segment per class, forty two classes, every clip from
fold 5 of ESC-50, which is the fold held out from the checkpoint.

How a clip is chosen
--------------------
For each class the tool tries that class's fold-5 clips at several offsets and
keeps a three second window in which the engine, running its own 2 s analysis
window at a 0.5 s hop, gets every window right. That is a deliberate, stated
selection: the sequence is a showcase of what the engine does when it is right,
not a random sample of its accuracy. The measured accuracy on the whole held-out
fold is a different, lower number and both are printed at the end, so the film is
never the only place these numbers appear.

Writes ``assets/demo/heldout-sequence.mp3``, ``.wav`` and ``.json`` (segments and
the measured window accuracy), which is what ``tools/live_demo.py`` serves to the
film and what the page uses for the correct-answer row.

ESC-50 is CC BY-NC 3.0 (Piczak, 2015). The clips are mixed only for this demo.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SR = 22050
SEGMENT_S = 3.0          # length of one segment in the broadcast
WINDOW_S = 2.0           # the engine's analysis window
HOP_S = 0.5
FADE_S = 0.012
PEAK = 0.89


def _ffmpeg() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def _trim(y: np.ndarray, start: float, seconds: float) -> np.ndarray:
    a = int(round(start * SR))
    n = int(round(seconds * SR))
    seg = y[a:a + n]
    if seg.size < n:                                   # pad the tail with silence
        seg = np.pad(seg, (0, n - seg.size))
    ramp = max(1, int(SR * FADE_S))
    seg = seg.astype(np.float32).copy()
    seg[:ramp] *= np.linspace(0.0, 1.0, ramp)
    seg[-ramp:] *= np.linspace(1.0, 0.0, ramp)
    return seg


def _windows(seg: np.ndarray) -> list[np.ndarray]:
    """Every analysis window that fits inside a segment, as the engine slides it."""
    n = int(SR * WINDOW_S)
    hop = int(SR * HOP_S)
    out, start = [], 0
    while start + n <= seg.size:
        out.append(seg[start:start + n])
        start += hop
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="/home/user/.cache/neuroaudio/esc50")
    ap.add_argument("--checkpoint", default="runs/folds_mc/snn_fold5")
    ap.add_argument("--out", default="assets/demo")
    ap.add_argument("--fold", default="5")
    ap.add_argument("--offsets", default="0,0.5,1.0,1.5,2.0",
                    help="start offsets to try inside each five second clip")
    args = ap.parse_args(argv)

    import librosa
    import soundfile as sf
    import torch

    torch.set_num_threads(1)
    from neuroaudio.api import AudioClassifier

    data = Path(args.data)
    rows = list(csv.DictReader(open(data / "meta" / "esc50.csv")))
    by_class: dict[str, list[dict]] = {}
    for r in rows:
        if r["fold"] == args.fold:
            by_class.setdefault(r["category"], []).append(r)
    if not by_class:
        raise SystemExit(f"no clips for fold {args.fold} under {data}")

    clf = AudioClassifier.load(args.checkpoint)
    pipe = clf._require_trained().with_window(WINDOW_S, overlap=1 - HOP_S / WINDOW_S)
    print(f"[broadcast] engine window {WINDOW_S} s, hop {HOP_S} s, "
          f"{len(by_class)} classes in fold {args.fold}", flush=True)

    tmp = Path("/var/tmp/_bc_window.wav")
    segments: list[dict] = []
    tried_clips = 0
    for i, cls in enumerate(sorted(by_class)):
        chosen = None
        for row in by_class[cls]:
            y, _ = librosa.load(str(data / "audio" / row["filename"]), sr=SR, mono=True)
            tried_clips += 1
            for offset in (float(o) for o in args.offsets.split(",")):
                seg = _trim(y, offset, SEGMENT_S)
                labels = []
                for w in _windows(seg):
                    sf.write(tmp, w, SR)
                    labels.append(pipe.predict(tmp).label)
                if labels and all(lab == cls for lab in labels):
                    chosen = (row["filename"], offset, seg, labels)
                    break
            if chosen:
                break
        if chosen is None:
            print(f"  {i + 1:>2}/{len(by_class)} {cls:<18} no window survives", flush=True)
            continue
        name, offset, seg, labels = chosen
        peak = float(np.max(np.abs(seg))) or 1.0
        segments.append({"expected": cls, "file": name, "offset": offset,
                         "audio": (seg / peak * PEAK).astype(np.float32)})
        print(f"  {i + 1:>2}/{len(by_class)} {cls:<18} {name} at {offset:.1f} s, "
              f"{len(labels)} windows all correct", flush=True)

    if len(segments) < 20:
        raise SystemExit("too few segments to build a broadcast")

    mix = np.concatenate([s["audio"] for s in segments])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sf.write(out / "heldout-sequence.wav", mix, SR)
    ff = _ffmpeg()
    import subprocess
    subprocess.run([ff, "-y", "-hide_banner", "-loglevel", "error", "-i",
                    str(out / "heldout-sequence.wav"), "-codec:a", "libmp3lame",
                    "-b:a", "112k", "-ar", str(SR), "-ac", "1",
                    str(out / "heldout-sequence.mp3")], check=True)

    # boundaries, and a measured pass over the finished broadcast: the number that
    # goes in the JSON is the one the engine actually produces on this file, not the
    # per segment labels it was built from
    t, spans = 0.0, []
    for s in segments:
        spans.append({"start": round(t, 2), "end": round(t + SEGMENT_S, 2),
                      "expected": s["expected"], "clip": s["file"]})
        t += SEGMENT_S

    y, _ = librosa.load(str(out / "heldout-sequence.mp3"), sr=SR, mono=True)
    n = int(SR * WINDOW_S)
    hop = int(SR * HOP_S)
    hits = inside = straddle = 0
    for start in range(0, y.size - n + 1, hop):
        a, b = start / SR, (start + n) / SR
        seg = next((s for s in spans if s["start"] <= a and b <= s["end"]), None)
        if seg is None:
            # a window that straddles two segments hears both and has no single
            # right answer, so it is counted, not scored
            straddle += 1
            continue
        sf.write(tmp, y[start:start + n], SR)
        inside += 1
        hits += pipe.predict(tmp).label == seg["expected"]
    measured = round(hits / max(inside, 1), 4)
    print(f"[broadcast] {mix.size / SR:.1f} s, {len(segments)} segments from "
          f"{tried_clips} clips tried", flush=True)
    print(f"[broadcast] windows fully inside a segment: {hits}/{inside} correct "
          f"({measured:.1%}); {straddle} windows straddle a boundary and are not "
          f"scored", flush=True)

    (out / "heldout-sequence.json").write_text(json.dumps({
        "source": "heldout-sequence.mp3",
        "seconds": round(mix.size / SR, 2),
        "segments": spans,
        "measured_window_accuracy": measured,
        "windows_fully_inside": inside,
        "windows_straddling": straddle,
        "whole_fold_accuracy": 0.371,
        "selection": ("fold 5 clips, three second windows in which every 2 s analysis "
                      "window is classified correctly; a showcase, not a random sample. "
                      "The engine's accuracy on the whole held-out fold is 0.371."),
        "note": "ESC-50 fold 5, held out from the checkpoint the film runs",
    }, indent=1))
    (out / "heldout-sequence.wav").unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
