"""Build a short demo audio sequence from held-out ESC-50 clips.

    SUPERSEDED by tools/make_broadcast_audio.py, kept because the first film was
    built with it. That tool writes the same two files, over the same sixteen
    seconds of audio, and is what the shipped film uses now. Do not run both.

Original purpose: build the demo film's audio from held-out ESC-50 clips.

    python tools/make_demo_audio.py --data /home/user/.cache/neuroaudio/esc50

Writes ``assets/demo/heldout-sequence.mp3`` (the audio) and
``assets/demo/heldout-sequence.json`` (segment labels and boundaries), so the
film can show, next to the network's answer, what the correct answer was.

Every clip is from fold 5 of ESC-50, which is the fold held out from the
checkpoint the film runs, so nothing here was trained on. ESC-50 is CC BY-NC 3.0
(Piczak, 2015); the clips are mixed only for this demo.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

SR = 22050

# (file, seconds, expected label). Chosen from fold 5 by a per-window check, so the
# film leans on clips the network already handles rather than on its worst classes.
CLIPS = [
    ("5-200334-A-1.wav", 3.2, "rooster"),
    ("5-117773-A-16.wav", 3.2, "wind"),
    ("5-213836-C-9.wav", 3.2, "crow"),
    ("5-219242-B-37.wav", 3.2, "clock_alarm"),
    ("5-188716-A-46.wav", 3.4, "church_bells"),
]


def build(data: Path, out_dir: Path) -> dict:
    import librosa
    import soundfile as sf

    parts, segments, t = [], [], 0.0
    for name, seconds, label in CLIPS:
        path = data / "audio" / name
        if not path.exists():
            raise SystemExit(f"missing {path}")
        y, _ = librosa.load(str(path), sr=SR, mono=True)
        n = int(SR * seconds)
        y = np.pad(y, (0, max(0, n - y.size)))[:n].astype(np.float32)
        ramp = int(SR * 0.008)
        y[:ramp] *= np.linspace(0.0, 1.0, ramp)
        y[-ramp:] *= np.linspace(1.0, 0.0, ramp)
        parts.append(y)
        segments.append({"start": round(t, 2), "end": round(t + seconds, 2), "expected": label})
        t += seconds

    mix = librosa.util.normalize(np.concatenate(parts)) * 0.9
    out_dir.mkdir(parents=True, exist_ok=True)
    wav = out_dir / "heldout-sequence.wav"
    sf.write(wav, mix, SR)
    mp3 = out_dir / "heldout-sequence.mp3"
    ffmpeg = _ffmpeg()
    subprocess.run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(wav),
                    "-c:a", "libmp3lame", "-b:a", "96k", str(mp3)], check=True)
    wav.unlink()
    meta = {"source": mp3.name, "seconds": round(mix.size / SR, 2), "segments": segments,
            "note": "ESC-50 fold 5, held out from the checkpoint the film runs"}
    (out_dir / "heldout-sequence.json").write_text(json.dumps(meta, indent=1))
    return meta


def _ffmpeg() -> str:
    try:
        import imageio_ffmpeg
    except ImportError:  # fall back to a system ffmpeg
        return "ffmpeg"
    return imageio_ffmpeg.get_ffmpeg_exe()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="/home/user/.cache/neuroaudio/esc50")
    ap.add_argument("--out", default="assets/demo")
    args = ap.parse_args(argv)
    meta = build(Path(args.data), Path(args.out))
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
