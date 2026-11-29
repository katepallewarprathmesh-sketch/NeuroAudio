#!/usr/bin/env bash
# Lay the sound track against a captured film and encode the deliverable.
#
#   tools/make_film.sh <capture.webm> <audio.mp3> <out.mp4> <audio_delay_seconds> [total_seconds]
#
# The delay is measured by tools/capture_demo.py: the moment the demo clip was
# reset to the top, plus how far the engine was into it when the listening panel
# opened. Chromium keeps recording after the last cut, so pass the run length as
# the fifth argument to trim the tail.
set -euo pipefail

VIDEO=${1:?video}
AUDIO=${2:?audio}
OUT=${3:-assets/demo/neuroaudio-demo.mp4}
DELAY=${4:-0}
TOTAL=${5:-}

python3 - "$VIDEO" "$AUDIO" "$OUT" "$DELAY" "$TOTAL" <<'PY'
import json, subprocess, sys, tempfile, pathlib

video, audio, out, delay, total = sys.argv[1:6]
delay = float(delay or 0)
try:
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    ff = "ffmpeg"

def duration(path: str) -> float:
    err = subprocess.run([ff, "-hide_banner", "-i", path], capture_output=True, text=True).stderr
    for line in err.splitlines():
        if "Duration:" in line:
            stamp = line.split("Duration:")[1].split(",")[0].strip()
            h, m, s = stamp.split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
    raise SystemExit(f"could not read duration of {path}")

raw = duration(video)
end = min(raw, float(total)) if total else raw
ms = int(round(delay * 1000))
cmd = [ff, "-y", "-hide_banner", "-loglevel", "error",
       "-i", video, "-i", audio,
       "-filter_complex", f"[1:a]adelay={ms}|{ms},volume=1.0,apad=whole_dur={end}[a]",
       "-map", "0:v", "-map", "[a]",
       "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
       "-r", "25", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
       "-t", f"{end}", out]
subprocess.run(cmd, check=True)
print(f"wrote {out}  ({end:.1f} s, audio from {delay:.3f} s)")
PY
