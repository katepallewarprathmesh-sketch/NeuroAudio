#!/usr/bin/env python3
"""Build the demo film: picture cut, sound track laid against it, narration on top.

    python tools/make_film.py <capture.webm> <marks.json> <out.mp4>

Everything is placed from the capture's own measurements, not from a hand kept
timeline:

* the picture is cut to the frame scene 1 was actually put on screen, so the film
  opens on a full frame instead of the capture's warm-up;
* ``audio_delay`` (in ``marks.json``) is where the listening panel started the clip,
  so the room audio lands on the frame that is hearing it, after the same cut;
* each narration line starts at the measured start of the scene it describes, and
  the film is as long as the last line needs. Nothing is stretched to fill, and the
  film never runs past the recording, which would hold one frame on screen.

The room audio sits under the voice, deliberately low: it is there to show that the
picture and the sound are the same recording, not to be listened to on its own.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# scene key -> the line that describes it, in the order the scenes appear
VOICES = [("s1", "vo-11"), ("s2", "vo-6"), ("budget", "vo-7"), ("s3", "vo-3"),
          ("s4", "vo-13"), ("tail", "vo-14")]
ROOM_GAIN = 0.30
VOICE_GAIN = 1.9
LEAD_IN = 0.35          # silence before the first word


def ffmpeg() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def duration(ff: str, path: str | Path) -> float:
    err = subprocess.run([ff, "-hide_banner", "-i", str(path)],
                         capture_output=True, text=True).stderr
    for line in err.splitlines():
        if "Duration:" in line:
            stamp = line.split("Duration:")[1].split(",")[0].strip()
            h, m, s = stamp.split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
    raise SystemExit(f"could not read the duration of {path}")


def cut(ff: str, src: Path, out: Path, start: float) -> Path:
    """Drop the capture's head: the first shot is on screen from `start`."""
    subprocess.run([ff, "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}",
                    "-i", str(src), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-r", "25", "-an", str(out)], check=True)
    return out


def main(argv: list[str]) -> int:
    src, marks_path, out = Path(argv[1]), argv[2], argv[3]
    marks = json.loads(Path(marks_path).read_text())
    scenes = marks.get("scenes") or {}
    ff = ffmpeg()

    room = ROOT / "assets" / "demo" / "heldout-sequence.mp3"
    voices = [ROOT / "assets" / "demo" / f"{name}.mp3" for _, name in VOICES]
    missing = [str(p) for p in [room, *voices] if not p.exists()]
    if missing:
        # the takes are named one per scene; a missing one means the film would be
        # silently narrated in the wrong places, so say which and stop
        raise SystemExit("missing narration: " + ", ".join(missing) +
                         "\nrebuild a line with add_voice and the script in docs/internal")

    # the capture keeps rolling before the first shot is framed: start the film on it
    head = max(0.0, float(scenes.get("s1") or 0.0) - 0.2)
    raw = max(0.1, float(marks.get("duration") or duration(ff, src)) - head)
    picture = cut(ff, src, src.with_name("cut.mp4"), head) if head > 0.05 else src

    # one narration line per scene, at the measured start of that scene
    starts = sorted(max(0.0, float(scenes.get(k, 0.0)) - head) for k, _ in VOICES)
    lines, cursor = [], LEAD_IN
    for i, (voice, start) in enumerate(zip(voices, starts)):
        # the first line opens the film; every later line waits for its scene
        at = LEAD_IN if i == 0 else max(start, cursor)
        lines.append((voice, at))
        cursor = at + duration(ff, voice) + 0.3

    # A line belongs to the scene it describes, so it is never moved earlier to fit
    # the picture: the capture is what gets made long enough. Anything past the end
    # of the recording would be a held last frame, which is the one thing this film
    # must not have, so the film stops there and the overrun is reported.
    total = round(min(raw - 0.05, cursor - 0.25), 3)
    if lines[-1][1] + duration(ff, lines[-1][0]) > total + 0.05:
        print("warning: the last line runs past the recording; capture a longer "
              "tail (--tail)", file=sys.stderr)

    room_from = max(0.0, float(marks.get("audio_delay") or 0.0) - head)

    cmd = [ff, "-y", "-hide_banner", "-loglevel", "error", "-i", str(picture),
           "-i", str(room)]
    for v, _ in lines:
        cmd += ["-i", str(v)]

    parts, mixin = [], []
    ms = int(round(room_from * 1000))
    parts.append(f"[1:a]aresample=48000,adelay={ms}|{ms},volume={ROOM_GAIN},"
                 f"apad=whole_dur={total}[room]")
    mixin.append("[room]")
    for i, (_, at) in enumerate(lines):
        idx = i + 2
        delay_ms = int(round(at * 1000))
        parts.append(
            f"[{idx}:a]aresample=48000,adelay={delay_ms}|{delay_ms},"
            f"volume={VOICE_GAIN},apad=whole_dur={total}[v{i}]")
        mixin.append(f"[v{i}]")
    parts.append("".join(mixin) + f"amix=inputs={len(mixin)}:duration=longest:normalize=0,"
                                  f"alimiter=limit=0.95[a]")

    cmd += ["-filter_complex", ";".join(parts), "-map", "0:v", "-map", "[a]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-pix_fmt", "yuv420p", "-r", "25",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
            "-t", f"{total}", out]
    subprocess.run(cmd, check=True)

    print(json.dumps({"out": str(out), "seconds": total, "room_from": round(room_from, 2),
                      "narration": [{"file": v.name, "at": round(a, 2)} for v, a in lines]},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
