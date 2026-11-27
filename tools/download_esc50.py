"""Fetch ESC-50 audio for the clips listed in ``meta/esc50.csv``.

The GitHub checkout of ESC-50 stores audio in Git LFS; without ``git-lfs`` a
plain clone leaves 0-byte placeholders (and the upstream LFS link endpoint is
not always reachable). This script fills in any missing/placeholder WAV by
downloading the exact clip from the repository's ``raw`` endpoint, keeping the
official file names so folds and sample IDs stay authoritative.

    python tools/download_esc50.py --root /home/user/data/esc50 --jobs 16
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

RAW = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/{name}"


def needs_download(path: Path) -> bool:
    return not path.exists() or path.stat().st_size < 1024


def fetch(name: str, audio_dir: Path, retries: int = 4) -> str:
    dest = audio_dir / name
    if not needs_download(dest):
        return "skip"
    last = ""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(RAW.format(name=name), timeout=60) as r:
                data = r.read()
            if len(data) < 1024:
                raise ValueError(f"short body ({len(data)} bytes)")
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return "ok"
        except (urllib.error.URLError, ValueError, TimeoutError, OSError) as exc:
            last = str(exc)
            time.sleep(1.5 * (attempt + 1))
    return f"fail: {name} ({last})"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data/esc50", help="ESC-50 checkout root")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N clips")
    args = ap.parse_args(argv)

    root = Path(args.root)
    meta = root / "meta" / "esc50.csv"
    audio = root / "audio"
    if not meta.exists() or not audio.exists():
        print(f"missing {meta} or {audio}", file=sys.stderr)
        return 2
    names = [row["filename"] for row in csv.DictReader(meta.open(newline=""))]
    if args.limit:
        names = names[: args.limit]
    todo = [n for n in names if needs_download(audio / n)]
    print(f"{len(names)} clips, {len(todo)} to download ({len(names) - len(todo)} present)")
    if not todo:
        return 0
    ok = fail = skip = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(fetch, n, audio): n for n in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            if res == "ok":
                ok += 1
            elif res == "skip":
                skip += 1
            else:
                fail += 1
                print(res, file=sys.stderr)
            if i % 100 == 0 or i == len(todo):
                print(f"  [{i}/{len(todo)}] ok={ok} fail={fail} skip={skip}", flush=True)
    print(f"done: ok={ok} fail={fail} skip={skip}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
