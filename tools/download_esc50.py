"""Fetch ESC-50 audio for the clips listed in ``meta/esc50.csv``.

Two things are handled here:

1. **LFS placeholders.** The GitHub checkout of ESC-50 stores audio in Git LFS;
   without ``git-lfs`` a plain clone leaves 0-byte WAV placeholders. Each clip is
   re-downloaded from the repository's ``raw`` endpoint, keeping the official
   file names so folds and sample IDs stay authoritative.
2. **Metadata.** ``meta/esc50.csv`` is fetched from ``raw`` when it is missing,
   so the script works on an empty directory too.

    python tools/download_esc50.py --root data/esc50 --jobs 16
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
RAW_META = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/meta/esc50.csv"


def needs_download(path: Path) -> bool:
    return not path.exists() or path.stat().st_size < 1024


def ensure_meta(root: Path) -> Path:
    """Return the metadata CSV, downloading it when absent."""
    meta = root / "meta" / "esc50.csv"
    if meta.exists() and meta.stat().st_size > 1024:
        return meta
    meta.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(RAW_META, timeout=60) as r:
        data = r.read()
    if b"filename" not in data[:200]:
        raise RuntimeError("downloaded esc50.csv does not look like the ESC-50 metadata")
    meta.write_bytes(data)
    print(f"wrote {meta} ({len(data)} bytes)")
    return meta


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
    root.mkdir(parents=True, exist_ok=True)
    audio = root / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    try:
        meta = ensure_meta(root)
    except Exception as exc:  # noqa: BLE001 - offline / rate limited
        print(f"could not obtain {root/'meta'/'esc50.csv'}: {exc}", file=sys.stderr)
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
