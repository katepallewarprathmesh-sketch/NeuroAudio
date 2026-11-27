"""Pre-extract ESC-50 features into the on-disk cache (once, then reuse).

Training reads a SHA1-keyed ``.npz`` cache so repeated runs skip librosa. This
script warms that cache for a given feature config, which is useful before a
sweep or when the raw audio lives outside the project tree.

    python tools/cache_features.py --data ../data/esc50 --cache cache

The cache is derived data: it can always be deleted and rebuilt.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuroaudio._core.data.dataset import ESC50  # noqa: E402
from neuroaudio._core.data.loader import split_features  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/esc50", help="ESC-50 root (audio/ + meta/)")
    ap.add_argument("--cache", default="cache", help="cache directory")
    ap.add_argument("--feature", choices=["logmel", "mfcc"], default="logmel")
    ap.add_argument("--n-mels", type=int, default=64)
    ap.add_argument("--n-mfcc", type=int, default=40)
    ap.add_argument("--n-fft", type=int, default=512)
    ap.add_argument("--hop", type=int, default=512)
    ap.add_argument("--sample-rate", type=int, default=22050)
    ap.add_argument("--duration", type=float, default=5.0)
    ap.add_argument("--test-fold", type=int, default=5)
    ap.add_argument("--val-fold", type=int, default=4)
    args = ap.parse_args(argv)

    root = Path(args.data)
    if not (root / "meta" / "esc50.csv").exists():
        print(f"{root / 'meta' / 'esc50.csv'} not found; run tools/download_esc50.py first",
              file=sys.stderr)
        return 2

    config = {
        "kind": args.feature,
        "n_mels": args.n_mels,
        "n_mfcc": args.n_mfcc,
        "n_fft": args.n_fft,
        "hop_length": args.hop,
        "win_length": args.n_fft,
        "sample_rate": args.sample_rate,
        "duration": args.duration,
    }
    dataset = ESC50(root, validate=False)
    split = dataset.split(test_fold=args.test_fold, val_fold=args.val_fold)
    t0 = time.perf_counter()
    train_fs, val_fs, test_fs = split_features(dataset, split, config, Path(args.cache))
    elapsed = time.perf_counter() - t0
    for name, fs in (("train", train_fs), ("val", val_fs), ("test", test_fs)):
        print(f"  {name:5s} {fs.features.shape} {fs.features.dtype}  {len(fs)} clips")
    print(f"cached in {Path(args.cache).resolve()} ({elapsed:.1f}s, config {args.feature})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
