"""Shared fixtures: a tiny synthetic ESC-50-shaped dataset for fast tests."""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def mini_esc50(tmp_path_factory) -> Path:
    """4 classes x 5 folds x 3 takes = 60 synthetic 1 s clips in ESC-50 layout."""
    root = tmp_path_factory.mktemp("mini_esc50")
    (root / "audio").mkdir()
    (root / "meta").mkdir()
    import soundfile as sf

    rng = np.random.default_rng(0)
    classes = ["dog", "rain", "engine", "glass_breaking"]
    rows = []
    sr = 22050
    t = np.arange(sr) / sr
    for target, category in enumerate(classes):
        for fold in range(1, 6):
            for take in range(3):
                fname = f"{fold}-{100000 + target * 100 + fold * 10 + take}-A-{target}.wav"
                freq = 220.0 * (target + 1) * (1 + 0.1 * take)
                y = 0.4 * np.sin(2 * np.pi * freq * t) + 0.02 * rng.standard_normal(sr)
                sf.write(root / "audio" / fname, y.astype(np.float32), sr)
                rows.append(
                    {"filename": fname, "fold": fold, "target": target,
                     "category": category, "esc10": "False", "src_file": 100000,
                     "take": "A"}
                )
    with (root / "meta" / "esc50.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return root


@pytest.fixture(scope="session")
def esc50_root() -> Path:
    """Real ESC-50 checkout, if available (skips otherwise).

    The dataset is deliberately *not* in the repository (~810 MB). Point the
    ``NEUROAUDIO_DATA`` environment variable at it, or keep a checkout in
    ``data/esc50``; tests that need real audio skip when neither exists.
    """
    candidates = [
        Path(os.environ["NEUROAUDIO_DATA"]) if os.environ.get("NEUROAUDIO_DATA") else None,
        Path(__file__).resolve().parents[2] / "data" / "esc50",
        Path("data/esc50"),
    ]
    candidates = [c for c in candidates if c is not None]
    for c in candidates:
        if (c / "meta" / "esc50.csv").exists() and (c / "audio").exists():
            return c
    pytest.skip(
        "ESC-50 not found; run tools/download_esc50.py and set NEUROAUDIO_DATA to its path"
    )
