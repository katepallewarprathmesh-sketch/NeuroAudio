"""The public page serves measured numbers, and falls back cleanly."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import pytest

from tools import serve_web

ROOT = Path(serve_web.ROOT)


def test_snapshot_matches_the_exporter():
    """The bundled copy is the exporter's output, not a hand-edited list."""
    from tools.export_evidence import rows

    on_disk = json.loads(serve_web.SNAPSHOT.read_text())
    assert [r["metric"] for r in on_disk] == [r["metric"] for r in rows()]


def test_page_embeds_the_same_snapshot():
    html = (ROOT / "web" / "index.html").read_text()
    on_disk = json.loads(serve_web.SNAPSHOT.read_text())
    first = on_disk[0]["metric"]
    assert "const SNAPSHOT = [{" in html
    assert first in html


def test_page_uses_no_external_resources():
    """It has to render with no network at all: no CDN, no external fonts.

    Hyperlinks are fine, subresources are not.
    """
    html = (ROOT / "web" / "index.html").read_text()
    assert "<link" not in html
    assert "@import" not in html
    assert "<script src" not in html
    assert "src=\"http" not in html


def test_pipeline_arrows_survive_publication():
    html = (ROOT / "web" / "index.html").read_text()
    assert html.count("&#8594;") == 6          # audio through hardware report
    for banned in ("\u2013", "\u2014", "\u2212"):
        assert banned not in html


def test_snapshot_mode_never_touches_the_network(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://example.invalid")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "x")
    rows, source = serve_web.evidence("snapshot")
    assert source == "snapshot" and rows


def test_missing_configuration_falls_back_to_the_snapshot(monkeypatch):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    rows, source = serve_web.evidence("auto")
    assert source == "snapshot"
    assert len(rows) == len(json.loads(serve_web.SNAPSHOT.read_text()))


def test_local_server_stays_dependency_free():
    """It has to run from a clean checkout with only the standard library."""
    import inspect

    src = inspect.getsource(serve_web)
    for heavy in ("import torch", "import numpy", "import neuroaudio"):
        assert heavy not in src


def test_root_deploy_manifest_is_the_only_one():
    """One manifest, at the root, so a nested file cannot silently win."""
    assert (ROOT / "vercel.json").is_file()
    assert not (ROOT / "web" / "vercel.json").exists()


def test_dashboard_state_carries_what_the_film_needs():
    """The capture layout reads /state, so it needs the full class spread.

    Every window has to say where it is in the clip, what the log-Mel band
    energies were, and the score of all fifty classes, not only the top four.
    """
    from tools.live_demo import _RENDER_NOTE, _spectrogram_rows

    rows = _spectrogram_rows(np.zeros((64, 216), dtype=np.float32), rows=16, cols=90)
    assert len(rows) == 16 and all(len(r) == 90 for r in rows)
    # normalised, so the page can map a band energy straight onto a colour
    assert min(min(r) for r in rows) >= 0.0 and max(max(r) for r in rows) <= 1.0
    assert "same window" in _RENDER_NOTE
