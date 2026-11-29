"""The build has to work on a fresh clone with no dependencies installed.

Vercel clones the repo, runs the build command, and errors the deployment if
either step fails. Both of those are checked here, without needing the network.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_deploy_manifest_has_no_framework(tmp_path):
    """An auto-detected 'python' framework is what broke the first deploys."""
    cfg = json.loads((ROOT / "vercel.json").read_text())
    assert "framework" not in cfg
    assert cfg["outputDirectory"] == "public"
    assert cfg["buildCommand"].startswith("python3 tools/build_site.py")
    assert "installCommand" in cfg


def test_build_runs_and_produces_a_servable_tree(tmp_path):
    out = tmp_path / "public"
    res = subprocess.run([sys.executable, "tools/build_site.py", "--out", str(out)],
                         cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    assert (out / "index.html").is_file()
    assert (out / "api" / "evidence").is_file()
    rows = json.loads((out / "api" / "evidence").read_text())
    assert len(rows) >= 20


def test_page_needs_nothing_it_does_not_ship(tmp_path):
    out = tmp_path / "public"
    subprocess.run([sys.executable, "tools/build_site.py", "--out", str(out)],
                   cwd=ROOT, check=True, capture_output=True, timeout=120)
    html = (out / "index.html").read_text()
    assert "http://" not in html and "https://" not in html
    assert "<link" not in html
    # the only fetch is same-origin, which the build answers with a static file
    assert 'fetch("/api/evidence"' in html
    assert (out / "api" / "evidence").exists()


def test_page_survives_a_missing_api():
    """If the static API route ever disappears, the inline snapshot shows."""
    html = (ROOT / "web" / "index.html").read_text()
    assert "catch (err)" in html
    assert "const SNAPSHOT = [{" in html


def test_vercel_ignores_the_python_app():
    """vercel.json must override the Python framework Vercel guesses from
    pyproject.toml, so the repo's CLI is never treated as a web app."""
    cfg = json.loads((ROOT / "vercel.json").read_text())
    assert cfg.get("buildCommand") != "pip install ."
    assert "public" in cfg["outputDirectory"]
