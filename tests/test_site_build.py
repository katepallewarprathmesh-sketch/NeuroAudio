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


def test_page_loads_nothing_it_does_not_ship(tmp_path):
    """Offline-safe means no subresources, not no hyperlinks.

    An <a href> to GitHub costs nothing until it is clicked, so outbound links are
    allowed. Anything the browser fetches on load is not: no scripts, stylesheets,
    fonts, images or @import.
    """
    out = tmp_path / "public"
    subprocess.run([sys.executable, "tools/build_site.py", "--out", str(out)],
                   cwd=ROOT, check=True, capture_output=True, timeout=120)
    html = (out / "index.html").read_text()
    assert "<link" not in html
    assert "@import" not in html
    assert "<script src" not in html
    assert "src=\"http" not in html
    assert "url(http" not in html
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


def test_asgi_entrypoint_answers_every_path_vercel_will_use():
    """Vercel's python runtime imports this exact object by name."""
    import asyncio
    import sys

    sys.path.insert(0, str(ROOT))
    from tools.build_site import app

    async def call(path):
        messages = []

        async def receive():
            return {"type": "http.request", "body": b""}

        async def send(message):
            messages.append(message)

        await app({"type": "http", "path": path, "headers": []}, receive, send)
        head, body = messages[0], messages[1]
        return head["status"], dict(head["headers"]), body["body"]

    status, headers, body = asyncio.run(call("/"))
    assert status == 200 and b"<html" in body.lower()
    status, headers, body = asyncio.run(call("/api/evidence"))
    assert status == 200
    assert headers[b"content-type"] == b"application/json; charset=utf-8"
    assert len(json.loads(body)) >= 20
    status, _, _ = asyncio.run(call("/unknown"))
    assert status == 200            # a shared link never 404s


def test_pyproject_declares_the_entrypoint_vercel_looks_for():
    text = (ROOT / "pyproject.toml").read_text()
    assert "[tool.vercel]" in text
    assert 'entrypoint = "tools.build_site:app"' in text


def test_the_film_and_its_poster_are_shipped_and_reachable(tmp_path):
    """The page opens with the demo film, so the film has to be in the build.

    The player is created on click, which means the page still loads no
    subresources on its own: the poster is the only image, and it ships with the
    build rather than being fetched from somewhere else.
    """
    out = tmp_path / "public"
    subprocess.run([sys.executable, "tools/build_site.py", "--out", str(out)],
                   cwd=ROOT, check=True, capture_output=True, timeout=180)
    html = (out / "index.html").read_text()
    assert "media/poster.jpg" in html
    assert "media/neuroaudio-demo.mp4" in html
    film = out / "media" / "neuroaudio-demo.mp4"
    poster = out / "media" / "poster.jpg"
    assert film.is_file() and film.stat().st_size > 1_000_000
    assert poster.is_file() and poster.stat().st_size > 10_000


def test_the_asgi_app_serves_the_film_without_a_build():
    """Vercel answers from the ASGI entrypoint, so it has to know the film too."""
    import asyncio
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_site", ROOT / "tools" / "build_site.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for path, ctype in (("/media/neuroaudio-demo.mp4", "video/mp4"),
                        ("/media/poster.jpg", "image/jpeg")):
        status, got, body = mod._route(path)
        assert status == 200 and got == ctype
        assert len(body) > 10_000
