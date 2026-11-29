"""Static site for Vercel: the page plus its evidence table.

    python tools/build_site.py --out public

Vercel clones the repo, runs this, and serves whatever lands in ``public``. No
package install, no framework, no Python at request time: the page is one HTML
file with the numbers already inline.

The front-end never calls a cross-origin API, so ``/api/evidence`` is answered by
the static file this script writes to ``public/api/evidence``. A real deployment
that wants the live table instead can point ``VERCEL_FUNCTION_URL`` at the Python
server, but the default has to work with zero configuration on a fresh clone,
which is the failure this replaced.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def build(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    page = (ROOT / "web" / "index.html").read_text()
    (out / "index.html").write_text(page)

    rows = json.loads((ROOT / "runs" / "evidence_rows.json").read_text())
    api = out / "api"
    api.mkdir(exist_ok=True)
    # served at /api/evidence, because cleanUrls strips the extension
    (api / "evidence").write_text(json.dumps(rows, separators=(",", ":")))
    (api / "evidence.json").write_text(json.dumps(rows, separators=(",", ":")))

    icon = ROOT / "assets" / "architecture.svg"
    if icon.exists():
        (out / "architecture.svg").write_text(icon.read_text())

    media = out / "media"
    media.mkdir(exist_ok=True)
    film = ROOT / "assets" / "demo" / "neuroaudio-demo.mp4"
    poster = ROOT / "assets" / "demo" / "poster.jpg"
    if film.exists():
        shutil.copyfile(film, media / "neuroaudio-demo.mp4")
    if poster.exists():
        shutil.copyfile(poster, media / "poster.jpg")

    return {"page_bytes": len(page), "rows": len(rows),
            "film": (media / "neuroaudio-demo.mp4").exists()}


# --------------------------------------------------------------------------- #
# Vercel reads ``[tool.vercel] entrypoint`` from pyproject.toml, and a repository
# with a pyproject.toml is otherwise treated as a Python application, which
# fails before any build command runs. So the entrypoint is this module, as an
# ASGI app: three paths, answered from memory or from the files beside it, with
# no third-party imports, because the deployment installs nothing.
# --------------------------------------------------------------------------- #

_PAGE: str | None = None
_ROWS: str | None = None


def _page() -> str:
    global _PAGE
    if _PAGE is None:
        _PAGE = (ROOT / "web" / "index.html").read_text()
    return _PAGE


def _rows() -> str:
    global _ROWS
    if _ROWS is None:
        rows = json.loads((ROOT / "runs" / "evidence_rows.json").read_text())
        _ROWS = json.dumps(rows, separators=(",", ":"))
    return _ROWS


_MEDIA = {
    "/media/neuroaudio-demo.mp4": ("video/mp4", "assets/demo/neuroaudio-demo.mp4"),
    "/media/poster.jpg": ("image/jpeg", "assets/demo/poster.jpg"),
}


def _route(path: str) -> tuple[int, str, bytes]:
    """``(status, content_type, body)`` for one request path."""
    if path in _MEDIA:
        ctype, rel = _MEDIA[path]
        f = ROOT / rel
        if f.exists():
            return 200, ctype, f.read_bytes()
    if path in ("/", "/index.html"):
        return 200, "text/html; charset=utf-8", _page().encode()
    if path in ("/api/evidence", "/api/evidence.json", "/api/evidence/"):
        return 200, "application/json; charset=utf-8", _rows().encode()
    if path == "/healthz":
        return 200, "application/json", b'{"ok":true}'
    if path in ("/architecture.svg", "/assets/architecture.svg"):
        svg = ROOT / "assets" / "architecture.svg"
        if svg.exists():
            return 200, "image/svg+xml", svg.read_bytes()
    # unknown paths get the page, so a shared link never 404s
    return 200, "text/html; charset=utf-8", _page().encode()


async def app(scope: Any, receive: Any, send: Any) -> None:
    """Minimal ASGI application: no framework, no dependencies."""
    if scope["type"] != "http":
        return
    path = scope.get("path") or "/"
    status, ctype, body = _route(path)
    await send({
        "type": "http.response.start",
        "status": status,
        "headers": [
            (b"content-type", ctype.encode()),
            (b"content-length", str(len(body)).encode()),
            (b"cache-control", b"public, max-age=0, must-revalidate"),
            (b"x-content-type-options", b"nosniff"),
        ],
    })
    await send({"type": "http.response.body", "body": body})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="public")
    args = ap.parse_args(argv)
    out = Path(args.out if Path(args.out).is_absolute() else ROOT / args.out)
    if out.exists():
        shutil.rmtree(out)
    info = build(out)
    print(f"wrote {out} ({info['page_bytes']} B page, {info['rows']} evidence rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
