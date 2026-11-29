"""Serve the public NeuroAudio page and its evidence table.

    python tools/serve_web.py --port 8000

Two ways the page can get its numbers:

* ``/api/evidence`` reads the published table over Supabase's REST endpoint when
  ``SUPABASE_URL`` and ``SUPABASE_ANON_KEY`` are present in the environment, so a
  deployed page shows the live table.
* without them, it serves ``runs/evidence_rows.json``, the snapshot that
  ``tools/export_evidence.py`` writes and that the page also carries inline.

Either way the numbers are the ones measured under ``runs/``; the REST call only
decides whether the page is reading the database or the bundled copy. Write keys
are never used here: the page only needs read access on a table with row level
security and a select policy.

The deploy manifest and ``vercel.json`` are written by ``--manifest`` so the
static build has no build step and no framework to install.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
SNAPSHOT = ROOT / "runs" / "evidence_rows.json"
TABLE = "neuroaudio_evidence"
TIMEOUT = 8.0


def snapshot() -> list[dict]:
    return json.loads(SNAPSHOT.read_text())


def from_database() -> list[dict] | None:
    """Rows from Supabase's REST endpoint, or ``None`` when it is not configured."""
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_ANON_KEY")
    if not url or not key:
        return None
    query = f"{url.rstrip('/')}/rest/v1/{TABLE}?select=metric,value,unit,artefact&order=id"
    req = urllib.request.Request(query, headers={
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Accept": "application/json",
    })
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as res:
            rows = json.loads(res.read().decode())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"[evidence] database unavailable ({exc}); serving the snapshot")
        return None
    if not isinstance(rows, list) or not rows:
        return None
    return rows


def evidence(requested: str = "auto") -> tuple[list[dict], str]:
    """``(rows, source)`` where source is ``database`` or ``snapshot``."""
    if requested != "snapshot":
        rows = from_database()
        if rows is not None:
            return rows, "database"
    return snapshot(), "snapshot"


def manifest() -> dict[str, Any]:
    """Static deploy description: no build, one HTML file, one JSON snapshot."""
    return {
        "version": 3,
        "public": False,
        "cleanUrls": True,
        "trailingSlash": False,
        "headers": [
            {"source": "/(.*)", "headers": [
                {"key": "X-Content-Type-Options", "value": "nosniff"},
                {"key": "Referrer-Policy", "value": "strict-origin-when-cross-origin"},
            ]},
        ],
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "NeuroAudioWeb/1.0"

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send(200, (WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/evidence":
            rows, source = evidence()
            payload = json.dumps(rows).encode()
            self._send(200, payload, "application/json")
            print(f"[evidence] {len(rows)} rows from {source}")
        elif path == "/healthz":
            self._send(200, b'{"ok":true}', "application/json")
        else:
            self._send(404, b"not found", "text/plain; charset=utf-8")

    def log_message(self, fmt: str, *args: Any) -> None:
        if os.environ.get("NEUROAUDIO_WEB_QUIET") != "1":
            super().log_message(fmt, *args)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--manifest", action="store_true",
                    help="write web/vercel.json and exit")
    args = ap.parse_args(argv)

    if args.manifest:
        (WEB / "vercel.json").write_text(json.dumps(manifest(), indent=2) + "\n")
        print("wrote web/vercel.json")
        return 0

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    rows, source = evidence()
    print(f"serving web/ on http://{args.host}:{args.port} "
          f"({len(rows)} evidence rows, {source})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
