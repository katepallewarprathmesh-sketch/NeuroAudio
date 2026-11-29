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

    return {"page_bytes": len(page), "rows": len(rows)}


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
