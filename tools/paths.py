"""One place for the relative paths the tools share.

Every tool in this directory takes ``--data`` and defaults to the checkout
location the README documents (``../data/esc50``, beside the repo). The commands
in the README run from the repo root, so that default is what reproduces them.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: default ESC-50 checkout, resolved the way the README's commands resolve it
DEFAULT_DATA = "../data/esc50"

#: regenerable caches live under runs/cache, which .gitignore already excludes,
#: instead of /tmp, so a rerun cannot silently reuse another machine's state
DEFAULT_CACHE = ROOT / "runs" / "cache"
