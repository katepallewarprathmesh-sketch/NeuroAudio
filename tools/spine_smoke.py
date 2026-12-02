#!/usr/bin/env python3
"""Compile and run the embedded C baseline, so the port claim stays honest.

    python tools/spine_smoke.py

The SDK stack in the Innatera diagram has three runtimes: Talamo on the host in
Python, Spine SDK in C on the core, and Spine Tools to build and debug it. We own
the first, cannot own the second or third, and can own the *shape* of the second:
a fixed point, event driven, int8 inference loop small enough for a microcontroller.

This tool compiles that loop with the host C compiler, runs it, and fails if the
arithmetic check inside it stops holding. It is a smoke test of the runtime shape,
not a hardware test: no vendor compiler and no board are involved, and the file it
builds says so at the top.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "deploy" / "spine" / "spine_micro_baseline.c"
EXPECTED = (
    "topology 128-192-96-50, 47808 int8 weights, 47808 bytes",
    "ramp check: 4 neurons of weight 8.0, threshold 1.0, first spike at step 7 "
    "(expected 7), membrane after reset 0 (expected 0)",
)


def main() -> int:
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        print("[spine] no C compiler on this box, skipping", flush=True)
        return 0
    binary = Path("/tmp/spine_baseline")
    build = subprocess.run([cc, "-O2", "-Wall", "-Werror", "-o", str(binary), str(SOURCE)],
                           capture_output=True, text=True)
    if build.returncode != 0:
        print(build.stderr, flush=True)
        return 1
    run = subprocess.run([str(binary)], capture_output=True, text=True)
    out = run.stdout
    print(out, end="")
    missing = [line for line in EXPECTED if line not in out]
    if missing or run.returncode != 0:
        print(f"[spine] FAILED: {missing}", flush=True)
        return 1
    print("[spine] ok: int8 weights, integer membrane, event driven, arithmetic checked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
