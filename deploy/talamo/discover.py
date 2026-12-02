#!/usr/bin/env python3
"""Print everything about your Talamo install that we cannot see from outside.

    docker exec -it <container> python3 /work/NeuroAudio/deploy/talamo/discover.py

Run this first. It answers, from your image rather than from documentation:

  * versions: SDK, Talamo, Spine, torch, and where SPINE_DIR points
  * which encoders, decoders and pipeline stages exist in this build
  * how the compiler is called and what it returns, including whether it reports
    a neuron, synapse or core count for a graph
  * whether the SoC simulator can be constructed without hardware
  * whether NIR import exists, so our exported graph can go straight in

Nothing here touches a board. Every call is wrapped, so a missing piece prints as
missing instead of stopping the report.
"""

from __future__ import annotations

import inspect
import json
import os
import sys
from pathlib import Path

REPORT: dict = {}


def note(key: str, value) -> None:
    REPORT[key] = value
    print(f"{key}: {value}")


def attempt(key: str, fn) -> None:
    try:
        note(key, fn())
    except Exception as exc:  # noqa: BLE001  the report is the point
        note(key, f"NOT AVAILABLE ({type(exc).__name__}: {exc})")


def versions() -> dict:
    out = {}
    for name in ("talamo", "spine", "spine_sdk", "nir", "torch"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "no __version__")
        except Exception as exc:  # noqa: BLE001
            out[name] = f"not importable ({type(exc).__name__})"
    out["SPINE_DIR"] = os.environ.get("SPINE_DIR", "unset")
    out["python"] = sys.version.split()[0]
    return out


def inventory() -> dict:
    out = {}
    for module, prefix in (("talamo.encoders", "encoder"),
                            ("talamo.decoders", "decoder"),
                            ("talamo.pipeline", "pipeline"),
                            ("talamo.snn", "snn")):
        try:
            mod = __import__(module, fromlist=["*"])
            names = sorted(n for n in dir(mod) if not n.startswith("_"))
            out[prefix] = names[:40]
            out[f"{prefix}_module"] = getattr(mod, "__file__", "?")
        except Exception as exc:  # noqa: BLE001
            out[prefix] = f"not importable ({type(exc).__name__})"
    return out


def pipeline_signature() -> dict:
    from talamo.pipeline.elements import Pipeline

    return {
        "init": str(inspect.signature(Pipeline.__init__)),
        "methods": [m for m in dir(Pipeline) if not m.startswith("_")][:30],
        "has_compile": hasattr(Pipeline, "compile"),
        "compile_signature": str(inspect.signature(Pipeline.compile))
        if hasattr(Pipeline, "compile") else None,
    }


def soc() -> dict:
    from talamo.device.c1 import Soc

    out = {"class": f"{Soc.__module__}.{Soc.__name__}"}
    try:
        s = Soc()
    except Exception as exc:  # noqa: BLE001
        out["construct"] = f"failed ({type(exc).__name__}: {exc})"
        return out
    out["construct"] = "ok"
    out["methods"] = [m for m in dir(s) if not m.startswith("_")][:30]
    for m in ("compile", "deploy", "run", "simulate", "resource_report", "fit"):
        if hasattr(s, m):
            try:
                out[f"{m}_signature"] = str(inspect.signature(getattr(s, m)))
            except (TypeError, ValueError) as exc:
                out[f"{m}_signature"] = f"no signature ({exc})"
    return out


def nir_import() -> dict:
    out = {}
    for module in ("talamo.nir", "talamo.io", "talamo.importers", "nir"):
        try:
            mod = __import__(module, fromlist=["*"])
            out[module] = sorted(n for n in dir(mod) if not n.startswith("_"))[:30]
        except Exception as exc:  # noqa: BLE001
            out[module] = f"not importable ({type(exc).__name__})"
    return out


def main() -> int:
    attempt("versions", versions)
    attempt("inventory", inventory)
    attempt("pipeline", pipeline_signature)
    attempt("soc", soc)
    attempt("nir", nir_import)
    attempt("example_files", lambda: sorted(
        str(p) for p in list(Path(os.environ.get("SPINE_DIR", ".")).rglob("*.md"))[:10]))
    dest = Path("/tmp/talamo_discover.json")
    try:
        dest.write_text(json.dumps(REPORT, indent=1, default=str))
        print(f"\nwrote {dest}")
    except OSError as exc:
        print(f"could not write {dest}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
