"""Regenerate every headline number from the shipped checkpoints.

    python tools/refresh_evidence.py --data ../data/esc50

Each artefact under ``runs/`` that the README quotes is produced by one command
below; this script runs them in order and prints what changed, so the project's
claims can never drift away from its measurements. Anything that needs a
retrain is listed but not run (``--only`` selects a subset).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def _step(name: str, cmd: list[str]) -> dict:
    print(f"[{name}] {' '.join(cmd[1:])}", flush=True)
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    tail = (res.stdout + res.stderr).strip().splitlines()[-3:]
    print("   " + "\n   ".join(tail), flush=True)
    return {"step": name, "returncode": res.returncode, "tail": tail}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="../data/esc50")
    ap.add_argument("--run", default="runs/folds_mc/snn_fold5")
    ap.add_argument("--only", nargs="*", default=None,
                    help="subset of: resources, hardware, quantization, sparse, classes, sparsity")
    args = ap.parse_args(argv)
    only = set(args.only or ["resources", "hardware", "quantization", "sparse", "classes", "sparsity"])

    steps: list[dict] = []
    if "resources" in only:
        steps.append(_step("resources", [PY, "tools/resource_estimate.py", "--run", args.run,
                                         "--out", "runs/resources.json"]))
    if "hardware" in only:
        steps.append(_step("hardware", [PY, "tools/hardware_report.py", "--run", args.run,
                                        "--data", args.data, "--out", "runs/hardware.json",
                                        "--samples", "128", "--state-bits", "16", "--bits", "8"]))
    if "quantization" in only:
        # precision sweep (PTQ / QAT / integer datapath) is its own measurement
        steps.append(_step("quantization", [PY, "tools/quantization_report.py", "--run", args.run,
                                            "--data", args.data, "--out", "runs/quantization.json",
                                            "--samples", "128", "--qat-epochs", "3"]))
    if "sparse" in only:
        steps.append(_step("sparse", [PY, "tools/sparse_report.py", "--data", args.data,
                                      "--out", "runs/sparse_exec.json",
                                      "--checkpoints", args.run, "--samples", "64"]))
    if "classes" in only:
        steps.append(_step("classes", [PY, "tools/class_analysis.py", "--checkpoint", args.run,
                                       "--data", args.data, "--out", "runs/class_analysis.json"]))
    if "sparsity" in only:
        steps.append(_step("sparsity", [PY, "tools/run_experiments.py", "--data", args.data,
                                        "--out", "runs", "--only", "sparsity"]))

    failed = [s for s in steps if s["returncode"] != 0]
    print(json.dumps({"steps": [s["step"] for s in steps], "failed": [s["step"] for s in failed]}))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
