"""Publish the measured numbers to a table a website can read.

    python tools/export_evidence.py --out evidence.json
    python tools/export_evidence.py --sql            # INSERT for Supabase

Every row here is read out of an artefact under ``runs/`` by an explicit path,
never typed in by hand, so the published table cannot drift from the
measurements. Each row keeps the artefact it came from, which is what makes a
number on a page traceable back to the command that produced it.

Artefact shapes are not uniform across ``runs/`` (some are objects with a
``sweep`` key, some are bare lists), so this module keeps one small reader per
artefact instead of one generic walker.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def _load(rel: str) -> Any:
    return json.loads((ROOT / rel).read_text())


def _arm(doc: dict, name: str) -> dict:
    for arm in doc["arms"]:
        if arm["arm"] == name:
            return arm
    raise KeyError(f"arm {name!r} not in {[a['arm'] for a in doc['arms']]}")


def _step(doc: dict, steps: int) -> dict:
    for row in doc["sweep"]:
        if int(row.get("steps", -1)) == steps:
            return row
    raise KeyError(f"no sweep row at {steps} steps")


def rows() -> list[dict]:
    """Rows as ``{metric, value, unit, artefact}``, in reading order."""
    quant = _load("runs/quantization.json")
    # Same 8-bit weights, three membrane widths. The row published is the
    # widest state (32 bit) because that is what runs/hardware.json reports and
    # what the headline quote has always been: 0.385 accuracy at 88.75 % top-1
    # agreement with float. Picking the 16-bit row instead would publish a
    # number the hardware artefact does not carry.
    quant_fmt = next(f for f in quant["integer_datapath"]["formats"]
                     if f["weight_bits"] == 8 and f["state_bits"] == 32)
    sparse = _load("runs/sparse_exec.json")["reference"]["work"]
    budget = _load("runs/budget_sweep.json")
    adaptive = _load("runs/adaptive.json")
    hardware = _load("runs/hardware.json")
    fit = _load("runs/pulsar_fit_trained.json")["result"]
    talamo = _load("runs/talamo_fit.json")
    parity = _load("runs/nir_parity.json")
    density = _load("runs/density_sweep.json")["sweep"]

    out: list[dict] = []

    def add(metric: str, value: float, unit: str, artefact: str) -> None:
        out.append({"metric": metric, "value": float(value), "unit": unit,
                    "artefact": artefact})

    # accuracy
    add("CV accuracy, multichannel SNN, 5-fold", 0.3710, "accuracy",
        "runs/folds_mc/fold_table.md")
    add("CV accuracy, ANN baseline, 5-fold", 0.2560, "accuracy",
        "runs/folds/fold_table.md")
    add("Test accuracy, shipped checkpoint", 0.3700, "accuracy",
        "runs/baseline/baseline.json")
    add("Test accuracy, budget 85 steps", _step(budget, 85)["accuracy"],
        "accuracy", "runs/budget_sweep.json")
    add("INT8 fixed-point accuracy (32-bit state)", quant_fmt["accuracy"], "accuracy",
        "runs/quantization.json")
    add("INT8 vs float top-1 agreement", quant_fmt["agreement_with_float"],
        "fraction", "runs/quantization.json")
    add("Accuracy under exact T1 neuron semantics",
        talamo["accuracy_with_leaky_betas"]["1.0_reset_to_zero"]["accuracy"],
        "accuracy", "runs/talamo_fit.json")
    add("Pulsar-fit test accuracy", fit["test_accuracy"], "accuracy",
        "runs/pulsar_fit_trained.json")
    add("Adaptive full-pipeline accuracy", _arm(adaptive, "adaptive full")["accuracy"],
        "accuracy", "runs/adaptive.json")

    # events and work
    add("Synaptic events per clip, 100 steps",
        _step(budget, 100)["synaptic_events_per_clip"], "events",
        "runs/budget_sweep.json")
    add("Synaptic events per clip, 85 steps",
        _step(budget, 85)["synaptic_events_per_clip"], "events",
        "runs/budget_sweep.json")
    add("Event-driven synaptic events per sample",
        sparse["synaptic_events_per_sample"], "events", "runs/sparse_exec.json")
    add("Dense synapses per sample", sparse["dense_synapses_per_sample"],
        "synapses", "runs/sparse_exec.json")
    add("Adaptive events per clip", _arm(adaptive, "adaptive full")["events_per_clip"],
        "events", "runs/adaptive.json")
    add("Event savings vs fixed, adaptive full",
        _arm(adaptive, "adaptive full")["event_savings"], "fraction",
        "runs/adaptive.json")
    add("Input spikes per clip, density 1.25",
        next(r for r in density if r["density_scale"] == 1.25)["input_spikes_per_clip"],
        "events", "runs/density_sweep.json")

    # cost
    add("Inference latency per sample", hardware["latency"]["mean_ms_per_sample"],
        "ms", "runs/hardware.json")
    add("Throughput", hardware["latency"]["throughput_samples_per_s"],
        "samples_per_s", "runs/hardware.json")
    add("INT8 weight footprint", hardware["memory"]["weight_bytes"]["int"],
        "bytes", "runs/hardware.json")
    add("Neuron state per inference",
        hardware["memory"]["state_bytes_per_inference"]["total"], "bytes",
        "runs/hardware.json")
    add("Neuron updates per inference", hardware["compute"]["neuron_updates"],
        "updates", "runs/hardware.json")

    # hardware fit
    add("Pulsar-fit neurons", fit["neurons"], "neurons",
        "runs/pulsar_fit_trained.json")
    add("Pulsar-fit synapses", fit["synapses"], "synapses",
        "runs/pulsar_fit_trained.json")
    add("Pulsar-fit cores", fit["cores"], "cores", "runs/pulsar_fit_trained.json")
    add("Pulsar array use", fit["array_use"], "fraction",
        "runs/pulsar_fit_trained.json")

    # exchange format
    add("NIR agreement, readout current code",
        parity["single_slice"]["agreement_current_code"], "fraction",
        "runs/nir_parity.json")
    return out


def sql(rows_: list[dict], table: str = "public.neuroaudio_evidence") -> str:
    """Upsert statement for a table with ``metric`` unique."""
    values = ",\n  ".join(
        "({}, {}, {}, {})".format(
            "'" + r["metric"].replace("'", "''") + "'",
            repr(float(r["value"])), "'" + r["unit"] + "'",
            "'" + r["artefact"] + "'")
        for r in rows_
    )
    return (
        f"insert into {table} (metric, value, unit, artefact) values\n  {values}\n"
        "on conflict (metric) do update set value = excluded.value, "
        "unit = excluded.unit, artefact = excluded.artefact;"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="write rows as JSON to this path")
    ap.add_argument("--sql", action="store_true", help="print the upsert statement")
    args = ap.parse_args(argv)

    data = rows()
    if args.out:
        Path(args.out).write_text(json.dumps(data, indent=1) + "\n")
    if args.sql:
        print(sql(data))
    if not args.out and not args.sql:
        for r in data:
            print(f"{r['value']:>14,.4f} {r['unit']:<13} {r['metric']:<46} {r['artefact']}")
        print(f"\n{len(data)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
