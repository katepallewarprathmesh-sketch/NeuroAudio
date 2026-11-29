"""Sparse-execution report in the same shape as the hardware report.

    python tools/sparse_report.py --data ../data/esc50 --out runs/sparse_exec.json \
        --checkpoints runs/folds_mc/snn_fold5 runs/folds_mc_qat/snn_fold5

Merges the dense-vs-sparse comparison (parity, work, latency, break-even) with the
sparsity the network actually produces after training with an activity penalty.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.set_num_threads(2)

from neuroaudio._core.data.dataset import ESC50  # noqa: E402
from neuroaudio._core.deploy.sparse_exec import SparseEngine, compare_execution, dense_forward  # noqa: E402


def _spikes(clf, data: Path, samples: int, fold: int = 5):
    from neuroaudio._core.audio.features import build_extractor
    from neuroaudio._core.audio.preprocessing import PreprocessConfig, preprocess

    ds = ESC50(data, validate=False)
    clips = list(ds.split(test_fold=fold, val_fold=4, seed=0).test)[:samples]
    extractor = build_extractor(clf.feature_config)
    cfg = clf.preprocess_config
    pre_cfg = cfg if isinstance(cfg, PreprocessConfig) else PreprocessConfig(**cfg)
    feats = np.stack([extractor.extract_waveform(preprocess(c.path, config=pre_cfg)) for c in clips])
    return torch.from_numpy(clf.encoder.encode(feats).astype(np.float32)), \
        np.array([c.target for c in clips], dtype=np.int64)


def _batch_latency(model, spikes, repeats: int) -> dict:
    """Whole-batch latency: what happens when the loop overhead is amortised."""
    import time as _t

    engine = SparseEngine(model)
    dense_forward(model, spikes)
    engine.forward(spikes)
    t0 = _t.perf_counter()
    for _ in range(repeats):
        dense_forward(model, spikes)
    dense_ms = (_t.perf_counter() - t0) / repeats * 1000
    t0 = _t.perf_counter()
    for _ in range(repeats):
        engine.forward(spikes)
    sparse_ms = (_t.perf_counter() - t0) / repeats * 1000
    return {
        "samples": int(len(spikes)),
        "dense_ms": round(dense_ms, 2),
        "event_driven_ms": round(sparse_ms, 2),
        "speedup": round(dense_ms / max(sparse_ms, 1e-9), 3),
        "note": "batch-level, loop overhead amortised; per-sample execution is in latency_ms",
    }


def measure(checkpoint: str, data: Path, samples: int, repeats: int) -> dict:
    from neuroaudio.api import AudioClassifier

    clf = AudioClassifier.load(checkpoint)
    spikes, labels = _spikes(clf, data, samples)
    doc = compare_execution(clf.model, spikes, labels=labels, repeats=repeats)
    doc["batch_latency_ms"] = _batch_latency(clf.model, spikes, repeats)
    doc["checkpoint"] = checkpoint
    doc["encoder"] = (clf.encoder_config or {}).get("encoder")
    doc["firing_rate"] = round(1.0 - doc["work"]["active_fraction"], 4)
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="runs/sparse_exec.json")
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args(argv)

    runs = [measure(c, Path(args.data), args.samples, args.repeats) for c in args.checkpoints]
    dense = [r for r in runs if r["encoder"] == "multichannel"] or runs
    ref = dense[0]
    doc = {
        "protocol": {"dataset": "ESC-50 fold 5", "samples": args.samples, "repeats": args.repeats,
                     "host": "CPU only, 2 threads", "engine": "event-driven accumulate, union mode"},
        "reference": ref,
        "runs": runs,
        "findings": [
            f"Event-driven execution reproduces the dense reference to float32 round-off "
            f"(max |dlogit| {ref['parity']['max_abs_logit_diff']:.2e}) while performing "
            f"{1 - ref['work']['savings_vs_dense']:.1%} of the dense synapse count.",
            f"The network's spike activity is {1 - ref['work']['active_fraction']:.1%} silent per "
            f"sample, so the work saving is real but modest; the ceiling is set by activity, which "
            f"is why an activity penalty is part of the plan.",
            f"On a CPU, executed one sample at a time (the way a single-core event fabric runs), "
            f"the event-driven path costs {ref['latency_ms']['event_driven']:.0f} ms per "
            f"{ref['samples']}-sample batch against {ref['latency_ms']['pytorch_dense_model']:.0f} ms "
            f"for dense BLAS: at this activity level the win is a hardware-mapping argument "
            f"(synaptic events actually performed, and the energy they imply), not a host-latency one.",
            f"Amortising the loop over a batch recovers "
            f"{ref['batch_latency_ms']['speedup']:.2f}x of the dense throughput, which bounds how much "
            f"of the gap is Python overhead rather than arithmetic.",
        ],
        "rules": {
            "dense bounds": "synapses = sum(in_features * out_features) per sample per timestep",
            "event count": "one event per presynaptic spike crossing a connection",
            "no estimation": "every number above is measured on this machine, never extrapolated to silicon",
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, separators=(",", ":"), default=float))
    for r in runs:
        print(f"{r['checkpoint']}: events/sample {r['work']['synaptic_events_per_sample']:,.0f} "
              f"({r['work']['savings_vs_dense']:.1%} saved), parity {r['parity']['agreement_with_dense']:.2f}, "
              f"latency {r['latency_ms']['event_driven']:.0f} ms")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
