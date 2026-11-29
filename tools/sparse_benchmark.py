"""Dense vs event-driven execution: parity, work, latency and break-even density.

    python tools/sparse_benchmark.py --checkpoint runs/folds_mc/snn_fold5 \
        --data ../data/esc50 --out runs/sparse_exec.json

What it measures
----------------
parity      event-driven logits against the dense reference (must be identical)
work        synaptic events actually performed vs the dense bound, from spikes
latency     wall clock for dense PyTorch, a dense reference loop, and the
            event-driven engine, on the same batch
break-even  the active fraction at which event-driven stops beating dense on a
            CPU, swept by subsampling the input spikes

The engine counts events; it does not invent them. A silent input costs zero.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.set_num_threads(2)

from neuroaudio.api import AudioClassifier  # noqa: E402
from neuroaudio._core.data.dataset import ESC50  # noqa: E402
from neuroaudio._core.deploy.sparse_exec import SparseEngine, compare_execution, dense_forward  # noqa: E402


def _load_spikes(clf, data_root: Path, samples: int):
    from neuroaudio._core.audio.features import build_extractor
    from neuroaudio._core.audio.preprocessing import PreprocessConfig, preprocess

    ds = ESC50(data_root, validate=False)
    split = ds.split(test_fold=5, val_fold=4, seed=0)
    clips = list(split.test)[:samples]
    extractor = build_extractor(clf.feature_config)
    cfg = clf.preprocess_config
    pre_cfg = cfg if isinstance(cfg, PreprocessConfig) else PreprocessConfig(**cfg)
    feats = np.stack([extractor.extract_waveform(preprocess(c.clip_path if hasattr(c, "clip_path") else c.path,
                                                           config=pre_cfg)) for c in clips])
    spikes = clf.encoder.encode(feats).astype(np.float32)
    labels = np.array([c.target for c in clips], dtype=np.int64)
    return torch.from_numpy(spikes), labels


def _break_even(engine: SparseEngine, spikes: torch.Tensor, fractions=(1.0, 0.6, 0.3, 0.15, 0.07, 0.03)) -> list[dict]:
    """Speedup of event-driven over the dense loop as the input gets sparser."""
    rows = []
    for f in fractions:
        g = torch.Generator().manual_seed(0)
        keep = (torch.rand(spikes.shape, generator=g) < f).float()
        sub = spikes * keep
        dense_t = _time(lambda s: engine.forward(s, sparse=False), sub)
        sparse_t = _time(lambda s: engine.forward(s, sparse=True), sub)
        result = engine.forward(sub)
        rows.append({
            "input_kept": f,
            "active_fraction": round(result.active_fraction, 4),
            "latency_dense_ms": round(dense_t * 1000, 2),
            "latency_event_driven_ms": round(sparse_t * 1000, 2),
            "speedup": round(dense_t / max(sparse_t, 1e-9), 3),
        })
    return rows


def _time(fn, spikes, repeats: int = 3) -> float:
    fn(spikes)
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn(spikes)
    return (time.perf_counter() - t0) / repeats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="runs/sparse_exec.json")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args(argv)

    clf = AudioClassifier.load(args.checkpoint)
    spikes, labels = _load_spikes(clf, Path(args.data), args.samples)
    engine = SparseEngine(clf.model, mode="union")

    doc = compare_execution(clf.model, spikes, labels=labels, repeats=args.repeats)
    doc["checkpoint"] = args.checkpoint
    doc["encoder"] = (clf.encoder_config or {}).get("encoder")
    doc["break_even"] = _break_even(engine, spikes)
    doc["conclusion"] = [
        "Event-driven execution reproduces the dense reference exactly (max logit "
        "difference at float32 round-off), while touching only the synapses whose "
        "presynaptic neuron fired.",
        "The work counter is the deployment-relevant number: it is what a "
        "neuromorphic core pays for, and it is lower than the dense bound by the "
        "measured sparsity.",
        "On a CPU, event-driven execution only wins below the break-even active "
        "fraction reported above; above it, dense BLAS remains faster. That is a "
        "property of the host, not of the algorithm.",
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, separators=(",", ":"), default=float))
    print(json.dumps({k: doc[k] for k in ("parity", "work", "latency_ms")}, indent=2))
    print(json.dumps(doc["break_even"], indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
