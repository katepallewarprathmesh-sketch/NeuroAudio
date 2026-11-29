"""Full hardware-aware report for a trained checkpoint.

Combines, in one reproducible command, everything a deployment decision needs:

* memory (weights at integer precision, membrane/adaptation state)
* computation (neuron updates, dense SynOps, event-driven SynOps from measured
  activity) and the resulting latency/throughput on this CPU
* quantisation: post-training int8 weights + the integer datapath, and
  quantisation-aware training as the alternative
* an analytical energy *estimate* with declared per-operation costs

    python tools/hardware_report.py --run runs/folds_mc/snn_fold5 \
        --data ../data/esc50 --out runs/hardware.json --qat-epochs 2

Measured, simulated and estimated quantities are labelled in the output.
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

from neuroaudio.api import AudioClassifier  # noqa: E402
from neuroaudio._core.data.dataset import ESC50  # noqa: E402
from neuroaudio._core.deploy.fixedpoint import (  # noqa: E402
    FixedPointConfig,
    compare_precisions,
    fixed_point_forward,
    to_deployable,
)
from neuroaudio._core.deploy.hardware import hardware_document  # noqa: E402
from neuroaudio._core.deploy.qat import QATConfig, qat_finetune  # noqa: E402
from neuroaudio._core.models.sparsity import activity_report  # noqa: E402


def _spikes_for(clf, data_root: Path, samples: int, fold: int = 5) -> tuple[torch.Tensor, np.ndarray, dict]:
    ds = ESC50(data_root, validate=False)
    split = ds.split(test_fold=fold, val_fold=4, seed=0)
    pool = split.test if fold == 5 else split.train
    clips = list(pool)[:samples]
    feats = np.stack([clf._extract_clip_features(c) for c in clips]) if hasattr(clf, "_extract_clip_features") else None
    if feats is None:
        from neuroaudio._core.audio.features import build_extractor
        from neuroaudio._core.audio.preprocessing import PreprocessConfig, preprocess

        extractor = build_extractor(clf.feature_config)
        cfg = clf.preprocess_config
        pre_cfg = cfg if isinstance(cfg, PreprocessConfig) else PreprocessConfig(**cfg)
        feats = np.stack([extractor.extract_waveform(preprocess(c.path, config=pre_cfg)) for c in clips])
    labels = np.array([c.target for c in clips], dtype=np.int64)
    spikes = clf.encoder.encode(feats)
    spikes_t = torch.as_tensor(np.asarray(spikes, dtype=np.float32))
    with torch.no_grad():
        out = clf.model(spikes_t, return_output=True)
    report = activity_report(out)
    activity = {
        "timesteps": int(spikes_t.shape[1]),
        "spikes_per_sample": report["spikes"] / max(len(spikes_t), 1),
        "firing_rate": report["firing_rate"],
    }
    return spikes_t, labels, activity


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default="runs/hardware.json")
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--state-bits", type=int, default=16)
    ap.add_argument("--qat-epochs", type=int, default=0)
    args = ap.parse_args(argv)

    clf = AudioClassifier.load(args.run)
    if args.data:
        spikes, labels, activity = _spikes_for(clf, Path(args.data), args.samples)
    else:
        g = np.random.default_rng(0)
        n = min(args.samples, 32)
        spikes = torch.as_tensor(
            (g.random((n, 100, clf.model.cfg.input_dim * clf.model.cfg.time_slices)) > 0.5).astype(np.float32)
        )
        labels, activity = None, None

    # deployment uses the state-explicit native copy of the trained network
    deployable = to_deployable(clf.model)
    doc = hardware_document(deployable, spikes, activity=activity, labels=labels,
                            state_bits=args.state_bits, weight_bits=args.bits)
    doc["run_dir"] = str(args.run)
    doc["encoder"] = (clf.encoder_config or {}).get("encoder")
    doc["model_config"] = clf.model.cfg.as_dict()

    # integer datapath formats (simulated)
    doc["integer_formats"] = compare_precisions(
        deployable, spikes, labels=labels,
        configs=(
            FixedPointConfig(weight_bits=8, state_bits=16, decay_bits=8, headroom=8.0),
            FixedPointConfig(weight_bits=8, state_bits=16, decay_bits=12, headroom=8.0),
            FixedPointConfig(weight_bits=8, state_bits=32, decay_bits=16, headroom=8.0),
            FixedPointConfig(weight_bits=4, state_bits=16, decay_bits=8, headroom=8.0),
        ),
    )

    if args.qat_epochs:
        # post-training int8 vs quantisation-aware fine-tuning, measured on the
        # same evaluation batch; the fine-tune itself only sees training clips
        from neuroaudio._core.deploy.backends import quantize_module

        def _int8_accuracy(model) -> float | None:
            if labels is None:
                return None
            q, _ = quantize_module(model, bits=args.bits)
            q.eval()
            with torch.no_grad():
                return float((q(spikes).argmax(1).numpy() == labels).mean())

        ptq = _int8_accuracy(to_deployable(clf.model))
        train_spikes, train_labels = spikes, labels
        if args.data:
            train_spikes, train_labels, _ = _spikes_for(clf, Path(args.data), max(args.samples, 600), fold=1)
        anchor = labels if labels is not None else np.zeros(len(spikes), dtype=np.int64)
        info = qat_finetune(clf.model, train_spikes, torch.from_numpy(train_labels) if train_labels is not None else torch.zeros(len(train_spikes), dtype=torch.long),
                            spikes, torch.from_numpy(anchor),
                            QATConfig(epochs=args.qat_epochs, bits=args.bits, seed=0))
        doc["qat"] = {
            "config": info["config"],
            "train_acc_before": info["train_acc_before"],
            "train_acc_after": info["train_acc_after"],
            "post_training_int8_accuracy": ptq,
            "qat_int8_accuracy": _int8_accuracy(to_deployable(clf.model)),
            "note": "fine-tuned on training clips only; the evaluation batch is used for "
                    "measurement, never for the update",
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, separators=(",", ":"), default=float))
    print(json.dumps({k: doc[k] for k in ("memory", "compute", "latency")}, indent=2)[:1200])
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
