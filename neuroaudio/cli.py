"""Command-line interface (console script ``neuroaudio``).

    neuroaudio train --arch snn --encoder latency --epochs 50 --data data/esc50
    neuroaudio evaluate runs/snn_latency_20250101-120000 --data data/esc50
    neuroaudio predict runs/ann_logmel sample.wav --top-k 5
    neuroaudio stream runs/snn_rate clip.wav --window 2.0 --overlap 0.5
    neuroaudio encoders
    neuroaudio info runs/snn_rate

Every subcommand supports ``--json`` for machine-readable output so the CLI can
be scripted in experiment pipelines.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

__all__ = ["main", "build_parser"]


def _print(payload: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, default=float))
    elif isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(value, dict):
                print(f"{key}:")
                for k, v in value.items():
                    print(f"  {k}: {v}")
            else:
                print(f"{key}: {value}")
    else:
        print(payload)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="neuroaudio", description="Event-driven audio classification (ANN vs SNN).")
    p.add_argument("--version", action="version", version="neuroaudio 0.6.0")
    sub = p.add_subparsers(dest="command", required=True)

    # ---------------------------------------------------------------- train
    t = sub.add_parser("train", help="train an ANN or SNN on ESC-50")
    t.add_argument("--arch", choices=["ann", "snn"], default="snn")
    t.add_argument("--encoder", default="latency",
                   help="rate | latency | population | delta | threshold | sensor2spike")
    t.add_argument("--feature", choices=["logmel", "mfcc"], default="logmel")
    t.add_argument("--transform", default="none",
                   help="SNN feature front-end: none | onset | contrast | smooth | onset_contrast")
    t.add_argument("--data", default="data/esc50", help="ESC-50 checkout root")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch-size", type=int, default=64)
    t.add_argument("--lr", type=float, default=None, help="default: 1e-3 (ANN), 3e-3 (SNN)")
    t.add_argument("--hidden", default="256,128", help="comma-separated hidden widths")
    t.add_argument("--steps", type=int, default=100, help="encoder time steps")
    t.add_argument("--time-slices", type=int, default=4)
    t.add_argument("--neuron", choices=["lif", "adaptive"], default="lif",
                   help="LIF or adaptive LIF (extra threshold-adaptation state)")
    t.add_argument("--recurrent", type=float, default=0.0,
                   help="gain of the recurrent hidden-state synapse (0 = feed-forward)")
    t.add_argument("--synapse-sparsity", type=float, default=0.0,
                   help="fraction of hidden synapses pruned to zero")
    t.add_argument("--temporal-pooling", choices=["mean", "last"], default="mean")
    t.add_argument("--neurons-per-channel", type=int, default=8)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--run-dir", default=None)
    t.add_argument("--cache-dir", default="cache")
    t.add_argument("--no-calibrate", action="store_true", help="skip SNN activity calibration")
    t.add_argument("--sparsity-penalty", type=float, default=0.0,
                   help="L1 spike-activity penalty (0 disables shaping)")
    t.add_argument("--sparsity-target-rate", type=float, default=0.05,
                   help="target hidden firing rate used by the sparsity report")
    t.add_argument("--quiet", action="store_true")
    t.add_argument("--json", action="store_true")

    # ------------------------------------------------------------- evaluate
    e = sub.add_parser("evaluate", help="evaluate a saved run")
    e.add_argument("run_dir")
    e.add_argument("--data", default=None, help="ESC-50 root (needed if not cached)")
    e.add_argument("--split", default="test", choices=["train", "val", "test"])
    e.add_argument("--all-splits", action="store_true")
    e.add_argument("--json", action="store_true")

    # -------------------------------------------------------------- predict
    pr = sub.add_parser("predict", help="classify one audio file")
    pr.add_argument("run_dir")
    pr.add_argument("files", nargs="+")
    pr.add_argument("--top-k", type=int, default=3)
    pr.add_argument("--json", action="store_true")

    # --------------------------------------------------------------- stream
    s = sub.add_parser("stream", help="windowed (streaming-simulated) inference")
    s.add_argument("run_dir")
    s.add_argument("file")
    s.add_argument("--window", type=float, default=None, help="window size in seconds")
    s.add_argument("--overlap", type=float, default=0.5)
    s.add_argument("--json", action="store_true")

    # ------------------------------------------------------------- deploy
    dp = sub.add_parser("deploy", help="run the spiking stage on a device and verify parity")
    dp.add_argument("run_dir")
    dp.add_argument("file", nargs="?", help="optional audio file to classify on the device")
    dp.add_argument("--device", default="host", help="host (default) or a registered device")
    dp.add_argument("--data", default=None, help="dataset root; enables parity on real clips")
    dp.add_argument("--json", action="store_true")

    ex = sub.add_parser("export-deployment", help="write device-ready artefacts for a run")
    ex.add_argument("run_dir")
    ex.add_argument("--out", required=True)
    ex.add_argument("--bits", type=int, default=8)
    ex.add_argument("--device", default="host")
    ex.add_argument("--json", action="store_true")

    # ------------------------------------------------------------- misc
    sub.add_parser("encoders", help="list available spike encoders")
    sub.add_parser("transforms", help="list available feature front-ends")
    sub.add_parser("devices", help="list registered deployment devices")
    info = sub.add_parser("info", help="show a run's configuration and metrics")
    info.add_argument("run_dir")
    info.add_argument("--json", action="store_true")
    hw = sub.add_parser(
        "hardware", help="hardware-oriented report: memory, SynOps, latency, energy estimate"
    )
    hw.add_argument("run_dir")
    hw.add_argument("--data", default=None, help="ESC-50 root (needed to encode real clips)")
    hw.add_argument("--samples", type=int, default=128)
    hw.add_argument("--bits", type=int, default=8, help="integer weight precision")
    hw.add_argument("--state-bits", type=int, default=16)
    hw.add_argument("--headroom", type=float, default=8.0,
                    help="state range as a multiple of the firing threshold")
    hw.add_argument("--out", default=None, help="write the report as JSON")
    hw.add_argument("--json", action="store_true")
    se = sub.add_parser(
        "sparse", help="dense vs event-driven execution: parity, synaptic events, latency"
    )
    se.add_argument("run_dir")
    se.add_argument("--data", default=None, help="ESC-50 root (needed to encode real clips)")
    se.add_argument("--samples", type=int, default=64)
    se.add_argument("--mode", default="auto", choices=["auto", "gather", "union"],
                    help="accumulation strategy for the event-driven engine")
    se.add_argument("--out", default=None, help="write the report as JSON")
    se.add_argument("--json", action="store_true")
    se.add_argument("--break-even", action="store_true",
                    help="also sweep input density to find where dense wins")
    ad = sub.add_parser(
        "adaptive", help="adaptive event-budget inference: decide how much compute to spend"
    )
    ad.add_argument("run_dir")
    ad.add_argument("--audio", default=None, help="one audio file to classify adaptively")
    ad.add_argument("--data", default=None, help="ESC-50 root for a held-out comparison")
    ad.add_argument("--samples", type=int, default=200)
    ad.add_argument("--budget-steps", default="40,85", help="min,max simulation steps")
    ad.add_argument("--calibrate", nargs=2, default=None, metavar=("BUDGET", "DENSITY"),
                    help="operating point from measured sweeps "
                         "(runs/budget_sweep.json runs/density_sweep.json)")
    ad.add_argument("--json", action="store_true")

    return p


def _hidden(spec: str) -> tuple[int, ...]:
    return tuple(int(v) for v in spec.split(",") if v.strip())



def _hardware_batch(clf, data_root: str | None, samples: int):
    """Encoded spikes + labels for the hardware report (real clips when possible)."""
    import numpy as np
    import torch

    if data_root:
        from ._core.data.dataset import ESC50

        ds = ESC50(Path(data_root), validate=False)
        split = ds.split(test_fold=5, val_fold=4, seed=0)
        clips = list(split.test)[:samples]
        feats = np.stack([clf._features_or_extract(c) if hasattr(clf, "_features_or_extract")
                          else _extract_features(clf, c) for c in clips])
        labels = np.array([c.target for c in clips], dtype=np.int64)
    else:
        g = np.random.default_rng(0)
        feats = g.normal(size=(min(samples, 32), clf.feature_config["n_mels"], 216)).astype(np.float32)
        labels = None
    spikes = clf.encoder.encode(feats) if clf.encoder is not None else feats
    return torch.as_tensor(np.asarray(spikes, dtype=np.float32)), labels


def _extract_features(clf, clip):
    """One clip -> features, through the same config objects the model was trained with."""
    from ._core.audio.features import build_extractor
    from ._core.audio.preprocessing import PreprocessConfig, preprocess

    extractor = build_extractor(clf.feature_config)
    cfg = clf.preprocess_config
    pre_cfg = cfg if isinstance(cfg, PreprocessConfig) else PreprocessConfig(**cfg)
    wave = preprocess(clip.path, config=pre_cfg)
    return extractor.extract_waveform(wave)


def _activity_from(clf, spikes):
    """Measured hidden spike activity for the given batch."""
    from ._core.models.sparsity import activity_report

    with __import__("torch").no_grad():
        out = clf.model(spikes, return_output=True)
    report = activity_report(out)
    return {
        "timesteps": int(spikes.shape[1]),
        "spikes_per_sample": report["spikes"] / max(spikes.shape[0], 1),
        "firing_rate": report["firing_rate"],
    }

def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "train":
        from .api import AudioClassifier

        lr = args.lr if args.lr is not None else (1e-3 if args.arch == "ann" else 3e-3)
        clf = AudioClassifier(
            architecture=args.arch,
            encoder=args.encoder,
            feature=args.feature,
            transform=args.transform,
            hidden=_hidden(args.hidden),
            steps=args.steps,
            time_slices=args.time_slices,
            neuron=args.neuron,
            recurrent=args.recurrent,
            synapse_sparsity=args.synapse_sparsity,
            temporal_pooling=args.temporal_pooling,
            neurons_per_channel=args.neurons_per_channel,
            seed=args.seed,
            run_dir=args.run_dir,
            cache_dir=args.cache_dir,
        )
        clf.train(
            dataset="esc50",
            data_root=args.data,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=lr,
            calibrate_activity=not args.no_calibrate,
            sparsity_penalty=args.sparsity_penalty,
            sparsity_target_rate=args.sparsity_target_rate,
            verbose=not args.quiet and not args.json,
        )
        result = clf.evaluate(split="test", plots=True, verbose=not args.quiet and not args.json)
        payload = {
            "run_dir": str(clf.run_dir),
            "architecture": clf.architecture,
            "encoder": (clf.encoder_config or {}).get("encoder"),
            "parameters": clf.info()["parameters"],
            "test": result.summary(),
        }
        _print(payload, args.json)
        return 0

    if args.command == "evaluate":
        from .api import AudioClassifier

        clf = AudioClassifier.load(args.run_dir)
        splits = ["train", "val", "test"] if args.all_splits else [args.split]
        out = {}
        for split in splits:
            res = clf.evaluate(split=split, dataset="esc50" if args.data else None,
                               data_root=args.data, plots=True)
            out[split] = res.summary()
        _print(out, args.json)
        return 0

    if args.command == "predict":
        from .api import AudioClassifier

        clf = AudioClassifier.load(args.run_dir)
        rows = []
        for path in args.files:
            pred = clf.predict(path)
            rows.append(
                {
                    "file": str(path),
                    "label": pred.label,
                    "confidence": round(pred.confidence, 4),
                    "top_k": [[name, round(prob, 4)] for name, prob in pred.top_k(args.top_k, clf.classes)],
                    "latency_ms": round(pred.latency_ms, 2),
                    "spike_metrics": {k: round(float(v), 4) for k, v in pred.spike_metrics.items()},
                }
            )
        _print(rows if args.json else rows[0] if len(rows) == 1 else rows, args.json or len(rows) == 1)
        return 0

    if args.command == "stream":
        from .api import AudioClassifier

        clf = AudioClassifier.load(args.run_dir)
        result = clf.stream(args.file, window_s=args.window, overlap=args.overlap)
        label, share = result.consensus()
        payload = {
            "file": args.file,
            "consensus": label,
            "vote_share": round(share, 4),
            **result.summary(),
            "windows": [
                {
                    "start_s": round(w.start_s, 2),
                    "end_s": round(w.end_s, 2),
                    "label": w.label,
                    "confidence": round(w.confidence, 4),
                    "latency_ms": round(w.latency_ms, 2),
                }
                for w in result.windows
            ],
        }
        _print(payload, args.json)
        return 0

    if args.command == "deploy":
        from ._core.deploy import list_devices
        from .api import AudioClassifier

        clf = AudioClassifier.load(args.run_dir)
        dep = clf.deploy(device=args.device)
        payload: dict = {"run": args.run_dir, "devices": list_devices(), "device": args.device}
        if args.data:
            clf.evaluate(split="val", dataset="esc50", data_root=args.data, plots=False)
        feats = clf._features["val"].features if "val" in clf._features else None
        if feats is not None:
            payload["parity_input"] = "val split"
            payload["parity"] = dep.verify(feats[:64]).as_dict()
        else:
            # no dataset at hand: verify numerics on a synthetic spike train of the
            # model's own input shape (device equivalence only, not accuracy)
            import numpy as _np

            cols = int(clf.feature_config.get("n_mels", 64))
            frames = 216
            probe = _np.random.default_rng(0).standard_normal((16, cols, frames)).astype("float32")
            payload["parity_input"] = "synthetic spike train"
            payload["parity"] = dep.verify(probe).as_dict()
        if args.file:
            label, confidence = dep.predict_file(args.file)
            payload["prediction"] = {"file": args.file, "label": label,
                                     "confidence": round(confidence, 4)}
        _print(payload, args.json)
        return 0

    if args.command == "export-deployment":
        from .api import AudioClassifier

        clf = AudioClassifier.load(args.run_dir)
        payload = clf.export_deployment(args.out, bits=args.bits, device=args.device)
        _print({"out": args.out, **payload}, args.json)
        return 0

    if args.command == "devices":
        from ._core.deploy import list_devices as _list_devices

        list_devices = _list_devices

        _print(list_devices(), True)
        return 0

    if args.command == "transforms":
        from ._core.encoding.transforms import list_transforms

        _print(list_transforms(), True)
        return 0

    if args.command == "encoders":
        from ._core.encoding.encoders import list_encoders

        _print(list_encoders(), args_json := True)
        return 0

    if args.command == "info":
        from .api import AudioClassifier

        clf = AudioClassifier.load(args.run_dir)
        manifest = json.loads((Path(args.run_dir) / "manifest.json").read_text())
        payload = {
            "run_dir": args.run_dir,
            "architecture": manifest.get("architecture"),
            "encoder": manifest.get("encoder_config"),
            "model_config": manifest.get("model_config"),
            "feature_config": manifest.get("feature_config"),
            "metrics": manifest.get("metrics"),
            "dataset": (manifest.get("extra") or {}).get("dataset"),
            "train_config": (manifest.get("extra") or {}).get("train_config"),
            "parameters": clf.info()["parameters"],
        }
        _print(payload, args.json)

    if args.command == "adaptive":
        from .adaptive import AdaptivePipeline, AdaptiveSenseConfig, calibrate_from_sweeps
        from .api import AudioClassifier

        clf = AudioClassifier.load(args.run_dir)
        if args.calibrate:
            cfg = calibrate_from_sweeps(args.calibrate[0], args.calibrate[1])
        else:
            lo, hi = (int(v) for v in args.budget_steps.split(","))
            cfg = AdaptiveSenseConfig(budget_steps=(lo, hi))
        pipe = AdaptivePipeline(clf, cfg)

        labels = None
        if args.audio:
            window = pipe.predict_file(args.audio)
            payload = {
                "config": cfg.as_dict(),
                "file": str(args.audio),
                "decision": window.as_dict(),
            }
            if args.json:
                print(json.dumps(payload, indent=2))
            else:
                d = window.decision
                print(f"file            : {args.audio}")
                print(f"prediction      : {window.label} ({window.confidence:.3f})")
                print(f"novelty         : {d.novelty:.3f} -> {d.reason}")
                print(f"steps spent     : {d.steps} of {cfg.budget_steps[1]}")
                print(f"synaptic events : {window.synaptic_events:,} "
                      f"(dense {window.dense_synapses:,}, {window.savings_vs_dense:.1%} saved)")
                print(f"latency         : {window.latency_ms:.2f} ms")
        elif args.data:
            from ._core.audio.features import build_extractor
            from ._core.audio.preprocessing import PreprocessConfig as _PC
            from ._core.audio.preprocessing import preprocess as _pre
            from ._core.data.dataset import ESC50 as _ESC50

            ds = _ESC50(Path(args.data), validate=False)
            clips = list(ds.split(test_fold=5, val_fold=4, seed=0).test)[: args.samples]
            extractor = build_extractor(clf.feature_config)
            pre_cfg = clf.preprocess_config
            pre_cfg = pre_cfg if isinstance(pre_cfg, _PC) else _PC(**pre_cfg)
            patches = [extractor.extract_waveform(_pre(c.path, config=pre_cfg)) for c in clips]
            labels = [c.target for c in clips]
            preds, events, dense = [], [], []
            for patch in patches:
                window = pipe.predict_features(patch)
                preds.append(clf.classes.index(window.label))
                events.append(window.synaptic_events)
                dense.append(window.dense_synapses)
        else:
            raise SystemExit("adaptive: pass --audio FILE or --data DATAROOT")
        if True:
            import numpy as _np

            acc = float((_np.asarray(preds) == _np.asarray(labels)).mean()) if labels is not None else None
            payload = {
                "config": cfg.as_dict(),
                "samples": len(preds),
                "accuracy": acc,
                "events_per_clip": int(_np.mean(events)),
                "dense_synapses_per_clip": int(_np.mean(dense)),
                "event_savings": float(1.0 - _np.mean(events) / max(_np.mean(dense), 1e-9)),
                "mean_steps": pipe.budget.mean_steps,
            }
            if args.json:
                print(json.dumps(payload, indent=2))
            else:
                print(f"adaptive config : steps {cfg.budget_steps[0]}-{cfg.budget_steps[1]}")
                print(f"accuracy        : {'n/a' if acc is None else f'{acc:.4f}'}")
                print(f"events / clip   : {payload['events_per_clip']:,} "
                      f"({payload['event_savings']:.1%} fewer than dense)")
                print(f"mean steps      : {payload['mean_steps']:.1f}")
        return 0

    if args.command == "sparse":
        from .api import AudioClassifier
        from ._core.deploy.sparse_exec import SparseEngine, compare_execution

        clf = AudioClassifier.load(args.run_dir)
        spikes, labels = _hardware_batch(clf, args.data, args.samples)
        doc = compare_execution(clf.model, spikes, labels=labels, repeats=3)
        doc["run_dir"] = str(args.run_dir)
        engine = SparseEngine(clf.model, mode=args.mode)
        if args.break_even:
            doc["break_even"] = engine.break_even(spikes)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(doc, indent=2))
        if args.json:
            print(json.dumps(doc, indent=2))
        else:
            work = doc["work"]
            par = doc["parity"]
            lat = doc["latency_ms"]
            print(f"parity            : {par['agreement_with_dense']:.3f} agreement, "
                  f"max |dlogit| {par['max_abs_logit_diff']:.2e}")
            print(f"dense synapses    : {work['dense_synapses_per_sample']:,.0f} / sample")
            print(f"synaptic events   : {work['synaptic_events_per_sample']:,.0f} / sample "
                  f"({work['savings_vs_dense']:.1%} fewer)")
            print(f"active fraction   : {work['active_fraction']:.3f}")
            print(f"latency           : dense {lat['pytorch_dense_model']:.1f} ms, "
                  f"event-driven {lat['event_driven']:.1f} ms "
                  f"({lat['speedup_vs_pytorch']:.2f}x)")
            if "break_even" in doc:
                for row in doc["break_even"]:
                    print(f"  density {row['active_fraction']:.3f} -> speedup {row['speedup']:.2f}x")

    if args.command == "hardware":
        from .api import AudioClassifier
        from ._core.deploy.hardware import hardware_document

        clf = AudioClassifier.load(args.run_dir)
        spikes, labels = _hardware_batch(clf, args.data, args.samples)
        activity = _activity_from(clf, spikes)
        doc = hardware_document(
            clf.model, spikes, activity=activity, labels=labels,
            state_bits=args.state_bits, weight_bits=args.bits, headroom=args.headroom,
        )
        doc["run_dir"] = str(args.run_dir)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(doc, indent=2))
        if args.json:
            print(json.dumps(doc, indent=2))
        else:
            lat = doc["latency"]
            mem = doc["memory"]
            syn = doc["compute"]
            print(f"parameters        : {mem['parameters']:,}")
            print(f"weights int{args.bits}     : {mem['weight_bytes']['int'] / 1024:.1f} KB "
                  f"(fp32 {mem['weight_bytes']['float32'] / 1024:.1f} KB)")
            print(f"membrane state    : {mem['state_bytes_per_inference']['membrane']:.0f} B / sample")
            print(f"neuron updates    : {syn['neuron_updates']:,}")
            print(f"dense SynOps      : {syn['dense_synaptic_operations']:,}")
            if "event_driven_synaptic_operations" in syn:
                print(f"event-driven      : {syn['event_driven_synaptic_operations']:,} "
                      f"({syn['savings_vs_dense']:.0%} below dense)")
            print(f"latency / sample  : {lat['mean_ms_per_sample']:.2f} ms "
                  f"({lat['throughput_samples_per_s']:.0f} samples/s)")
            print(f"energy            : {doc['energy']['event_driven_mj']:.4f} mJ "
                  f"[estimate, energy_is_estimate=true]")
            for row in doc["quantization"]["formats"]:
                acc = row.get("accuracy")
                line = (f"int{row['weight_bits']}/state{row['state_bits']}: "
                        f"agreement {row['agreement_with_float']:.3f}")
                if acc is not None:
                    line += f", accuracy {acc:.4f}"
                print(line)
        return 0
    return 0

    return 1  # pragma: no cover


if __name__ == "__main__":
    sys.exit(main())
