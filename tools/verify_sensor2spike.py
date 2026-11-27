"""Verify the Sensor2Spike adapter (spec: "Integrate existing Sensor2Spike functionality").

Runs every Sensor2Spike sub-encoder through the neuroaudio interface, checks
fit -> encode -> get_state -> from_state round-trips, and records spike
statistics next to the native encoders so the two families are comparable.

    python tools/verify_sensor2spike.py --data /home/user/data/esc50
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuroaudio._core.audio.features import build_extractor  # noqa: E402
from neuroaudio._core.encoding.encoders import (  # noqa: E402
    build_encoder,
    encoder_from_state,
    spike_statistics,
)

S2S_SUB_ENCODERS = ["rate", "latency", "population", "delta", "threshold"]
NATIVE = ["rate", "latency", "population", "delta", "threshold"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="/home/user/data/esc50")
    ap.add_argument("--clips", type=int, default=6)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--out", default="runs/sensor2spike.json")
    args = ap.parse_args(argv)

    root = Path(args.data)
    wavs = sorted((root / "audio").glob("*.wav"))[: args.clips]
    ex = build_extractor({"kind": "logmel", "n_mels": 64})
    feats = np.stack([ex.extract_file(w) for w in wavs]).astype(np.float32)
    print(f"{len(wavs)} clips, features {feats.shape}")

    rows: dict[str, dict] = {}
    try:
        import sensor2spike  # noqa: F401
        installed = True
    except Exception:  # noqa: BLE001
        installed = False
    print(f"sensor2spike installed: {installed}")

    for family in ("native", "sensor2spike"):
        if family == "sensor2spike" and not installed:
            continue
        for name in NATIVE if family == "native" else S2S_SUB_ENCODERS:
            cfg = {"encoder": name if family == "native" else "sensor2spike", "steps": args.steps}
            if family == "sensor2spike":
                cfg["encoder_name"] = name
            cfg["neurons_per_channel"] = 8
            try:
                enc = build_encoder(cfg).fit(feats)
                spikes = enc.encode(feats)
                restored = encoder_from_state(enc.get_state())
                same = bool(np.array_equal(spikes, restored.encode(feats)))
                stats = spike_statistics(spikes)
                rows[f"{family}:{name}"] = {
                    "shape": list(spikes.shape),
                    "neurons": int(enc.num_neurons),
                    "roundtrip_ok": same,
                    "total_spikes": stats["total_spikes"],
                    "mean_spikes_per_sample": stats["mean_spikes_per_sample"],
                    "density": stats["density"],
                    "firing_rate": stats["firing_rate"],
                }
                print(f"  {family:12s} {name:10s} {spikes.shape} roundtrip={same} "
                      f"spikes/sample={stats['mean_spikes_per_sample']:.0f}")
            except Exception as exc:  # noqa: BLE001
                rows[f"{family}:{name}"] = {"error": repr(exc)}
                print(f"  {family:12s} {name:10s} FAILED: {exc}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sensor2spike_installed": installed,
        "clips": [w.name for w in wavs],
        "feature_config": {"kind": "logmel", "n_mels": 64},
        "steps": args.steps,
        "encoders": rows,
        "note": "Sensor2Spike is a third-party NumPy sensor-to-spike library "
                "(github.com/katepallewarprathmesh-sketch/sensor2spike), not an Innatera product; "
                "it is used here through neuroaudio's stable encoder interface.",
    }
    out.write_text(json.dumps(payload, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
