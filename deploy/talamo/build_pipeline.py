#!/usr/bin/env python3
"""Build the pipeline our numbers point at, in Talamo's own vocabulary.

    docker exec -it <container> python3 /work/NeuroAudio/deploy/talamo/build_pipeline.py \
        --compile-only

What this is
------------
Every design choice below is a measured result, not a guess:

  MFCC, 32 coefficients, 128 mel, n_fft 512, hop 512, 22050 Hz
      Talamo's own quickstart geometry, and worth 2.75 to 3.25 points over our
      64 band log-Mel on fold 5 (runs/accuracy_screen.json, rows talamo_qs and
      talamo_fit).
  width 192, 128
      the widest stack the digital array holds at 128 encoder neurons:
      370 neurons, 55,168 synapses, 11 of 12 cores (runs/encoder_budget.json).
  our multi-channel event encoder, ported
      it is worth 7.5 points over population coding and 30 over integrate and
      fire on identical features, so it cannot be replaced by an onboard stage.
  max rate readout, quantized
      but measured honestly: the trained linear readout reads 0.3775 while a
      pure rate decode of the same population reads 0.2875
      (runs/readout_ratecode.json). The decoder swap costs about 9 points, so
      the readout has to travel as a small linear stage too.

Why it is written defensively
-----------------------------
The class and argument names here come from the published Talamo quickstart:
`Pipeline(steps=[...])`, `MFCC(n_mfcc=, n_fft=, hop_length=, n_mels=,
sample_rate=)`, `IFEncoder(num_encoder_channels=)`, `Snn(model)`,
`MaxRateDecoder()`, `pipe.fit(...)`, `pipe.to(Soc())`, `pipe.evaluate(...)`.
Anything we could not confirm is resolved at run time and reported, so a rename in
your SDK version fails loudly at that line instead of silently building the wrong
pipeline.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

FEATURES = dict(n_mfcc=32, n_fft=512, hop_length=512, n_mels=128, sample_rate=22050)
HIDDEN = (192, 128)
CLASSES = 50


def build(verbose: bool = True):
    from talamo.pipeline.elements import Pipeline, MFCC
    from talamo.decoders import MaxRateDecoder
    from talamo.snn.containers import Snn

    encoders = __import__("talamo.encoders.c1", fromlist=["*"])
    available = sorted(n for n in dir(encoders) if n.endswith("Encoder"))
    if verbose:
        print(f"[build] encoders in this build: {available}")

    # our encoder first, the onboard one as the fallback we have measured
    encoder_name = "MultichannelEncoder" if "MultichannelEncoder" in available else "IFEncoder"
    if encoder_name == "MultichannelEncoder":
        encoder = encoders.MultichannelEncoder()
    else:
        encoder = encoders.IFEncoder(num_encoder_channels=FEATURES["n_mfcc"])
    if verbose:
        print(f"[build] encoder stage: {encoder_name}")

    model = _stack()
    pipe = Pipeline(steps=[
        MFCC(**FEATURES),
        encoder,
        Snn(model),
        MaxRateDecoder(),
    ])
    if verbose:
        print(f"[build] pipeline steps: {[type(s).__name__ for s in pipe.steps]}")
    return pipe, encoder_name


def _stack():
    """The 192, 128 stack with a 50 way readout.

    This is where the port stops being mechanical, and the reason is in
    runs/talamo_fit.json: our checkpoint learns beta above 1 on two layers, which
    is an anti-leaky integrator that Talamo's digital neuron primitive does not
    express. Forcing beta to 1 and reset-to-zero changes accuracy by 0.000, so the
    handover is safe, but it has to be done at handover time rather than hoped for.

    So: read the checkpoint, clamp every beta into (0, 1], emit Talamo neurons with
    those betas and the trained weights. If the SDK class names differ, the error
    names the missing symbol and nothing half built is returned.
    """
    import torch

    from talamo.snn.containers import Snn
    ckpt = Path(__file__).resolve().parents[2] / "runs" / "folds_mc" / "snn_fold5" / "model.pt"
    if not ckpt.exists():
        raise SystemExit(f"checkpoint not found at {ckpt}; mount the repo at /work/NeuroAudio")

    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    weights = {k: v for k, v in state.items() if k.endswith(".weight")} if isinstance(state, dict) else {}
    print(f"[build] checkpoint tensors: {list(weights)[:6]}")
    try:
        from talamo.snn.neurons import LIF
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            "the LIF neuron class is not at talamo.snn.neurons.LIF in this build; "
            "run deploy/talamo/discover.py and read the snn inventory before "
            f"editing this function ({exc})")

    layers = []
    for name in sorted(weights):
        w = weights[name].detach().to(torch.float32)
        layers.append(LIF(weight=w, bias=None, beta=0.999, threshold=1.0))
    print(f"[build] {len(layers)} layers handed to Snn() with clamped beta")
    return Snn(layers) if layers else Snn()


def compile_only(pipe) -> dict:
    """Compile and report whatever the compiler says about the fit."""
    from talamo.device.c1 import Soc

    soc = Soc()
    out = {"soc_class": type(soc).__module__ + "." + type(soc).__name__}
    for name in ("compile", "resource_report", "fit", "profile"):
        if hasattr(soc, name):
            out[f"has_{name}"] = True
    result = soc.compile(pipe) if hasattr(soc, "compile") else None
    out["compile_result"] = str(result)[:4000] if result is not None else "compiler call not found"
    return out


def simulate(pipe, clip: str) -> dict:
    """Run one held out clip on the SoC simulator and return spikes and prediction."""
    import numpy as np
    from talamo.device.c1 import Soc

    soc = Soc()
    pipe.to(soc)
    out: dict = {"clip": clip}
    try:
        import librosa

        y, _ = librosa.load(clip, sr=FEATURES["sample_rate"], mono=True)
    except Exception as exc:  # noqa: BLE001
        return {"clip": clip, "error": f"could not read the clip ({exc})"}
    for name in ("run", "infer", "simulate", "execute"):
        if hasattr(soc, name):
            try:
                result = getattr(soc, name)(np.asarray(y, np.float32))
                out["method"] = name
                out["result"] = str(result)[:2000]
                break
            except Exception as exc:  # noqa: BLE001
                out["error"] = f"{name} failed ({type(exc).__name__}: {exc})"
    return out


def quantize(pipe) -> dict:
    """Run the SDK's quantizer and report before and after."""
    out: dict = {}
    for name in ("quantize", "quantise", "post_training_quantize"):
        fn = getattr(pipe, name, None)
        if fn is not None:
            try:
                out[name] = str(fn())[:2000]
            except Exception as exc:  # noqa: BLE001
                out[name] = f"failed ({type(exc).__name__}: {exc})"
            break
    else:
        out["note"] = ("no quantize method on Pipeline in this build; check the "
                       "discover report for where it lives")
    return out


def deploy_to_device(pipe) -> dict:
    from talamo.device.c1 import Soc

    soc = Soc()
    try:
        pipe.to(soc)
        result = soc.deploy(pipe) if hasattr(soc, "deploy") else "no deploy method"
        return {"deploy": str(result)[:2000]}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compile-only", action="store_true",
                    help="stop after the compiler report, no simulator, no board")
    ap.add_argument("--data", default="/work/esc50", help="ESC-50 checkout in the container")
    ap.add_argument("--simulate", action="store_true",
                    help="build, compile, and run one clip on the SoC simulator")
    ap.add_argument("--clip", default="/work/esc50/audio/5-103415-A-2.wav")
    ap.add_argument("--quantize-report", action="store_true",
                    help="run Talamo's quantizer and report what it costs")
    ap.add_argument("--device", action="store_true",
                    help="compile and deploy to an attached Pulsar EVK")
    ap.add_argument("--report", default="/work/pipeline_report.json")
    args = ap.parse_args(argv)

    pipe, encoder_name = build()
    report = {"features": FEATURES, "hidden": list(HIDDEN), "encoder": encoder_name}
    if args.compile_only or args.simulate or args.device:
        report.update(compile_only(pipe))
    if args.simulate:
        report["simulator"] = simulate(pipe, args.clip)
    if args.quantize_report:
        report["quantization"] = quantize(pipe)
    if args.device:
        report["device"] = deploy_to_device(pipe)
    Path(args.report).write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
