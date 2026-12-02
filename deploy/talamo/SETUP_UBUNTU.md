# SDK setup on Ubuntu, in the order that answers questions

Assumes the Docker image is pulled and a container runs. Two things to know before
starting, both from the SDK documentation:

* The image is the only supported install. Talamo, Spine SDK and Spine Tools all live
  inside it, with Spine SDK installed inside the Talamo package and `SPINE_DIR`
  pointing at it.
* EVK Bridge is installed on the **host**, outside the container, and is only needed
  for the board. Steps 1 to 6 below need no hardware at all.

## 1. Mount this repo and confirm the mounts

The container needs our code and the dataset. Start it with both mounted, rather than
copying files in:

```
docker run --rm -it \
  -v "$HOME/NeuroAudio:/work/NeuroAudio" \
  -v "$HOME/esc50:/work/esc50" \
  --name neuroaudio \
  <sdk-image>:6.2.0 bash
```

`$HOME/esc50` is an ESC-50 checkout (2000 clips, `audio/` plus `meta/esc50.csv`). If
you do not have it yet, `python3 /work/NeuroAudio/tools/download_esc50.py --root
/work/esc50` fetches it, about 844 MB.

Check inside the container:

```
python3 -c "import torch, talamo; print(torch.__version__, talamo.__version__)"
echo "$SPINE_DIR" && ls "$SPINE_DIR" | head
```

If `$SPINE_DIR` is empty, Talamo and Spine are not where the documentation says and
nothing below will work; stop and fix that first.

## 2. Discover the API before writing against it

```
python3 /work/NeuroAudio/deploy/talamo/discover.py
```

This prints versions, the encoder and decoder classes that exist in your build, the
`Pipeline` signature, where the compiler entry point actually is, whether the SoC
simulator constructs without hardware, and whether a NIR importer exists. It writes
`/tmp/talamo_discover.json`. Copy that file out:

```
docker cp neuroaudio:/tmp/talamo_discover.json ./talamo_discover.json
```

Send me that file and I will rewrite `build_pipeline.py` against the real names
instead of the published ones. This is the one step where guessing would waste a day.

## 3. Compile only, no simulator

```
python3 /work/NeuroAudio/deploy/talamo/build_pipeline.py --compile-only
```

What this builds, and why each choice is a measured result rather than a preference:

| Choice | Value | Evidence |
|---|---|---|
| features | MFCC, 32 coefficients, 128 mel, `n_fft` 512, hop 512, 22050 Hz | Talamo quickstart geometry; 2.75 to 3.25 points over our log-Mel (`runs/accuracy_screen.json`) |
| width | 192, 128 | widest stack the digital array holds at 128 encoder neurons (`runs/encoder_budget.json`) |
| encoder | our multi-channel event encoder | 7.5 points over population coding, 30 over integrate and fire on identical features |
| beta | clamped to 0.999 | the checkpoint's beta above 1 is anti-leaky; clamping costs 0.000 (`runs/talamo_fit.json`) |
| readout | trained linear, not a pure rate decode | rate decoding the same population reads 0.2875 against 0.3775 (`runs/readout_ratecode.json`) |

**The number to read first is the compiler's own fit report.** Our estimate is 370
neurons, 55,168 synapses, 11 of 12 cores. If the compiler disagrees, the compiler is
right and every budget number in PRODUCT.md gets corrected the same day.

## 4. Simulator, same clip as Python

```
python3 /work/NeuroAudio/deploy/talamo/build_pipeline.py --simulate \
  --clip /work/esc50/audio/5-103415-A-2.wav
```

This is the step worth the whole setup: the SoC simulator models the complete Pulsar
chip with no board. Compare against the Python answer for the same file:

```
python3 -c "
from neuroaudio import AudioClassifier
c = AudioClassifier.load('/work/NeuroAudio/runs/folds_mc/snn_fold5')
print(c.predict('/work/esc50/audio/5-103415-A-2.wav'))"
```

Agreement between these two is what makes step 5 a comparison instead of a mystery.
Expect a difference, not an identity: our encoder and readout are ours, and the
simulator has whatever stages Talamo built.

## 5. Quantization, in the SDK's own path

The published flow is train, quantize, evaluate, compile. We have done the first and
third in our API with our own QAT (`runs/quantization.json`, INT8 at 0.3825 against
0.37 float, agreement 0.8925). In the container, run it through Talamo's quantizer
instead and compare the two:

```
python3 /work/NeuroAudio/deploy/talamo/build_pipeline.py --quantize-report
```

A large gap between their number and ours means our QAT is optimistic and the budget
numbers derived from it are too, and we would want to know that before a board is
involved.

## 6. Board, only when you have one

On the host, outside the container, install and start EVK Bridge, then:

```
python3 /work/NeuroAudio/deploy/talamo/build_pipeline.py --device
```

Nothing in this repo has run on a Pulsar. Until this step produces a log, that
sentence stays true, and `docs/internal/SDK_PORT.md` says so.

## What to send back, in priority order

1. `talamo_discover.json` from step 2. It unblocks the rest.
2. The compiler's fit report from step 3. It either confirms or corrects PRODUCT.md.
3. Spike counts and the prediction from step 4 against the Python prediction above.

Each of those turns a line in our documentation from an estimate into a measurement.
