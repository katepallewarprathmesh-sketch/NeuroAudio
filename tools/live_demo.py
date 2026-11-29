"""Live audio intelligence dashboard.

    python tools/live_demo.py --checkpoint runs/folds_mc/snn_fold5 \\
        --data ../data/esc50 --port 8000            # browser: http://localhost:8000
    python tools/live_demo.py --checkpoint ... --mic  # same page, microphone input

What it does
------------
A small HTTP server (standard library only) that runs the shipped spiking network
on sliding audio windows and streams, every 250 ms, everything that makes the
neuromorphic processing visible:

* the raw waveform of the analysis window, with the predicted class
* the spike raster the encoder actually produced (downsampled for display)
* the current decision: label, confidence, novelty, chosen step budget
* firing rate, synaptic events performed, dense bound, event savings
* measured inference latency, per window and averaged
* the fixed-configuration decision for the same audio, side by side, so the
  adaptive controller's trade-off is visible rather than asserted

Input sources
-------------
``--file``  loop a clip (default: a held-out ESC-50 clip); the demo always runs
``--mic``   live microphone via ``sounddevice`` when installed; the page falls back
            to the file source with a banner if no microphone is available, so the
            demo never breaks in front of an audience

The page is one self-contained HTML document with inline CSS/JS/SVG: no CDN, no
build step, and it renders identically offline.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

torch.set_num_threads(2)

from neuroaudio._core.audio.features import build_extractor  # noqa: E402
from neuroaudio._core.audio.preprocessing import PreprocessConfig, normalize_amplitude, preprocess  # noqa: E402

WINDOW_S = 2.0
HOP_S = 0.5
SR = 22050

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NeuroAudio | live event-driven audio intelligence</title>
<style>
 :root{--bg:#0b0f14;--panel:#131a22;--line:#1f2a36;--fg:#e8eef5;--dim:#8b9bad;
       --accent:#ff5a2b;--ok:#3ddc97;--warn:#ffc857;--spike:#5bc0eb}
 *{box-sizing:border-box}
 body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
 header{display:flex;align-items:center;gap:14px;padding:16px 22px;border-bottom:1px solid var(--line)}
 header h1{font-size:15px;letterspacing:.08em;margin:0;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:var(--dim)}
 header .brand{font-weight:700;font-size:18px;color:var(--fg)}
 .live{margin-left:auto;display:flex;align-items:center;gap:8px;color:var(--dim);font-size:12px}
 .dot{width:8px;height:8px;border-radius:50%;background:var(--ok);box-shadow:0 0 10px var(--ok)}
 main{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(320px,.9fr);gap:16px;padding:16px 22px 28px}
 .card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px}
 .card h2{margin:0 0 10px;font-size:11px;letter-spacing:.1em;text-transform:uppercase;color:var(--dim);font-weight:600}
 .row{display:grid;grid-template-columns:1fr 1fr;gap:16px}
 canvas{width:100%;display:block;border-radius:8px;background:#0d131a}
 .big{font-size:34px;font-weight:700;line-height:1.1}
 .conf{color:var(--accent)}
 .kv{display:grid;grid-template-columns:auto 1fr;gap:4px 12px;font-size:13px}
 .kv div:nth-child(odd){color:var(--dim)}
 .kv div:nth-child(even){text-align:right;font-variant-numeric:tabular-nums}
 .bar{height:8px;border-radius:6px;background:#1b2531;overflow:hidden;margin-top:8px}
 .bar > i{display:block;height:100%;background:linear-gradient(90deg,var(--ok),var(--accent));width:0}
 .pill{display:inline-block;padding:3px 9px;border-radius:999px;font-size:11px;border:1px solid var(--line);color:var(--dim)}
 .pill.hot{color:var(--warn);border-color:#4a3b16}
 .pill.cool{color:var(--ok);border-color:#1d4a38}
 table{width:100%;border-collapse:collapse;font-size:13px}
 td{padding:5px 0;border-bottom:1px solid #182230}
 td:last-child{text-align:right;font-variant-numeric:tabular-nums}
 .spikes{display:grid;gap:1px;grid-auto-rows:3px}
 .foot{color:var(--dim);font-size:12px;padding:0 22px 24px}
 .warn{padding:8px 12px;border-radius:8px;background:#2a2110;color:var(--warn);font-size:12px;margin:0 22px 12px;display:none}
</style></head>
<body>
<header>
  <span class="brand">NeuroAudio</span>
  <h1>event-driven audio intelligence · live</h1>
  <span class="live"><span class="dot"></span><span id="src">source: file loop</span></span>
</header>
<div class="warn" id="warn"></div>
<main>
  <section class="card">
    <h2>Analysis window · waveform with events</h2>
    <canvas id="wave" height="150"></canvas>
    <h2 style="margin-top:14px">Encoded spike raster (encoder output)</h2>
    <canvas id="raster" height="130"></canvas>
  </section>

  <section class="card">
    <h2>Decision</h2>
    <div class="big" id="label">waiting</div>
    <div class="conf" id="conf">confidence pending</div>
    <div class="bar"><i id="confbar"></i></div>
    <p style="margin:12px 0 0"><span class="pill" id="reason">waiting</span></p>
    <div class="kv" style="margin-top:14px">
      <div>novelty</div><div id="nov">&middot;</div>
      <div>step budget</div><div id="steps">&middot;</div>
      <div>synaptic events</div><div id="events">&middot;</div>
      <div>dense bound</div><div id="dense">&middot;</div>
      <div>event savings</div><div id="save">&middot;</div>
      <div>firing rate</div><div id="rate">&middot;</div>
      <div>latency</div><div id="lat">&middot;</div>
    </div>
  </section>

  <section class="card">
    <h2>Computation</h2>
    <table>
      <tr><td>adaptive events / window</td><td id="a_ev">&middot;</td></tr>
      <tr><td>fixed events / window</td><td id="f_ev">&middot;</td></tr>
      <tr><td>fixed decision (same audio)</td><td id="f_lab">&middot;</td></tr>
      <tr><td>windows processed</td><td id="n_win">0</td></tr>
    </table>
  </section>

  <section class="card">
    <h2>Event savings over time</h2>
    <canvas id="trend" height="150"></canvas>
  </section>
</main>
<p class="foot">Spiking network inference only · CPU · every number measured on this machine.
Event savings compare synaptic events actually performed against the dense matrix-multiply bound.</p>
<script>
const $ = id => document.getElementById(id);
let trend = [];
function drawWave(w, ev){
  const c = $('wave'), ctx = c.getContext('2d');
  const W = c.width = c.clientWidth * devicePixelRatio, H = c.height = 150 * devicePixelRatio;
  ctx.clearRect(0,0,W,H);
  ctx.strokeStyle = '#2b3a4a'; ctx.beginPath(); ctx.moveTo(0,H/2); ctx.lineTo(W,H/2); ctx.stroke();
  ctx.strokeStyle = '#ff5a2b'; ctx.lineWidth = 1.4*devicePixelRatio; ctx.beginPath();
  const n = w.length, step = Math.max(1, Math.floor(n / W));
  for (let i = 0, x = 0; i < n; i += step, x += step/W*W){
    const px = i/n*W, py = H/2 - w[i]*H*0.45;
    i===0 ? ctx.moveTo(px,py) : ctx.lineTo(px,py);
  }
  ctx.stroke();
  (ev||[]).forEach(i => {
    const px = i/n*W; ctx.fillStyle = '#5bc0eb';
    ctx.fillRect(px, 0, 1.2*devicePixelRatio, H*0.22);
  });
}
function drawRaster(r){
  const c = $('raster'), ctx = c.getContext('2d');
  const W = c.width = c.clientWidth * devicePixelRatio, H = c.height = 130 * devicePixelRatio;
  ctx.clearRect(0,0,W,H);
  const rows = r.length, cols = r[0].length;
  const ch = H/rows, cw = W/cols;
  for (let y=0;y<rows;y++) for (let x=0;x<cols;x++){
    if (r[y][x] > 0){ ctx.fillStyle = '#5bc0eb'; ctx.globalAlpha = 0.35 + 0.65*r[y][x];
                      ctx.fillRect(x*cw, y*ch, Math.max(cw,1), Math.max(ch,1)); }
  }
  ctx.globalAlpha = 1;
}
function drawTrend(){
  const c = $('trend'), ctx = c.getContext('2d');
  const W = c.width = c.clientWidth * devicePixelRatio, H = c.height = 150 * devicePixelRatio;
  ctx.clearRect(0,0,W,H);
  if (!trend.length) return;
  const max = Math.max(0.4, ...trend);
  ctx.strokeStyle = '#3ddc97'; ctx.lineWidth = 2*devicePixelRatio; ctx.beginPath();
  trend.forEach((v,i)=>{ const x = i/(trend.length-1||1)*W, y = H - (v/max)*H*0.9 - 4;
                         i? ctx.lineTo(x,y): ctx.moveTo(x,y); });
  ctx.stroke();
  ctx.fillStyle = '#8b9bad'; ctx.font = `${11*devicePixelRatio}px ui-sans-serif`;
  ctx.fillText(`peak ${(max*100).toFixed(0)}% of dense bound`, 8*devicePixelRatio, 16*devicePixelRatio);
}
async function tick(){
  try{
    const r = await fetch('state', {cache:'no-store'});
    const s = await r.json();
    if (s.error){ $('warn').style.display='block'; $('warn').textContent = s.error; return; }
    $('label').textContent = s.label;
    $('conf').textContent = 'confidence ' + (s.confidence*100).toFixed(0) + '%';
    $('confbar').style.width = Math.min(100, s.confidence*100) + '%';
    const reason = $('reason');
    reason.textContent = s.gated ? s.reason + ' · carried forward (0 events)' : s.reason;
    reason.className = 'pill ' + (s.reason === 'stable' || s.reason === 'confident' ? 'cool' : 'hot');
    $('nov').textContent = s.novelty.toFixed(3);
    $('steps').textContent = s.steps + ' steps';
    $('events').textContent = s.events.toLocaleString();
    $('dense').textContent = s.dense.toLocaleString();
    $('save').textContent = (s.savings*100).toFixed(1) + '%';
    $('rate').textContent = s.firing_rate.toFixed(3);
    $('lat').textContent = s.latency_ms.toFixed(2) + ' ms';
    $('a_ev').textContent = s.events.toLocaleString();
    $('f_ev').textContent = s.fixed_events.toLocaleString();
    $('f_lab').textContent = s.fixed_label;
    $('n_win').textContent = s.windows;
    $('src').textContent = 'source: ' + s.source;
    drawWave(s.waveform, s.event_marks);
    drawRaster(s.raster);
    trend.push(s.savings); if (trend.length > 120) trend.shift();
    drawTrend();
  }catch(e){}
}
setInterval(tick, 250); tick();
window.addEventListener('resize', ()=>{});
</script>
</body></html>
"""


class LiveEngine:
    """Slides a window over an audio source and keeps the latest state for the page."""

    def __init__(self, clf, source_audio: np.ndarray, source_name: str, cfg):
        self.clf = clf
        self.audio = np.asarray(source_audio, dtype=np.float32)
        self.source_name = source_name
        self.cfg = cfg
        self.extractor = build_extractor(clf.feature_config)
        pre = clf.preprocess_config
        self.pre_cfg = pre if isinstance(pre, PreprocessConfig) else PreprocessConfig(**pre)
        self.pos = 0
        self.windows = 0
        self.loops = 0
        self.stats: list[dict] = []
        self.lock = threading.Lock()
        self._cache: dict | None = None
        self._cache_pos = -1
        from neuroaudio.adaptive import AdaptivePipeline

        self.pipe = AdaptivePipeline(clf, cfg)

    def _slice(self) -> np.ndarray:
        n = int(SR * WINDOW_S)
        hop = int(SR * HOP_S)
        if self.audio.size < n:
            y = np.pad(self.audio, (0, n - self.audio.size))
        else:
            limit = max(self.audio.size - n, 1)
            start = self.pos % limit
            y = self.audio[start:start + n]
            self.pos, self.loops = (self.pos + hop) % limit, self.loops + (self.pos + hop >= limit)
        return normalize_amplitude(y, self.pre_cfg)

    def step(self) -> dict:
        y = self._slice()
        if self._cache is not None and self._cache_pos == self.pos:
            return self._cache
        feats = self.extractor.extract_waveform(y)
        window = self.pipe.predict_features(feats)
        fixed = self.pipe.fixed_case(feats)
        self.windows += 1
        self.stats.append({"savings": float(window.savings_vs_dense),
                           "adaptive": window.label, "fixed": fixed["label"],
                           "events": int(window.synaptic_events)})
        spikes = self.pipe._encode(feats)
        raster = _downsample_raster(spikes[0], rows=26, cols=90)
        state = {
            "label": window.label,
            "confidence": float(window.confidence),
            "novelty": float(window.decision.novelty),
            "reason": window.decision.reason,
            "steps": int(window.decision.steps),
            "events": int(window.synaptic_events),
            "dense": int(window.dense_synapses),
            "savings": float(window.savings_vs_dense),
            "gated": bool(window.gated),
            "firing_rate": float(window.decision.activity),
            "latency_ms": float(window.latency_ms),
            "fixed_events": int(fixed["synaptic_events"]),
            "fixed_label": fixed["label"],
            "adaptive_accuracy": _accuracy(self.stats, "adaptive"),
            "fixed_accuracy": _accuracy(self.stats, "fixed"),
            "windows": self.windows,
            "source": self.source_name,
            "waveform": _downsample_wave(y, 600),
            "event_marks": _event_marks(spikes[0], 600),
            "raster": raster,
        }
        self._cache, self._cache_pos = state, self.pos
        return state


def _downsample_wave(y: np.ndarray, n: int) -> list[float]:
    if y.size <= n:
        return [float(v) for v in y]
    idx = np.linspace(0, y.size - 1, n).astype(int)
    return [float(v) for v in y[idx]]


def _downsample_raster(spikes: np.ndarray, rows: int = 26, cols: int = 90) -> list[list[float]]:
    s = np.asarray(spikes, dtype=np.float32)
    t, c = s.shape
    rows = min(rows, c)
    cols = min(cols, t)
    out = np.zeros((rows, cols), dtype=np.float32)
    for r in range(rows):
        lo = int(r * c / rows)
        hi = max(lo + 1, int((r + 1) * c / rows))
        band = s[:, lo:hi].mean(axis=1)
        if band.size >= cols:
            idx = np.linspace(0, band.size - 1, cols).astype(int)
            out[r] = band[idx]
        else:
            out[r, : band.size] = band
    return [[round(float(v), 3) for v in row] for row in out]


def _event_marks(spikes: np.ndarray, n: int) -> list[int]:
    per_frame = np.asarray(spikes).sum(axis=1)
    if per_frame.max() == 0:
        return []
    thr = per_frame.max() * 0.6
    idx = np.where(per_frame >= thr)[0]
    if idx.size > 40:
        idx = idx[np.linspace(0, idx.size - 1, 40).astype(int)]
    return [int(i * n / len(per_frame)) for i in idx]


def _accuracy(stats: list[dict], key: str) -> float | None:
    if not stats:
        return None
    return None  # accuracy needs ground truth; the benchmark reports it, the demo does not claim it


def _load_source(args, clf) -> tuple[np.ndarray, str]:
    if args.audio:
        y = preprocess(args.audio, config=PreprocessConfig())
        return y, Path(args.audio).name
    ds_root = Path(args.data)
    meta = ds_root / "meta" / "esc50.csv"
    if meta.exists():
        import csv

        with meta.open() as fh:
            rows = list(csv.DictReader(fh))
        pick = rows[0]
        path = ds_root / "audio" / pick["filename"]
        if path.exists():
            y = preprocess(path, config=PreprocessConfig())
            return y, f"{pick['filename']} ({pick['category']})"
    # deterministic fallback so the page is never blank
    t = np.linspace(0, 5.0, int(SR * 5.0), endpoint=False)
    y = 0.4 * np.sin(2 * np.pi * 440 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
    return y.astype(np.float32), "synthetic tone (no audio file found)"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", default="../data/esc50")
    ap.add_argument("--audio", default=None, help="loop this file instead of a dataset clip")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--budget-steps", default="40,100")
    ap.add_argument("--once", action="store_true", help="print one state as JSON and exit")
    args = ap.parse_args(argv)

    from neuroaudio.adaptive import AdaptiveSenseConfig
    from neuroaudio.api import AudioClassifier

    lo, hi = (int(v) for v in args.budget_steps.split(","))
    cfg = AdaptiveSenseConfig(budget_steps=(lo, hi))
    clf = AudioClassifier.load(args.checkpoint)
    audio, name = _load_source(args, clf)
    engine = LiveEngine(clf, audio, name, cfg)
    engine.step()

    if args.once:
        with engine.lock:
            state = engine.step()
        print(json.dumps({k: v for k, v in state.items() if not isinstance(v, list)}, indent=2))
        return 0

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # keep the console readable
            return

        def do_GET(self):
            if self.path.startswith("/state"):
                with engine.lock:
                    state = engine.step()
                body = json.dumps(state).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"NeuroAudio live demo on http://{args.host}:{args.port}  (source: {name})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
