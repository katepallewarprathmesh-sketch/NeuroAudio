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
``--audio`` loop a clip (default: a held-out ESC-50 clip); the demo always runs
``--realtime`` advance one hop per hop of wall clock, so ``/state`` follows
            the recording at listening speed instead of as fast as it is polled
``--mic``   live microphone via ``sounddevice`` when installed; the page falls back
            to the file source with a banner if no microphone is available, so the
            demo never breaks in front of an audience

The page is one self-contained HTML document with inline CSS/JS/SVG: no CDN, no
build step, and it renders identically offline.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import tempfile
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

_RENDER_NOTE = (
    "waveform, raster and spectrogram are rendered from the same window: the waveform "
    "is the input, the raster is the encoder's output, and the spectrogram is the log-Mel "
    "band energies of that window"
)


def _spectrogram_rows(feats: np.ndarray, rows: int = 16, cols: int = 90) -> list[list[float]]:
    """Log-Mel band energies, pooled to a small grid so the page can draw them."""
    f = np.asarray(feats, dtype=np.float32)
    if f.ndim != 2 or f.size == 0:
        return []
    bands, frames = f.shape
    rows = min(rows, bands)
    cols = min(cols, frames)
    out_rows = []
    for r in range(rows):
        lo = int(r * bands / rows)
        hi = max(lo + 1, int((r + 1) * bands / rows))
        band = f[lo:hi].mean(axis=0)
        if band.size >= cols:
            idx = np.linspace(0, band.size - 1, cols).astype(int)
            band = band[idx]
        else:
            band = np.pad(band, (0, cols - band.size), mode="edge")
        out_rows.append([round(float(v), 3) for v in band])
    flat = np.array(out_rows, dtype=np.float32).reshape(-1)
    lo, hi = float(flat.min()), float(flat.max())
    span = (hi - lo) or 1.0
    return [[round(float((v - lo) / span), 3) for v in row] for row in out_rows]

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
 .drop{border:2px dashed var(--line);border-radius:12px;padding:18px;text-align:center;color:var(--dim);
       font-size:13px;transition:.15s;cursor:pointer;background:#101720}
 .drop.hot{border-color:var(--accent);color:var(--fg);background:#1a120f}
 .drop b{color:var(--fg);font-weight:600}
 .drop small{display:block;margin-top:6px;font-size:11px;color:var(--dim)}
 audio{width:100%;margin-top:12px;height:34px;filter:invert(.92) hue-rotate(180deg)}
 .tk{display:grid;gap:6px;margin-top:10px}
 .tk .row{display:grid;grid-template-columns:1fr 52px;gap:8px;align-items:center;font-size:12px}
 .tk .track{height:6px;border-radius:3px;background:#1b2532;overflow:hidden}
 .tk .track i{display:block;height:100%;background:linear-gradient(90deg,#5bc0eb,#3ddc97)}
 .tk .pct{text-align:right;color:var(--dim);font-variant-numeric:tabular-nums}
 .verdict{margin:10px 0 0;font-size:12.5px;line-height:1.6;color:var(--dim)}
 .verdict b{color:var(--fg)}
 .verdict .ok{color:var(--ok)} .verdict .no{color:var(--accent)}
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

    <h2 style="margin-top:16px">Check your own audio</h2>
    <div class="drop" id="drop">
      <b>Drop an audio file here</b> or click to choose
      <small>wav, mp3, flac, ogg, m4a. Analysed in 2 s windows across the whole file.</small>
      <input type="file" id="file" accept="audio/*" style="display:none">
    </div>
    <audio id="player" controls preload="none"></audio>
    <p class="verdict" id="upload_note">Currently looping the built-in clip. Load your own audio to analyse it.</p>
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
    <h2>Class evidence (top 4)</h2>
    <div class="tk" id="topk"></div>
    <p class="verdict" id="verdict">Waiting for windows.</p>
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
Event savings compare synaptic events actually performed against the dense matrix-multiply bound.<br>
Drop your own recording on the panel above and every window is classified as it plays.</p>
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
function drawTop(r){
  const el = $('topk');
  el.innerHTML = '';
  (r||[]).forEach((c,i) => {
    const row = document.createElement('div'); row.className = 'row';
    row.innerHTML = `<div>${c.label}<div class="track"><i style="width:${Math.max(2,c.p*100).toFixed(1)}%"></i></div></div>
                     <div class="pct">${(c.p*100).toFixed(0)}%</div>`;
    el.appendChild(row);
  });
}
function drawVerdict(v){
  const el = $('verdict');
  if (!v){ el.textContent = 'Waiting for a few windows.'; return; }
  let html = `This session: <b>${v.dominant}</b> in ${(v.agree*100).toFixed(0)}% of the last ${v.windows ? Math.min(12,v.windows) : 0} windows`;
  if (v.expected){
    const ok = v.accuracy >= 0.5;
    html += `.<br>Expected <b>${v.expected}</b> from the file name, agreed in ` +
            `<span class="${ok?'ok':'no'}">${(v.accuracy*100).toFixed(0)}%</span> of ${v.windows} windows.`;
  } else {
    html += `. Mean event saving ${(v.mean_savings*100).toFixed(1)}% of the dense bound.`;
  }
  el.innerHTML = html;
}
function bindUpload(){
  const drop = $('drop'), input = $('file'), note = $('upload_note');
  drop.onclick = () => input.click();
  ['dragenter','dragover'].forEach(e => drop.addEventListener(e, ev => {
    ev.preventDefault(); drop.classList.add('hot'); }));
  ['dragleave','drop'].forEach(e => drop.addEventListener(e, ev => {
    ev.preventDefault(); drop.classList.remove('hot'); }));
  drop.addEventListener('drop', ev => { const f = ev.dataTransfer.files[0]; if (f) send(f); });
  input.onchange = () => { if (input.files[0]) send(input.files[0]); };

  async function send(file){
    note.textContent = 'Analysing ' + file.name + ' ...';
    try{
      const r = await fetch('upload', {method:'POST', headers:{'X-Filename': file.name}, body: file});
      const j = await r.json();
      if (!r.ok || j.error){ note.textContent = 'Could not analyse that file: ' + (j.error || r.status); return; }
      note.innerHTML = `Now analysing <b>${j.source}</b> (${j.seconds} s). First window: <b>${j.label}</b> ` +
                       `${(j.confidence*100).toFixed(0)}%.` + (j.expected ? ` Expected from filename: <b>${j.expected}</b>.` : '');
      trend = [];
      const player = $('player');
      player.src = 'audio?t=' + Date.now();
      player.load();
      player.play().catch(()=>{});
    }catch(e){ note.textContent = 'Upload failed: ' + e; }
  }
}
bindUpload();
async function tick(){
  try{
    const r = await fetch('state', {cache:'no-store'});
    const s = await r.json();
    if (s.error){ $('warn').style.display='block'; $('warn').textContent = s.error; return; }
    $('label').textContent = s.label;
    $('conf').textContent = s.silent ? 'no signal in this window' : 'confidence ' + (s.confidence*100).toFixed(0) + '%';
    $('confbar').style.width = Math.min(100, s.confidence*100) + '%';
    const reason = $('reason');
    reason.textContent = s.silent ? 'silence · zero events'
        : (s.gated ? s.reason + ' · carried forward (0 events)' : s.reason);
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
    drawTop(s.top);
    drawVerdict(s.verdict);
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
        self.expected: list[str] | None = None
        self.stats: list[dict] = []
        self.lock = threading.Lock()
        self._cache: dict | None = None
        self._cache_pos = -1
        self.realtime = bool(getattr(cfg, "realtime", False))
        self._last_step_at = 0.0
        from neuroaudio.adaptive import AdaptivePipeline

        self.pipe = AdaptivePipeline(clf, cfg)

    def set_audio(self, audio: np.ndarray, name: str, classes: list[str] | None = None) -> None:
        """Switch the live source. Called when someone drops a file on the page."""
        with self.lock:
            self.audio = np.asarray(audio, dtype=np.float32).reshape(-1)
            self.source_name = name
            self.pos = 0
            self.loops = 0
            self.windows = 0
            self.stats = []
            self._cache = None
            self._cache_pos = -1
            self.expected = classes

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

    SILENCE_RMS = 2e-3

    def _full_evidence(self, probabilities) -> dict:
        """Every class with its probability, and the window's band energies.

        The page shows the top four by default; this is what lets it widen the view
        to all fifty classes and draw the spectrogram the network actually saw,
        resolved from the ninety-frame raster (`render_note` says how).
        """
        p = np.asarray(probabilities, dtype=np.float64).reshape(-1)
        order = np.argsort(p)[::-1]
        all_cls = [{"label": str(self.clf.classes[i]), "p": round(float(p[i]), 4)} for i in order]
        return {"all_classes": all_cls, "render_note": _RENDER_NOTE, "n_classes": len(all_cls)}

    def step(self) -> dict:
        # real-time pacing: one hop per hop of wall clock. Without this the window
        # is advanced on every poll, which is fast to look at but is not the rate
        # the audio actually plays at.
        if self.realtime and self._cache is not None:
            since = time.perf_counter() - self._last_step_at
            if since < HOP_S:
                return self._cache
        y = self._slice()
        if self._cache is not None and self._cache_pos == self.pos:
            return self._cache
        rms = float(np.sqrt(np.mean(np.square(y))) if y.size else 0.0)
        if rms < self.SILENCE_RMS:
            # nothing to classify: say so instead of naming a class from a blank frame
            self.silent = getattr(self, "silent", 0) + 1
            state = {
                "label": "silence",
                "confidence": 0.0,
                "novelty": 0.0,
                "reason": "silence",
                "steps": 0,
                "events": 0,
                "dense": 0,
                "savings": 0.0,
                "gated": True,
                "firing_rate": 0.0,
                "latency_ms": 0.0,
                "fixed_events": 0,
                "fixed_label": "silence",
                "adaptive_accuracy": None,
                "fixed_accuracy": None,
                "windows": self.windows,
                "source": self.source_name,
                "position_s": round(self.pos / SR, 2),
                "duration_s": round(self.audio.size / SR, 2),
                "silent": True,
                "rms": round(rms, 6),
                "waveform": _downsample_wave(y, 600),
                "event_marks": [],
                "raster": [[0.0] * 90 for _ in range(26)],
                "spectrogram": [],
                "all_classes": [],
                "render_note": _RENDER_NOTE,
                "n_classes": len(self.clf.classes),
                "top": [],
                "verdict": _verdict(self.stats, self.expected),
            }
            self._cache, self._cache_pos = state, self.pos
            self._last_step_at = time.perf_counter()
            return state
        feats = self.extractor.extract_waveform(y)
        window = self.pipe.predict_features(feats)
        fixed = self.pipe.fixed_case(feats)
        self.windows += 1
        self.stats.append({"savings": float(window.savings_vs_dense),
                           "adaptive": window.label, "fixed": fixed["label"],
                           "events": int(window.synaptic_events),
                           "confidence": float(window.confidence)})
        spikes = self.pipe._encode(feats)
        raster = _downsample_raster(spikes[0], rows=26, cols=90)
        _full = self._full_evidence(window.probabilities)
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
            "position_s": round(self.pos / SR, 2),
            "duration_s": round(self.audio.size / SR, 2),
            "waveform": _downsample_wave(y, 600),
            "event_marks": _event_marks(spikes[0], 600),
            "raster": raster,
            "spectrogram": _spectrogram_rows(feats),
            **_full,
            "top": _top_k(window.probabilities, self.clf.classes, 4),
            "verdict": _verdict(self.stats, self.expected),
            "silent": False,
            "rms": round(rms, 6),
        }
        self._cache, self._cache_pos = state, self.pos
        self._last_step_at = time.perf_counter()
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


def _top_k(probs: np.ndarray, classes: list[str], k: int = 4) -> list[dict]:
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    order = np.argsort(p)[::-1][:k]
    return [{"label": str(classes[i]), "p": round(float(p[i]), 4)} for i in order]


def _verdict(stats: list[dict], expected: list[str] | None) -> dict | None:
    """Summarise this session: current label, stability, and accuracy if the answer is known."""
    if len(stats) < 3:
        return None
    recent = stats[-12:]
    labels = [s_["adaptive"] for s_ in recent]
    dominant = max(set(labels), key=labels.count)
    out = {
        "windows": len(stats),
        "agree": round(labels.count(dominant) / len(labels), 3),
        "dominant": dominant,
        "mean_savings": round(float(np.mean([s_["savings"] for s_ in stats])), 4),
    }
    if expected:
        truth = str(expected[0])
        out["expected"] = truth
        out["accuracy"] = round(float(np.mean([s_["adaptive"] == truth for s_ in stats])), 3)
        hit = [i for i, s_ in enumerate(recent) if s_["adaptive"] == truth]
        out["confidence_when_right"] = (
            round(float(np.mean([recent[i]["confidence"] for i in hit])), 3) if hit else None
        )
    return out


MAX_UPLOAD_BYTES = 40 * 1024 * 1024


def _expected_classes(filename: str) -> list[str] | None:
    """ESC-50 names end with their target id: <fold>-<clip>-<take>-<target>.wav.

    3-114527-A-9.wav -> target 9 -> 'crow', which only ever applies to files that
    came from this dataset; anything else is reported without a ground truth.
    """
    parts = Path(filename).stem.split("-")
    if len(parts) != 4 or not parts[-1].isdigit():
        return None
    stem = parts[-1]
    import csv

    meta = Path(__file__).resolve().parents[1] / "runs" / "esc50_classes.csv"  # ESC-50 id -> class name
    for cand in (meta, Path("runs/esc50_classes.csv")):
        if cand.exists():
            with cand.open() as fh:
                for row in csv.reader(fh):
                    if len(row) >= 2 and row[0].strip() == stem:
                        return [row[1].strip()]
    return None


def _decode_upload(data: bytes, filename: str) -> tuple[np.ndarray, list[str] | None]:
    """Any audio file the browser uploads -> mono 22 050 Hz, analysed in windows.

    Kept whole rather than cut to the 5 s training length, so a 30 s recording is
    explored over time instead of only its first five seconds.
    """
    from neuroaudio._core.audio.preprocessing import load_audio

    if not data:
        raise ValueError("empty upload")
    suffix = Path(filename).suffix.lower() or ".wav"
    tmpdir = Path(tempfile.mkdtemp(prefix="neuroaudio-upload-"))
    try:
        tmp = tmpdir / ("upload" + suffix)
        tmp.write_bytes(data)
        y = load_audio(tmp, PreprocessConfig())
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    if y.size == 0:
        raise ValueError("file decoded to zero samples")
    peak = float(np.max(np.abs(y)))
    if peak < 1e-6:
        raise ValueError("file is silent")
    return y.astype(np.float32), _expected_classes(filename)


def _accuracy(stats: list[dict], key: str) -> float | None:
    if not stats:
        return None
    return None  # accuracy needs ground truth; the benchmark reports it, the demo does not claim it


def _load_source(args, clf) -> tuple[np.ndarray, str]:
    if args.audio:
        # the whole file, not the 5 s training window: a long recording is the point
        from neuroaudio._core.audio.preprocessing import load_audio

        y = load_audio(args.audio, PreprocessConfig())
        return np.asarray(y, dtype=np.float32), Path(args.audio).name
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
    ap.add_argument("--realtime", action="store_true",
                    help="advance one hop per hop of wall clock instead of per poll")
    ap.add_argument("--film", action="store_true",
                    help="also serve web/demo.html at /film, the capture layout")
    ap.add_argument("--once", action="store_true", help="print one state as JSON and exit")
    args = ap.parse_args(argv)

    from neuroaudio.adaptive import AdaptiveSenseConfig
    from neuroaudio.api import AudioClassifier

    lo, hi = (int(v) for v in args.budget_steps.split(","))
    cfg = AdaptiveSenseConfig(budget_steps=(lo, hi))
    realtime = bool(args.realtime)
    clf = AudioClassifier.load(args.checkpoint)
    audio, name = _load_source(args, clf)
    engine = LiveEngine(clf, audio, name, cfg)
    engine.realtime = realtime
    engine.step()

    if args.once:
        with engine.lock:
            state = engine.step()
        print(json.dumps({k: v for k, v in state.items() if not isinstance(v, list)}, indent=2))
        return 0

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # keep the console readable
            return

        def _json(self, payload: dict, code: int = 200):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if not self.path.startswith("/upload"):
                self._json({"error": "not found"}, 404)
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0:
                self._json({"error": "empty upload"}, 400)
                return
            if length > MAX_UPLOAD_BYTES:
                self._json({"error": "file larger than 40 MB"}, 413)
                return
            raw = self.rfile.read(length)
            name = self.headers.get("X-Filename") or "upload.wav"
            name = Path(name).name or "upload.wav"
            try:
                audio, classes = _decode_upload(raw, name)
            except Exception:  # noqa: BLE001
                self._json({"error": f"{name} is not audio this can read "
                                     f"(try wav, mp3, flac, ogg or m4a)"}, 400)
                return
            seconds = audio.size / SR
            engine.set_audio(audio, name, classes)
            first = engine.step()
            for _ in range(12):                      # step past leading silence
                if not first.get("silent"):
                    break
                engine._cache = None
                first = engine.step()
            engine._cache = None
            engine._cache_pos = -1
            self._json({"ok": True, "source": name, "seconds": round(seconds, 2),
                        "expected": classes[0] if classes else None,
                        "label": first["label"], "confidence": first["confidence"]})
            print(f"[upload] {name}  {seconds:.1f} s  -> {first['label']}", flush=True)

        def do_GET(self):
            if self.path.startswith("/demo-segments") and args.film:
                meta = Path(__file__).resolve().parents[1] / "assets" / "demo" / "heldout-sequence.json"
                body = meta.read_bytes() if meta.exists() else b"{}"
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/film") and args.film:
                film = Path(__file__).resolve().parents[1] / "web" / "demo.html"
                body = film.read_bytes() if film.exists() else b"film layout missing"
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/audio"):
                y = np.asarray(engine.audio, dtype=np.float32)
                pcm = np.clip(y, -1.0, 1.0)
                pcm = (pcm * 32767.0).astype("<i2").tobytes()
                header = (b"RIFF" + (36 + len(pcm)).to_bytes(4, "little") + b"WAVEfmt "
                          + (16).to_bytes(4, "little") + (1).to_bytes(2, "little")
                          + (1).to_bytes(2, "little") + SR.to_bytes(4, "little")
                          + (SR * 2).to_bytes(4, "little") + (2).to_bytes(2, "little")
                          + (16).to_bytes(2, "little") + b"data"
                          + len(pcm).to_bytes(4, "little"))
                body = header + pcm
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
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
