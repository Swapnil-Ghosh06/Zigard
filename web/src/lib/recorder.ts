/* Try your voice: record in the browser, watch it become characters, then download it or check it.
   The mound is driven by the live microphone (an AnalyserNode); grains fly from the mound into the recording strip,
   which writes one column of characters per 50 ms and is recoloured by the result's timeline once checked.
   getUserMedia runs with echo cancellation, noise suppression and auto-gain OFF: browser noise suppression doubles
   false "cloned" answers (F22). The recording is converted to 16 kHz mono WAV, what the model expects. */
import { REDUCED, cssVar, gsap } from "./motion";
import type { AnalyzeResponse } from "./types";

export type Phase = "idle" | "recording" | "processing" | "recorded" | "checking" | "done";
export interface Recording { wav: Blob; url: string; seconds: number; peaks: number[] }
export interface RecorderEvents {
  onPhase(p: Phase): void;
  onTime(seconds: number): void;
  onError(message: string): void;
  onRecorded(r: Recording): void;
  onStart?(): void;
}

const MAX_S = 60, MIN_S = 1.5, STEP = 0.05;
const LEVEL: Record<string, number[]> = { real: [63, 208, 138], unsure: [154, 160, 170], cloned: [255, 92, 71] };
const TIERS = [".,:;~-'", "()/|1ijltfrxv", "JUYXCLQ0Zmwqpdbkhao", "*#%&8$BMW@"];
const hn = (a: number, b: number, c: number) => { const s = Math.sin(a * 12.9898 + b * 78.233 + c * 37.719) * 43758.5453; return s - Math.floor(s); };
const pick = (v: number, seed: number) => { const t = TIERS[v < 0.14 ? 0 : v < 0.38 ? 1 : v < 0.64 ? 2 : 3]; return t[Math.floor(seed * t.length)]; };

interface Particle { born: number; dur: number; x0: number; y0: number; x1: number; y1: number; cx: number; cy: number }

export function createRecorder(card: HTMLElement, canvas: HTMLCanvasElement, ev: RecorderEvents) {
  const ctx = canvas.getContext("2d")!;
  let phase: Phase = "idle";
  let env = 0, w = 0, h = 0, dpr = 1, lastCol = 0, started = 0;
  let levels: number[] = [];
  let particles: Particle[] = [];
  let analyser: AnalyserNode | null = null, freq: Uint8Array<ArrayBuffer> | null = null, ac: AudioContext | null = null;
  let stream: MediaStream | null = null, rec: MediaRecorder | null = null, chunks: Blob[] = [];
  let result: AnalyzeResponse | null = null;
  let lastUrl: string | null = null;

  const setPhase = (p: Phase) => { phase = p; card.dataset.phase = p; ev.onPhase(p); };
  const resize = () => { const r = card.getBoundingClientRect(); dpr = Math.min(devicePixelRatio || 1, 2); w = r.width; h = r.height; canvas.width = w * dpr; canvas.height = h * dpr; };
  const ro = new ResizeObserver(resize); ro.observe(card); resize();

  const stripTop = () => 86, stripH = () => Math.min(120, h * 0.26), moundBase = () => h - 104, moundH = () => Math.min(150, h * 0.3);
  function shape(x: number, t: number) {
    const c = w * (0.5 + 0.03 * Math.sin(t * 0.9)), dx = Math.abs(x - c) / (w * 0.36);
    const tri = dx < 1 ? (1 - dx) ** 1.2 : 0, gau = Math.exp(-(((x - c) / (w * 0.16)) ** 2));
    let spec = 0;
    if (freq) { const bins = freq.length, k = Math.min(bins - 1, Math.floor(Math.min(1, dx) ** 1.6 * bins * 0.45)); spec = freq[k] / 255; }
    const idle = 0.55 + 0.12 * Math.sin(t * 2.1 + x * 0.02) + 0.08 * Math.sin(t * 5.3 + x * 0.05);
    return (0.55 * tri + 0.45 * gau) * (freq ? 0.25 + 1.1 * spec : idle);
  }
  const levelAt = (s: number) => { for (const wnd of result!.timeline) if (s >= wnd.start_s && s < wnd.end_s) return LEVEL[wnd.level] || [244, 244, 240]; return [120, 120, 120]; };

  function draw(t: number, dt: number) {
    const acc = cssVar("--accent"), accRgb = [1, 3, 5].map((i) => parseInt(acc.slice(i, i + 2), 16)).join(",");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const target = phase === "recording" ? 1 : phase === "idle" ? 0.5 : 0.2;
    env += (target - env) * Math.min(1, dt * 3.2);
    if (analyser && freq) analyser.getByteFrequencyData(freq);
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    // mound
    const cw = 6, rh = 9, cols = Math.floor((w - 24) / cw), rows = Math.floor(moundH() / rh), x0 = (w - cols * cw) / 2, base = moundBase();
    ctx.font = `500 9px "Geist Mono Variable", ui-monospace, monospace`;
    const tick = Math.floor(t * 12);
    for (let ci = 0; ci < cols; ci++) {
      const x = x0 + (ci + 0.5) * cw, hp = env * moundH() * Math.min(1.25, shape(x, REDUCED ? 0 : t));
      for (let r = 0; r < rows; r++) {
        const yc = r * rh + rh / 2, d = hp - yc;
        if (d <= 0) { if (!REDUCED && d > -16 && hn(ci, r, tick) < 0.05 * env) { ctx.fillStyle = `rgba(244,244,240,${(0.3 * env).toFixed(2)})`; ctx.fillText(".", x, base - yc); } continue; }
        const n = REDUCED ? 0.7 : hn(ci, r, tick);
        if (r > 0 && n < 0.1) continue;
        const lv = Math.min(1, (d / (moundH() * 0.5 * Math.max(0.4, env)) + 0.25) * (0.75 + 0.4 * n));
        ctx.fillStyle = `rgba(244,244,240,${((0.2 + 0.8 * lv) * Math.min(1, env * 2.5)).toFixed(3)})`;
        ctx.fillText(pick(lv, hn(ci * 3, r, tick)), x, base - yc);
      }
    }
    // recording strip
    const sTop = stripTop(), sH = stripH(), mid = sTop + sH / 2, n = levels.length, colW = 5, maxCols = Math.floor((w - 48) / colW), sx = 24;
    ctx.strokeStyle = "rgba(244,244,240,.12)"; ctx.setLineDash([2, 4]); ctx.beginPath(); ctx.moveTo(sx, mid); ctx.lineTo(w - 24, mid); ctx.stroke(); ctx.setLineDash([]);
    ctx.font = `500 8px "Geist Mono Variable", ui-monospace, monospace`;
    const view = n > maxCols ? levels.slice(n - maxCols) : levels, startIdx = n - view.length;
    view.forEach((v, i) => {
      const rgb = result ? levelAt((startIdx + i) * STEP) : [244, 244, 240];
      const hgt = Math.max(1, Math.round((v * (sH / 2)) / 7));
      for (let k = -hgt; k <= hgt; k++) {
        const lv = 1 - Math.abs(k) / (hgt + 1);
        ctx.fillStyle = `rgba(${rgb},${(0.35 + 0.65 * lv).toFixed(2)})`;
        ctx.fillText(pick(lv * v * 1.4, hn(i + startIdx, k, 1)), sx + i * colW + colW / 2, mid + k * 7);
      }
    });
    if (phase === "recording") { ctx.fillStyle = acc; ctx.fillRect(sx + view.length * colW + 2, sTop, 2, sH); }
    // grains
    if (!REDUCED) {
      const keep: Particle[] = [];
      for (const p of particles) {
        const u = (t - p.born) / p.dur;
        if (u > 1.2) continue;
        keep.push(p);
        if (u < 0) continue;
        const q = u < 0.5 ? 4 * u * u * u : 1 - (-2 * u + 2) ** 3 / 2, a = 1 - Math.min(1, q);
        const x = a * a * p.x0 + 2 * a * q * p.cx + q * q * p.x1, y = a * a * p.y0 + 2 * a * q * p.cy + q * q * p.y1;
        ctx.fillStyle = `rgba(${accRgb},${(u > 1 ? 1 - (u - 1) / 0.2 : 0.95).toFixed(2)})`;
        ctx.fillRect(x - 1, y - 1, 2.2, 2.2);
      }
      particles = keep;
    }
    // glow: one blurred copy of the frame, added on top
    ctx.save(); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.globalCompositeOperation = "lighter"; ctx.globalAlpha = 0.5; ctx.filter = `blur(${(3 * dpr).toFixed(1)}px)`; ctx.drawImage(canvas, 0, 0); ctx.restore();
  }

  const buf = new Float32Array(2048);
  function sample(t: number) {
    if (phase !== "recording" || !analyser) return;
    const el = (performance.now() - started) / 1000;
    ev.onTime(el);
    while (lastCol * STEP < el) {
      analyser.getFloatTimeDomainData(buf);
      let s = 0;
      for (let i = 0; i < buf.length; i++) s += buf[i] * buf[i];
      const v = Math.min(1, Math.sqrt(s / buf.length) * 6.5);
      levels.push(v); lastCol++;
      if (!REDUCED && v > 0.06 && lastCol % 2 === 0) spawn(t, v);
    }
    if (el >= MAX_S) stop();
  }
  function spawn(t: number, v: number) {
    const colW = 5, maxCols = Math.floor((w - 48) / colW), n = Math.min(levels.length, maxCols), tx = 24 + n * colW, ty = stripTop() + stripH() / 2;
    for (let k = 0; k < 2 + Math.round(v * 4); k++) {
      const sx = w * (0.5 + (Math.random() - 0.5) * 0.3), sy = moundBase() - env * moundH() * 0.8 * Math.random();
      particles.push({ born: t + Math.random() * 0.1, dur: 0.55 + Math.random() * 0.25, x0: sx, y0: sy, x1: tx + (Math.random() - 0.5) * 6, y1: ty + (Math.random() - 0.5) * 30, cx: (sx + tx) / 2 + (Math.random() - 0.5) * 120, cy: Math.min(sy, ty) - 40 - Math.random() * 60 });
    }
  }

  async function start() {
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 } });
    } catch {
      ev.onError("Zigard needs your permission to use the microphone. Allow it in your browser, then try again.");
      return;
    }
    ac = new AudioContext();
    const src = ac.createMediaStreamSource(stream);
    analyser = ac.createAnalyser(); analyser.fftSize = 1024; analyser.smoothingTimeConstant = 0.72;
    src.connect(analyser);
    freq = new Uint8Array(analyser.frequencyBinCount);
    chunks = [];
    rec = new MediaRecorder(stream);
    rec.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
    rec.onstop = () => void finish();
    rec.start(250);
    levels = []; lastCol = 0; result = null; started = performance.now();
    setPhase("recording");
    ev.onStart?.();
  }
  function stop() {
    if (phase !== "recording") return;
    setPhase("processing");
    rec?.stop();
    stream?.getTracks().forEach((t) => t.stop());
  }
  async function finish() {
    const blob = new Blob(chunks, { type: rec?.mimeType || "audio/webm" });
    const secs = (performance.now() - started) / 1000;
    const close = () => { analyser = null; freq = null; void ac?.close(); ac = null; };
    if (secs < MIN_S) { close(); setPhase("idle"); ev.onError("That was too short. Speak for at least a few seconds."); return; }
    try {
      const dec = await ac!.decodeAudioData(await blob.arrayBuffer());
      const off = new OfflineAudioContext(1, Math.ceil(dec.duration * 16000), 16000), s = off.createBufferSource();
      s.buffer = dec; s.connect(off.destination); s.start();
      const mono = (await off.startRendering()).getChannelData(0);
      const wav = new Blob([wavBytes(mono, 16000)], { type: "audio/wav" });
      let peaks = Array.from({ length: 240 }, (_, i) => { let m = 0; const a = Math.floor((i * mono.length) / 240), b = Math.floor(((i + 1) * mono.length) / 240); for (let k = a; k < b; k++) m = Math.max(m, Math.abs(mono[k])); return m; });
      const mx = Math.max(...peaks) || 1;
      peaks = peaks.map((v) => v / mx);
      if (lastUrl) URL.revokeObjectURL(lastUrl);
      lastUrl = URL.createObjectURL(wav);
      close();
      setPhase("recorded");
      ev.onRecorded({ wav, url: lastUrl, seconds: dec.duration, peaks });
    } catch {
      close();
      setPhase("idle");
      ev.onError("This browser couldn't save the recording. Try again, or use another browser.");
    }
  }

  let last = performance.now(), clockT = 0, visible = true;
  const io = new IntersectionObserver(([e]) => (visible = e.isIntersecting)); io.observe(card);
  const loop = () => { const now = performance.now(), dt = Math.min(0.05, (now - last) / 1000); last = now; if (!visible) return; clockT += dt; sample(clockT); draw(clockT, dt); };
  gsap.ticker.add(loop);
  setPhase("idle");

  return {
    get phase() { return phase; },
    start, stop,
    setPhase,
    setResult(r: AnalyzeResponse | null) { result = r; },
    reset() { levels = []; result = null; setPhase("idle"); },
    destroy() { gsap.ticker.remove(loop); ro.disconnect(); io.disconnect(); stream?.getTracks().forEach((t) => t.stop()); void ac?.close(); if (lastUrl) URL.revokeObjectURL(lastUrl); },
  };
}
export type Recorder = ReturnType<typeof createRecorder>;

function wavBytes(f32: Float32Array, sr: number): ArrayBuffer {
  const n = f32.length, b = new ArrayBuffer(44 + n * 2), v = new DataView(b);
  const wr = (o: number, s: string) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  wr(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); wr(8, "WAVEfmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); wr(36, "data"); v.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, f32[i])) * 0x7fff, true);
  return b;
}
