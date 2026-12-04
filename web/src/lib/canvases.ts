/* Small canvas illustrations: dithered scan, listening animation, footer dot field, pixel brand mark. */
import { COLOURS_EVENT, REDUCED, cssVar, gsap } from "./motion";
import { formatClock } from "./audio";

const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];

export interface Scan { heard: number; draw(): void; destroy(): void }

/** Dithered scan of a waveform; `heard` 0..1 turns heard columns into `heardColour` pixels. */
export function createScan(canvas: HTMLCanvasElement, peaks: number[], opts: { idle?: string; heardColour?: string } = {}): Scan {
  const x = canvas.getContext("2d")!;
  const st = { heard: 0 } as Scan;
  function draw() {
    const d = Math.min(devicePixelRatio, 2), r = canvas.getBoundingClientRect();
    if (!r.width) return;
    if (canvas.width !== Math.round(r.width * d)) { canvas.width = Math.round(r.width * d); canvas.height = Math.round(r.height * d); }
    x.setTransform(d, 0, 0, d, 0, 0);
    x.clearRect(0, 0, r.width, r.height);
    const s = r.width < 400 ? 6 : 7, cols = Math.floor(r.width / s), rows = Math.floor(r.height / s);
    const idle = opts.idle || cssVar("--ink-3"), hc = opts.heardColour || cssVar("--cloned");
    for (let c = 0; c < cols; c++) {
      const v = peaks[Math.floor((c / cols) * peaks.length)], heard = c / cols < st.heard;
      for (let rr = 0; rr < rows; rr++) {
        const dd = Math.abs(rr - rows / 2 + 0.5) / (rows / 2), lum = v * (1.05 - dd);
        if (lum <= BAYER[(rr % 4) * 4 + (c % 4)] / 16 + 0.05) continue;
        x.fillStyle = heard ? hc : idle;
        x.globalAlpha = heard ? 0.95 : 0.55;
        x.fillRect(c * s + 0.5, rr * s + 0.5, s - 1.5, s - 1.5);
      }
    }
    x.globalAlpha = 1;
  }
  const ro = new ResizeObserver(draw);
  ro.observe(canvas);
  addEventListener(COLOURS_EVENT, draw);
  st.draw = draw;
  st.destroy = () => { ro.disconnect(); removeEventListener(COLOURS_EVENT, draw); };
  draw();
  return st;
}

/** Listening: a row of characters scanned in 4-second pieces; loops until `stop()`. */
export function createListening(canvas: HTMLCanvasElement, envelope: number[], onLabel: (text: string) => void, seconds = 0): { stop(): void } {
  const x = canvas.getContext("2d")!;
  const RAMP = " .:-=+*#%@";
  const cycle = REDUCED ? 1e9 : 2.6;
  let alive = true;
  const t0 = performance.now();
  const tick = () => {
    if (!alive) return;
    const d = Math.min(devicePixelRatio, 2), r = canvas.getBoundingClientRect();
    if (canvas.width !== Math.round(r.width * d)) { canvas.width = Math.round(r.width * d); canvas.height = Math.round(r.height * d); }
    x.setTransform(d, 0, 0, d, 0, 0);
    const p = REDUCED ? 0.5 : (((performance.now() - t0) / 1000) % cycle) / cycle;
    const cols = Math.floor(r.width / 10), rows = Math.floor(r.height / 16), head = p * cols;
    x.clearRect(0, 0, r.width, r.height);
    x.font = `500 14px "Geist Mono Variable", ui-monospace, monospace`;
    x.textAlign = "center"; x.textBaseline = "middle";
    const ink = cssVar("--ink"), ink3 = cssVar("--ink-3"), acc = cssVar("--accent");
    for (let c = 0; c < cols; c++) {
      const v = envelope[Math.floor((c / cols) * envelope.length)], hgt = v * rows * 0.5, done = c < head, near = Math.abs(c - head) < 2;
      for (let rr = 0; rr < rows; rr++) {
        const dd = Math.abs(rr - rows / 2 + 0.5);
        if (dd > hgt) continue;
        const lum = 1 - dd / (hgt + 0.01);
        x.fillStyle = near ? acc : done ? ink : ink3;
        x.globalAlpha = done ? 0.35 + 0.65 * lum : 0.25;
        x.fillText(RAMP[Math.min(9, 1 + Math.floor(lum * 9))], c * 10 + 5, rr * 16 + 8);
      }
    }
    x.globalAlpha = 1;
    if (seconds > 0) {
      const s0 = Math.min(Math.max(0, seconds - 4), Math.floor((p * seconds) / 4) * 4);
      onLabel(`Listening to ${formatClock(s0)} to ${formatClock(Math.min(seconds, s0 + 4))}`);
    }
    if (!REDUCED) requestAnimationFrame(tick);
  };
  tick();
  return { stop: () => { alive = false; } };
}

/** Dot field above the footer: drifts, and parts around the pointer. */
export function createDots(canvas: HTMLCanvasElement): () => void {
  const x = canvas.getContext("2d")!;
  let w = 0, h = 0, visible = false;
  let ptr: { x: number; y: number } | null = null;
  const resize = () => { const r = canvas.getBoundingClientRect(), d = Math.min(devicePixelRatio, 2); w = r.width; h = r.height; canvas.width = w * d; canvas.height = h * d; x.setTransform(d, 0, 0, d, 0, 0); };
  const ro = new ResizeObserver(resize); ro.observe(canvas); resize();
  const io = new IntersectionObserver(([e]) => (visible = e.isIntersecting)); io.observe(canvas);
  const host = canvas.parentElement!;
  const move = (e: PointerEvent) => { const r = canvas.getBoundingClientRect(); ptr = { x: e.clientX - r.left, y: e.clientY - r.top }; };
  const leave = () => (ptr = null);
  host.addEventListener("pointermove", move); host.addEventListener("pointerleave", leave);
  const draw = (t: number) => {
    if (!visible) return;
    x.clearRect(0, 0, w, h);
    const ink = cssVar("--ink-3"), acc = cssVar("--accent"), g = 14;
    for (let y = g / 2; y < h; y += g) for (let xx = g / 2; xx < w; xx += g) {
      const wv = Math.sin(xx * 0.012 + t * 0.7) * Math.cos(y * 0.03 - t * 0.5) + Math.sin((xx + y) * 0.008 - t * 0.4);
      let s = 0.6 + 0.9 * Math.max(0, wv), ox = 0, oy = 0, hot = false;
      if (ptr) { const dx = xx - ptr.x, dy = y - ptr.y, d = Math.hypot(dx, dy); if (d < 110) { const k = 1 - d / 110; ox = (dx / (d || 1)) * k * 14; oy = (dy / (d || 1)) * k * 14; s += k * 1.4; hot = k > 0.35; } }
      x.fillStyle = hot ? acc : ink;
      x.globalAlpha = hot ? 0.9 : 0.18 + 0.32 * Math.max(0, wv);
      x.fillRect(xx + ox - s / 2, y + oy - s / 2, s, s);
    }
    x.globalAlpha = 1;
  };
  const tick = (t: number) => draw(REDUCED ? 0 : t);
  gsap.ticker.add(tick);
  return () => { gsap.ticker.remove(tick); ro.disconnect(); io.disconnect(); host.removeEventListener("pointermove", move); host.removeEventListener("pointerleave", leave); };
}

/** The pixel brand mark: a tiny equaliser. */
export function createBrandMark(canvas: HTMLCanvasElement): () => void {
  const x = canvas.getContext("2d")!;
  let last = -1;
  const draw = (t: number) => {
    x.clearRect(0, 0, 8, 8);
    x.fillStyle = cssVar("--paper");
    for (let i = 0; i < 4; i++) { const hh = REDUCED ? [3, 6, 4, 5][i] : 2 + Math.round((0.5 + 0.5 * Math.sin(t * 4.2 + i * 1.7)) * 5); x.fillRect(i * 2, 8 - hh, 1, hh); }
  };
  const tick = (t: number) => { if (t - last > 0.09) { last = t; draw(t); } };
  draw(0);
  if (REDUCED) { addEventListener(COLOURS_EVENT, () => draw(0)); return () => {}; }
  gsap.ticker.add(tick);
  return () => gsap.ticker.remove(tick);
}
