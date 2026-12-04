/* The verdict card: square + headline, Hindi line, reason, and the call strip (waveform, 4-second bands, playhead).
   The service's text is shown word for word. Colours mean only real / slightly unusual / machine-made. */
import { forwardRef, useMemo, type KeyboardEvent } from "react";
import { formatClock } from "../lib/audio";
import { LEVEL_WORDS, VERDICT_HINDI } from "../lib/copy";
import { REDUCED, gsap } from "../lib/motion";
import type { AnalyzeResponse, PeakPair, SuspiciousRange } from "../lib/types";

const LEVEL_VAR = { real: "--real", unsure: "--unsure", cloned: "--cloned", silence: "--rule" } as const;
const VERDICT_VAR = { likely_real: "--real", unsure: "--unsure", likely_cloned: "--cloned" } as const;

/** PeakPair[] (min, max) or plain loudness values -> ~`n` loudness bars in 0..1. */
export function toBars(peaks: PeakPair[] | number[] | null, n = 220): number[] {
  if (!peaks || !peaks.length) return [];
  const v = (peaks as Array<PeakPair | number>).map((p) => (Array.isArray(p) ? Math.max(Math.abs(p[0]), Math.abs(p[1])) : p));
  const cols = Math.min(n, v.length), out: number[] = [];
  for (let i = 0; i < cols; i++) {
    const a = Math.floor((i * v.length) / cols), b = Math.max(a + 1, Math.floor(((i + 1) * v.length) / cols));
    let m = 0;
    for (let k = a; k < b; k++) m = Math.max(m, v[k]);
    out.push(m);
  }
  const mx = Math.max(...out) || 1;
  return out.map((x) => x / mx);
}

interface Props {
  result: AnalyzeResponse;
  bars: number[];
  compact?: boolean;
  currentTime?: number;
  showPlayhead?: boolean;
  onSeek?: (seconds: number) => void;
}

export const ResultCard = forwardRef<HTMLDivElement, Props>(function ResultCard({ result, bars, compact = false, currentTime = 0, showPlayhead = false, onSeek }, ref) {
  const total = Math.max(result.seconds, ...result.timeline.map((w) => w.end_s), 0.01);
  const bw = 1000 / Math.max(1, bars.length);
  const rects = useMemo(() => bars.map((v, i) => { const h = Math.max(3, v * 96); return <rect key={i} x={(i * bw + bw * 0.22).toFixed(2)} y={(50 - h / 2).toFixed(2)} width={(bw * 0.56).toFixed(2)} height={h.toFixed(2)} rx="1" />; }), [bars, bw]);
  const flagged = result.suspicious;
  const description = flagged.length
    ? `Call strip from 0:00 to ${formatClock(total)}. ${flagged.map((s: SuspiciousRange) => `${s.label} ${LEVEL_WORDS[s.level]}`).join("; ")}.`
    : `Call strip from 0:00 to ${formatClock(total)}. Every part sounded real.`;

  const seekAt = (clientX: number, el: HTMLElement) => {
    if (!onSeek) return;
    const r = el.getBoundingClientRect();
    onSeek(Math.min(1, Math.max(0, (clientX - r.left) / r.width)) * total);
  };
  const onKey = (e: KeyboardEvent) => {
    if (!onSeek) return;
    const step = { ArrowLeft: -4, ArrowRight: 4 } as Record<string, number>;
    if (e.key in step) { e.preventDefault(); onSeek(Math.min(total, Math.max(0, currentTime + step[e.key]))); }
    else if (e.key === "Home") { e.preventDefault(); onSeek(0); }
    else if (e.key === "End") { e.preventDefault(); onSeek(total); }
  };

  return (
    <div className="result" data-verdict={result.verdict} ref={ref}>
      <div className="verdict-row">
        <span className="verdict-sq" style={{ background: `var(${VERDICT_VAR[result.verdict]})` }} aria-hidden="true" />
        <p className="verdict-head">{result.headline}</p>
      </div>
      <p className="verdict-hi" lang="hi">{VERDICT_HINDI[result.verdict]}</p>
      <p className="reason">{result.reason}</p>
      <div className="callstrip">
        <div
          className={`wave${onSeek ? " seekable" : ""}`}
          role={onSeek ? "slider" : "img"}
          tabIndex={onSeek ? 0 : undefined}
          aria-label={description}
          aria-valuemin={onSeek ? 0 : undefined}
          aria-valuemax={onSeek ? Math.round(total) : undefined}
          aria-valuenow={onSeek ? Math.round(currentTime) : undefined}
          aria-valuetext={onSeek ? formatClock(currentTime) : undefined}
          onClick={onSeek ? (e) => seekAt(e.clientX, e.currentTarget) : undefined}
          onKeyDown={onSeek ? onKey : undefined}
        >
          <svg viewBox="0 0 1000 100" preserveAspectRatio="none" aria-hidden="true">{rects}</svg>
          <div className="bands" aria-hidden="true">
            {result.timeline.map((w, i, a) => {
              const st = i ? Math.max(w.start_s, a[i - 1].end_s) : w.start_s;
              return <b key={i} style={{ marginLeft: i ? 0 : `${((st / total) * 100).toFixed(2)}%`, width: `${(((w.end_s - st) / total) * 100).toFixed(2)}%`, background: `var(${LEVEL_VAR[w.level]})` }} data-level={w.level} />;
            })}
          </div>
          <div className="playhead" aria-hidden="true" style={{ left: `${Math.min(100, (currentTime / total) * 100)}%`, opacity: showPlayhead ? 1 : 0 }} />
        </div>
        <div className="times"><span>0:00</span><span>{formatClock(total)}</span></div>
        {!compact && (
          <div className="legend">
            <span><i style={{ background: "var(--real)" }} />{LEVEL_WORDS.real}</span>
            <span><i style={{ background: "var(--unsure)" }} />{LEVEL_WORDS.unsure}</span>
            <span><i style={{ background: "var(--cloned)" }} />{LEVEL_WORDS.cloned}</span>
          </div>
        )}
      </div>
    </div>
  );
});

/** Animate a card in: square pops, text rises, the strip draws left to right, bands grow, flagged bands pulse once. */
const running = new WeakMap<HTMLElement, gsap.core.Timeline>();
/** Safe to call again on the same card: the previous run is stopped and every value animates to an explicit end. */
export function animateCard(root: HTMLElement | null, delay = 0): gsap.core.Timeline {
  if (!root || REDUCED) return gsap.timeline();
  running.get(root)?.kill();
  const sq = root.querySelector(".verdict-sq"), text = root.querySelectorAll(".verdict-head, .verdict-hi, .reason");
  const svg = root.querySelector(".wave svg"), bands = root.querySelectorAll<HTMLElement>(".bands b");
  const tl = gsap.timeline({ delay });
  tl.fromTo(sq, { scale: 0, rotate: -45 }, { scale: 1, rotate: 0, duration: 0.6, ease: "back.out(2.4)" })
    .fromTo(text, { y: 16, opacity: 0 }, { y: 0, opacity: 1, stagger: 0.07, duration: 0.8, ease: "expo.out" }, "-=.45")
    .fromTo(svg, { clipPath: "inset(0 100% 0 0)" }, { clipPath: "inset(0 0% 0 0)", duration: 1.1, ease: "power2.inOut" }, "-=.5")
    .fromTo(bands, { scaleX: 0, scaleY: 1 }, { scaleX: 1, scaleY: 1, transformOrigin: "left center", stagger: 0.12, duration: 0.5, ease: "expo.out" }, "-=.6");
  const flagged = [...bands].filter((b) => b.dataset.level === "cloned" || b.dataset.level === "unsure");
  if (flagged.length) tl.to(flagged, { scaleY: 2.2, transformOrigin: "50% 100%", duration: 0.18, yoyo: true, repeat: 1, ease: "power2.out" }, "-=.1");
  running.set(root, tl);
  return tl;
}
