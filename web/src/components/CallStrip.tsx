import { useEffect, useMemo, useRef, useState } from "react";
import { formatClock, resamplePeaks } from "../audio";
import { LEVEL_WORDS } from "../sampleData";
import type { PeakPair, SuspiciousRange, TimelineSegment } from "../types";

interface CallStripProps {
  seconds: number;
  timeline: TimelineSegment[];
  suspicious?: SuspiciousRange[];
  peaks: PeakPair[] | null;
  currentTime?: number;
  showPlayhead?: boolean;
  interactive?: boolean;
  animate?: boolean;
  onSeek?: (seconds: number) => void;
}

function chooseTickStep(totalSeconds: number): number {
  if (totalSeconds <= 12) return 1;
  if (totalSeconds <= 24) return 2;
  if (totalSeconds <= 60) return 5;
  if (totalSeconds <= 150) return 10;
  return 30;
}

export function CallStrip({
  seconds,
  timeline,
  suspicious = [],
  peaks,
  currentTime = 0,
  showPlayhead = false,
  interactive = true,
  animate = false,
  onSeek,
}: CallStripProps) {
  const frameRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [size, setSize] = useState<{ width: number; height: number }>({
    width: 720,
    height: 150,
  });

  const maxTimelineEnd = useMemo(
    () => timeline.reduce((mx, seg) => Math.max(mx, seg.end_s), 0),
    [timeline],
  );
  const totalSeconds = Math.max(seconds, maxTimelineEnd, 0.01);

  useEffect(() => {
    const el = frameRef.current;
    if (!el) return;

    const update = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setSize({
          width: Math.round(rect.width),
          height: Math.round(rect.height),
        });
      }
    };

    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const { width, height } = size;
    if (width <= 0 || height <= 0) return;

    const dpr = Math.max(1, window.devicePixelRatio || 1);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const waveAreaH = height - 8;
    const midY = waveAreaH / 2;
    const maxAmp = Math.max(6, waveAreaH * 0.44);

    // Subtle centerline
    ctx.fillStyle = "#D8DBD5";
    ctx.fillRect(0, Math.round(midY), width, 1);

    // Second ticks along the bottom edge of the waveform frame
    const tickStep = chooseTickStep(totalSeconds);
    ctx.fillStyle = "#D8DBD5";
    for (let t = tickStep; t < totalSeconds - tickStep * 0.25; t += tickStep) {
      const x = Math.round((t / totalSeconds) * width);
      ctx.fillRect(x, height - 6, 1, 6);
    }

    if (!peaks || peaks.length === 0) {
      return;
    }

    const stepPx = 2;
    const cols = Math.max(1, Math.floor(width / stepPx));
    const sampled = resamplePeaks(peaks, cols);

    ctx.fillStyle = "#565C66";
    for (let i = 0; i < sampled.length; i += 1) {
      const [mn, mx] = sampled[i];
      const top = midY - Math.max(0.02, Math.abs(mx)) * maxAmp;
      const bottom = midY + Math.max(0.02, Math.abs(mn)) * maxAmp;
      const barH = Math.max(1.5, bottom - top);
      ctx.fillRect(i * stepPx, top, 1.25, barH);
    }
  }, [peaks, size, totalSeconds]);

  const placedFlags = useMemo(() => {
    if (suspicious.length === 0) return [];
    const minSeparationPct = size.width < 520 ? 34 : 22;
    const placed: Array<
      SuspiciousRange & { centerPct: number; align: "left" | "center" | "right" }
    > = [];

    for (const item of suspicious) {
      const mid = (item.start_s + item.end_s) / 2;
      const rawPct = Math.max(0, Math.min(100, (mid / totalSeconds) * 100));
      if (placed.some((p) => Math.abs(p.centerPct - rawPct) < minSeparationPct)) {
        continue;
      }
      const align = rawPct < 16 ? "left" : rawPct > 84 ? "right" : "center";
      placed.push({ ...item, centerPct: rawPct, align });
    }
    return placed;
  }, [suspicious, totalSeconds, size.width]);

  const srDescription = useMemo(() => {
    if (suspicious.length === 0) {
      return `Recording waveform from 0:00 to ${formatClock(totalSeconds)}. All parts sound real.`;
    }
    const parts = suspicious.map((s) => `${s.label} ${LEVEL_WORDS[s.level]}`).join("; ");
    return `Recording waveform from 0:00 to ${formatClock(totalSeconds)}. Flagged parts: ${parts}. Rest of the recording sounds real.`;
  }, [suspicious, totalSeconds]);

  const seekFromClientX = (clientX: number) => {
    if (!interactive || !onSeek || !frameRef.current) return;
    const rect = frameRef.current.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
    onSeek(ratio * totalSeconds);
  };

  const playheadPct = Math.min(100, Math.max(0, (currentTime / totalSeconds) * 100));

  return (
    <div className={animate ? "call-strip call-strip-animate" : "call-strip"}>
      {placedFlags.length > 0 && (
        <div className="strip-flags" aria-hidden="true">
          {placedFlags.map((flag, idx) => (
            <span
              key={`${flag.label}-${idx}`}
              className={`strip-flag-label flag-${flag.level} flag-align-${flag.align}`}
              style={{ left: `${flag.centerPct}%` }}
            >
              <span className="strip-flag-time">{flag.label}</span>{" "}
              <span className="strip-flag-word">{LEVEL_WORDS[flag.level]}</span>
            </span>
          ))}
        </div>
      )}

      <div
        className={interactive ? "strip-box strip-interactive" : "strip-box"}
        tabIndex={interactive ? 0 : undefined}
        role={interactive ? "slider" : "img"}
        aria-label={srDescription}
        aria-valuemin={interactive ? 0 : undefined}
        aria-valuemax={interactive ? Math.round(totalSeconds) : undefined}
        aria-valuenow={interactive ? Math.round(currentTime) : undefined}
        onClick={(e) => {
          if (!interactive) return;
          seekFromClientX(e.clientX);
        }}
        onKeyDown={(e) => {
          if (!interactive || !onSeek) return;
          if (e.key === "ArrowLeft") {
            e.preventDefault();
            onSeek(Math.max(0, currentTime - 4));
          } else if (e.key === "ArrowRight") {
            e.preventDefault();
            onSeek(Math.min(totalSeconds, currentTime + 4));
          } else if (e.key === "Home") {
            e.preventDefault();
            onSeek(0);
          } else if (e.key === "End") {
            e.preventDefault();
            onSeek(totalSeconds);
          }
        }}
      >
        <div ref={frameRef} className="strip-wave-wrap">
          <canvas ref={canvasRef} className="strip-wave-canvas" />
        </div>

        <div className="strip-band" aria-hidden="true">
          {timeline.map((seg, idx) => {
            if (seg.level === "silence") return null;
            const leftPct = Math.max(0, Math.min(100, (seg.start_s / totalSeconds) * 100));
            const widthPct = Math.max(
              0,
              Math.min(100 - leftPct, ((seg.end_s - seg.start_s) / totalSeconds) * 100),
            );
            return (
              <div
                key={`${idx}-${seg.start_s}-${seg.end_s}`}
                className={`strip-band-seg seg-${seg.level}`}
                style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
              />
            );
          })}
        </div>

        {interactive && showPlayhead && (
          <div
            className="strip-playhead"
            style={{ left: `${playheadPct}%` }}
            aria-hidden="true"
          />
        )}
      </div>

      <div className="strip-times">
        <span>0:00</span>
        <span>{formatClock(totalSeconds)}</span>
      </div>
    </div>
  );
}
