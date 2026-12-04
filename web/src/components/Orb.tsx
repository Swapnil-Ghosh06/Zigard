/* The orb on the page: WebGL sphere + "Real voice" / "Cloned voice" chips + drag hint.
   The seam can be dragged, or moved with the arrow keys when focused. Falls back to a still image without WebGL2. */
import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { createOrb, type OrbState } from "../gl/orb";
import { DEMO_ENVELOPE } from "../lib/demo";
import { Icon } from "./Icon";

interface Props {
  /** Called with the orb once it exists, so the page can animate intro/out. */
  onReady?: (orb: OrbState) => void;
  reveal?: number;
  chips?: boolean;
  className?: string;
  style?: React.CSSProperties;
  decorative?: boolean;
}

export function Orb({ onReady, reveal = 1, chips = true, className = "", style, decorative = false }: Props) {
  const stage = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const orb = useRef<OrbState | null>(null);
  const [fallback, setFallback] = useState(false);
  const [seamPct, setSeamPct] = useState(50);

  useEffect(() => {
    if (!canvas.current || !stage.current) return;
    // start the GPU work once the page is idle, so it never competes with the first paint
    let o: OrbState | null = null, gone = false;
    const make = () => {
      if (gone || !canvas.current || !stage.current) return;
      o = createOrb(canvas.current, { envelope: DEMO_ENVELOPE, host: stage.current, reveal });
      if (!o) { setFallback(true); return; }
      orb.current = o;
      onReady?.(o);
    };
    const idle = "requestIdleCallback" in window;
    const id = idle ? window.requestIdleCallback(make, { timeout: 1200 }) : window.setTimeout(make, 200);
    return () => {
      gone = true;
      if (idle) window.cancelIdleCallback(id); else clearTimeout(id);
      o?.destroy(); orb.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // keyboard focus stops the drift where the seam is, so the announced value matches the screen
  // and the first arrow press moves one step from there (not from the drift's moving target)
  const onFocus = () => {
    const o = orb.current;
    if (!o || o.user) return;
    o.user = true;
    o.seamTarget = o.seam;
    setSeamPct(Math.round(o.seam * 100));
  };

  const onKey = (e: KeyboardEvent) => {
    const o = orb.current;
    if (!o || (e.key !== "ArrowLeft" && e.key !== "ArrowRight")) return;
    e.preventDefault();
    o.user = true;
    o.seamTarget = Math.min(0.92, Math.max(0.08, o.seamTarget + (e.key === "ArrowLeft" ? -0.06 : 0.06)));
    setSeamPct(Math.round(o.seamTarget * 100));
  };

  const label = "A sphere that breathes with a real voice recording. The left side is drawn in characters for the real voice, the right side in red pixels for a cloned voice.";
  return (
    <div
      ref={stage}
      className={`orb-stage ${className}`}
      style={style}
      {...(decorative
        ? { "aria-hidden": true }
        : fallback
        ? { role: "img", "aria-label": label }
        : { role: "slider", tabIndex: 0, "aria-label": `${label} Use the left and right arrow keys to move the line between them.`, "aria-valuemin": 8, "aria-valuemax": 92, "aria-valuenow": seamPct, "aria-valuetext": `${seamPct}% real voice`, onKeyDown: onKey, onFocus })}
    >
      {fallback ? <div className="orb-still" aria-hidden="true" /> : <canvas ref={canvas} aria-hidden="true" />}
      {chips && (
        <>
          <span className="chip real" aria-hidden="true"><i />Real voice</span>
          <span className="chip clone" aria-hidden="true"><i />Cloned voice</span>
          <span className="drag-hint" aria-hidden="true"><Icon name="drag" />Drag to compare</span>
        </>
      )}
    </div>
  );
}
