"""Gradio web demo for Zigard cloned-voice detection (Task A9).

Run from the repository root:
    uv run python demo/app.py
"""

from __future__ import annotations

import html
import math
from pathlib import Path

import gradio as gr

from zigard.data.audio import ClipTooShortError
from zigard.predict import NoSpeechError, Prediction, Predictor, real_percent

DEFAULT_RUN_DIR = Path(__file__).resolve().parent.parent / "runs" / "2026-12-02-xlsr-head-v1"

DISCLAIMER_TEXT = (
    "Research prototype for Hindi phone-call audio, not for real-world decisions. "
    "About 1 in 8 real calls from unseen voices may be flagged; clips under 3 s are less reliable."
)

CUSTOM_CSS = """
:root, .dark {
    --zig-bg: #0a0a0a;
    --zig-panel: #0f0f0f;
    --zig-well: #141414;
    --zig-border: #242424;
    --zig-border-subtle: #1a1a1a;
    --zig-text: #fafafa;
    --zig-muted: #a1a1aa;
    --zig-dim: #71717a;
    --zig-sans: 'Inter', 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    --zig-mono: 'JetBrains Mono', 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}

html, body, .gradio-container {
    background: var(--zig-bg) !important;
    color: var(--zig-text) !important;
    font-family: var(--zig-sans) !important;
}

.gradio-container {
    max-width: 1040px !important;
    margin: 0 auto !important;
    padding: 28px 28px 40px !important;
}

.gradio-container .html-container {
    padding: 0 !important;
}

.gradio-container .block {
    background: transparent !important;
    border-color: var(--zig-border) !important;
    box-shadow: none !important;
}

.gradio-container .zig-audio-wrap {
    background: var(--zig-well) !important;
    border: 1px solid var(--zig-border) !important;
    border-radius: 4px !important;
    padding: 8px !important;
}

.gradio-container .zig-audio-wrap .wrap,
.gradio-container .zig-audio-wrap .upload-container {
    width: 100% !important;
    min-height: 152px !important;
    background: var(--zig-panel) !important;
    border: 1px dashed #2e2e2e !important;
    border-radius: 3px !important;
}

footer {
    display: none !important;
}
"""

_VERDICT_THEME = {
    "likely real": {"title": "Likely Real", "dot": "#22c55e", "bar": "#22c55e"},
    "unsure": {"title": "Unsure", "dot": "#eab308", "bar": "#eab308"},
    "likely cloned": {"title": "Likely Cloned", "dot": "#ef4444", "bar": "#ef4444"},
}

_WINDOW_THEME = {
    "not_speech": {"label": "Not speech", "color": "#52525b"},
    "real": {"label": "Likely real", "color": "#22c55e"},
    "unsure": {"label": "Unsure", "color": "#eab308"},
    "cloned": {"label": "Likely cloned", "color": "#ef4444"},
}


def classify_window(score: float | None, cal: dict) -> str:
    """Map one window score to 'not_speech', 'cloned', 'unsure', or 'real'."""
    if score is None:
        return "not_speech"
    if score >= cal["window_cloned_threshold"]:
        return "cloned"
    if score >= cal["window_unsure_threshold"]:
        return "unsure"
    return "real"


def _lerp_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> str:
    t = max(0.0, min(1.0, t))
    r = int(round(c1[0] + (c2[0] - c1[0]) * t))
    g = int(round(c1[1] + (c2[1] - c1[1]) * t))
    b = int(round(c1[2] + (c2[2] - c1[2]) * t))
    return f"#{r:02x}{g:02x}{b:02x}"


def score_to_color(score: float | None, cal: dict) -> str:
    """Map window score continuously from green (low) through amber to red (high); grey if None."""
    if score is None:
        return "#52525b"
    green = (34, 197, 94)    # #22c55e
    amber = (234, 179, 8)    # #eab308
    orange = (249, 115, 22)  # #f97316
    red = (239, 68, 68)      # #ef4444
    pct = real_percent(score, cal, n_windows=1)
    if pct <= 75.0:
        return _lerp_rgb(green, green, 0.0)
    if pct < 90.0:
        return _lerp_rgb(green, amber, (pct - 75.0) / 15.0)
    if pct < 99.0:
        return _lerp_rgb(amber, orange, (pct - 90.0) / 9.0)
    return _lerp_rgb(red, red, 0.0)


def format_mmss(seconds: float) -> str:
    """Format seconds as m:ss, keeping tenths when non-integer (e.g. 12.0 -> '0:12', 4.4 -> '0:04.4')."""
    s = max(0.0, float(seconds))
    if abs(s - round(s)) < 0.05:
        total = int(round(s))
        return f"{total // 60}:{total % 60:02d}"
    mins = int(s // 60)
    rem = s - mins * 60
    return f"{mins}:{rem:04.1f}"


def format_time_range(start_s: float, end_s: float) -> str:
    """Format a window span as 'm:ss–m:ss' (e.g. '0:12–0:16')."""
    return f"{format_mmss(start_s)}–{format_mmss(end_s)}"


def top_suspicious_windows(
    windows: list[tuple[float, float, float | None]],
    n: int = 3,
) -> list[tuple[float, float, float]]:
    """Return up to `n` highest-scoring speech windows, sorted descending by score."""
    scored = [(st, en, sc) for st, en, sc in windows if sc is not None]
    scored.sort(key=lambda item: item[2], reverse=True)
    return scored[:n]


def _dithered_wave_svg() -> str:
    """Generate a stark monochrome halftone dot-matrix acoustic waveform SVG."""
    cols = 49
    rows = 21
    mid = rows // 2
    dots: list[str] = []
    for c in range(cols):
        x_norm = (c / (cols - 1)) * 2.0 - 1.0
        env = math.exp(-2.6 * (x_norm ** 2)) * (
            0.55 + 0.45 * abs(math.sin(c * 0.48)) * math.cos(c * 0.19)
        )
        half_h = max(1, int(round(env * mid)))
        for r in range(mid - half_h, mid + half_h + 1):
            dist = abs(r - mid) / max(1, half_h)
            if (c + r) % 2 == 0 or dist < 0.45:
                fill = "#e4e4e7" if dist < 0.35 else ("#71717a" if dist < 0.72 else "#3f3f46")
                cx = 8 + c * 7
                cy = 8 + r * 6
                dots.append(f"<rect x='{cx}' y='{cy}' width='2.2' height='2.2' fill='{fill}'/>")
    w = 8 + cols * 7 + 4
    h = 8 + rows * 6 + 4
    return (
        f"<svg viewBox='0 0 {w} {h}' width='{w}' height='{h}' "
        "xmlns='http://www.w3.org/2000/svg' style='max-width:100%; height:auto; display:block;'>"
        f"{''.join(dots)}</svg>"
    )


def render_header_html() -> str:
    """Render minimal monochrome header echoing clean product craft."""
    mark = (
        "<svg width='24' height='24' viewBox='0 0 24 24' fill='none' xmlns='http://www.w3.org/2000/svg'>"
        "<circle cx='12' cy='12' r='9' stroke='#fafafa' stroke-width='2.2'/>"
        "<path d='M7 16L17 8' stroke='#fafafa' stroke-width='2.2' stroke-linecap='round'/>"
        "</svg>"
    )
    return (
        "<div style='display:flex; align-items:center; justify-content:space-between; "
        "padding-bottom: 18px; margin-bottom: 24px; border-bottom: 1px solid #1c1c1c;'>"
        "<div style='display:flex; align-items:center; gap: 11px;'>"
        f"{mark}"
        "<span style='font-size: 1.05rem; font-weight: 600; letter-spacing: -0.02em; color: #fafafa;'>Zigard</span>"
        "<span style='color:#3f3f46;'>/</span>"
        "<span style='font-size: 0.86rem; color: #71717a;'>Hindi Phone-Call Voice Detector</span>"
        "</div>"
        "<span style='font-family: var(--zig-mono); font-size: 0.75rem; color: #71717a;'>"
        "v1 · XLS-R 300M"
        "</span>"
        "</div>"
    )


def render_reference_html() -> str:
    """Render quiet flat operating thresholds and disclaimer below the audio input."""
    row = (
        "display:flex; align-items:center; justify-content:space-between; "
        "padding: 7px 0; font-size: 0.80rem; border-bottom: 1px solid #181818;"
    )
    dot = "display:inline-block; width:6px; height:6px; border-radius:50%; margin-right:9px;"
    mono = "font-family: var(--zig-mono); font-size: 0.75rem; color: #71717a; font-variant-numeric: tabular-nums;"
    return (
        "<div style='margin-top: 14px;'>"
        "<div style='font-size: 0.76rem; font-weight: 500; color: #71717a; margin-bottom: 6px;'>"
        "Calibration thresholds</div>"
        f"<div style='{row}'><span style='color:#d4d4d8;'><span style='{dot} background:#22c55e;'></span>Likely real</span>"
        f"<span style='{mono}'>&lt; 90%</span></div>"
        f"<div style='{row}'><span style='color:#d4d4d8;'><span style='{dot} background:#eab308;'></span>Unsure</span>"
        f"<span style='{mono}'>90 – 99%</span></div>"
        "<div style='display:flex; align-items:center; justify-content:space-between; padding: 7px 0; font-size: 0.80rem;'>"
        f"<span style='color:#d4d4d8;'><span style='{dot} background:#ef4444;'></span>Likely cloned</span>"
        f"<span style='{mono}'>&ge; 99%</span></div>"
        "<div style='margin-top: 14px; font-size: 0.76rem; line-height: 1.55; color: #52525b;'>"
        f"{html.escape(DISCLAIMER_TEXT)}"
        "</div>"
        "</div>"
    )


def render_placeholder_verdict() -> str:
    """Render monochrome halftone empty state panel."""
    return (
        "<div style='box-sizing:border-box; width:100%; min-height: 360px; "
        "background: #0d0d0d; border: 1px solid #1f1f1f; border-radius: 4px; "
        "padding: 36px 28px; display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center;'>"
        f"<div style='margin-bottom: 24px;'>{_dithered_wave_svg()}</div>"
        "<div style='font-size: 0.96rem; font-weight: 500; color: #e4e4e7; letter-spacing: -0.01em;'>"
        "Upload a recording to analyze</div>"
        "<div style='font-size: 0.81rem; color: #71717a; margin-top: 6px; max-width: 340px; line-height: 1.5;'>"
        "Scored in 4-second speech windows against calibrated real Hindi phone calls."
        "</div>"
        "</div>"
    )


def render_error_verdict(reason: str) -> str:
    """Render minimal flat error panel when a clip cannot be scored."""
    return (
        "<div style='box-sizing:border-box; width:100%; background:#0d0d0d; border:1px solid #262626; "
        "border-radius:4px; padding: 24px;'>"
        "<div style='font-size: 0.80rem; font-weight: 500; color: #eab308; margin-bottom: 6px;'>"
        "Cannot score file</div>"
        f"<div style='font-size: 0.95rem; color: #fafafa;'>{html.escape(reason)}</div>"
        "<div style='font-size: 0.80rem; color: #71717a; margin-top: 8px;'>"
        "Provide a recording containing at least 1 second of audible speech."
        "</div>"
        "</div>"
    )


def render_verdict_html(p: Prediction) -> str:
    """Render flat editorial verdict section."""
    theme = _VERDICT_THEME.get(p.verdict, _VERDICT_THEME["unsure"])
    total_s = p.windows[-1][1] if p.windows else 0.0
    n_total = len(p.windows)
    n_speech = sum(1 for _, _, s in p.windows if s is not None)
    pct_str = f"{p.percent:.1f}%" if p.percent < 99.95 else "~100%"

    return (
        "<div style='padding-bottom: 20px; border-bottom: 1px solid #1c1c1c;'>"
        "<div style='display:flex; align-items:flex-start; justify-content:space-between; gap:16px;'>"
        "<div>"
        "<div style='font-size: 0.76rem; color: #71717a; margin-bottom: 8px;'>Assessment</div>"
        "<div style='display:flex; align-items:center; gap: 11px;'>"
        f"<span style='width:9px; height:9px; border-radius:2px; background:{theme['dot']}; flex-shrink:0;'></span>"
        f"<span style='font-size: 1.85rem; font-weight: 600; letter-spacing: -0.025em; "
        f"color: #fafafa; line-height: 1.1;'>{theme['title']}</span>"
        "</div>"
        "<div style='font-family: var(--zig-mono); font-size: 0.74rem; color: #71717a; margin-top: 10px; white-space: nowrap;'>"
        f"{total_s:.1f} s &middot; {n_speech}/{n_total} speech windows &middot; peak {p.score:+.2f}"
        "</div>"
        "</div>"
        "<div style='text-align:right; flex-shrink:0;'>"
        "<div style='font-size: 0.76rem; color: #71717a; margin-bottom: 6px;'>Real-call percentile</div>"
        f"<div style='font-family: var(--zig-mono); font-size: 1.85rem; font-weight: 600; "
        f"letter-spacing: -0.03em; color: #fafafa; line-height: 1.1; font-variant-numeric: tabular-nums;'>"
        f"{pct_str}</div>"
        "</div>"
        "</div>"
        "</div>"
    )


def render_percent_bar_html(p: Prediction) -> str:
    """Render flat solid percentile bar with crisp threshold ticks (zero gradients)."""
    theme = _VERDICT_THEME.get(p.verdict, _VERDICT_THEME["unsure"])
    pct = max(0.0, min(100.0, float(p.percent)))
    caption = html.escape(
        f"More fake-sounding than ~{p.percent:.0f}% of real recordings this long"
    )
    return (
        "<div style='padding: 18px 0; border-bottom: 1px solid #1c1c1c;'>"
        f"<div style='font-size: 0.82rem; color: #a1a1aa; margin-bottom: 12px;'>{caption}</div>"
        "<div style='position: relative; width: 100%; height: 6px; background: #1e1e1e; border-radius: 2px;'>"
        f"<div style='width: {pct:.2f}%; height: 100%; background: {theme['bar']}; border-radius: 2px;'></div>"
        "<div style='position:absolute; left:90%; top:-3px; bottom:-3px; width:1px; background:#71717a;'></div>"
        "<div style='position:absolute; left:99%; top:-3px; bottom:-3px; width:1px; background:#d4d4d8;'></div>"
        "</div>"
        "<div style='display:flex; justify-content:space-between; font-family: var(--zig-mono); "
        "font-size: 0.72rem; color: #71717a; margin-top: 8px;'>"
        "<span>0%</span>"
        "<span>90% unsure &middot; 99% cloned</span>"
        "</div>"
        "</div>"
    )


def render_timeline_html(windows: list[tuple[float, float, float | None]], cal: dict) -> str:
    """Render one score-colored bar per 4 s window, top-3 suspicious ranges, and window ledger."""
    if not windows:
        return ""

    bars: list[str] = []
    rows: list[str] = []
    for start_s, end_s, score in windows:
        bucket = classify_window(score, cal)
        wt = _WINDOW_THEME[bucket]
        color = score_to_color(score, cal)
        dur = max(0.5, end_s - start_s)
        span_text = format_time_range(start_s, end_s)
        logit_text = "—" if score is None else f"{score:+.2f}"

        bars.append(
            f"<div title='{html.escape(span_text)} · {html.escape(wt['label'])} ({logit_text})' "
            f"style='flex: {dur:.2f} 1 0; height: 22px; background: {color}; border-radius: 2px;'></div>"
        )
        rows.append(
            "<div style='display:grid; grid-template-columns: 118px 1fr 72px; align-items:center; "
            "padding: 7px 2px; border-bottom: 1px solid #181818;'>"
            f"<span style='font-family: var(--zig-mono); font-size: 0.76rem; color: #d4d4d8; "
            f"font-variant-numeric: tabular-nums;'>{span_text}</span>"
            "<span style='display:inline-flex; align-items:center; gap: 8px; font-size: 0.78rem; color: #a1a1aa;'>"
            f"<span style='width:6px; height:6px; border-radius:50%; background:{color}; flex-shrink:0;'></span>"
            f"{wt['label']}</span>"
            f"<span style='font-family: var(--zig-mono); font-size: 0.75rem; color: #71717a; "
            f"text-align:right; font-variant-numeric: tabular-nums;'>{logit_text}</span>"
            "</div>"
        )

    top_ranges = top_suspicious_windows(windows, n=3)
    if top_ranges:
        top_items = []
        for idx, (st, en, sc) in enumerate(top_ranges, start=1):
            c = score_to_color(sc, cal)
            rng = format_time_range(st, en)
            top_items.append(
                "<div style='display:flex; align-items:center; gap: 6px; "
                "font-family: var(--zig-mono); font-size: 0.74rem; color: #e4e4e7; white-space: nowrap;'>"
                f"<span style='color:#71717a;'>#{idx}</span>"
                f"<span style='width:6px; height:6px; border-radius:50%; background:{c}; flex-shrink:0;'></span>"
                f"<span>{rng}</span>"
                f"<span style='color:#71717a;'>({sc:+.2f})</span>"
                "</div>"
            )
        top_html = (
            "<div style='padding: 10px 12px; margin-bottom: 12px; background: #121212; "
            "border: 1px solid #1e1e1e; border-radius: 3px;'>"
            "<div style='font-size: 0.74rem; font-weight: 500; color: #a1a1aa; margin-bottom: 7px;'>"
            "Most suspicious ranges</div>"
            "<div style='display:flex; flex-wrap:wrap; gap: 8px 16px;'>"
            f"{''.join(top_items)}</div>"
            "</div>"
        )
    else:
        top_html = ""

    total_s = windows[-1][1]
    legend_dot = "display:inline-block; width:7px; height:7px; border-radius:2px; margin-right:5px;"
    return (
        "<div style='padding-top: 18px;'>"
        "<div style='display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; "
        "gap: 8px; margin-bottom: 10px;'>"
        "<span style='font-size: 0.80rem; color: #a1a1aa;'>Call timeline (4 s windows)</span>"
        "<div style='display:flex; align-items:center; gap: 12px; font-size: 0.72rem; color: #71717a;'>"
        f"<span><span style='{legend_dot} background:#22c55e;'></span>Low</span>"
        f"<span><span style='{legend_dot} background:#eab308;'></span>Mid</span>"
        f"<span><span style='{legend_dot} background:#ef4444;'></span>High</span>"
        f"<span><span style='{legend_dot} background:#52525b;'></span>Skipped</span>"
        "</div>"
        "</div>"
        "<div style='display:flex; gap: 3px; width: 100%; margin-bottom: 6px;'>"
        f"{''.join(bars)}</div>"
        "<div style='display:flex; justify-content:space-between; font-family: var(--zig-mono); "
        "font-size: 0.71rem; color: #71717a; margin-bottom: 12px;'>"
        f"<span>0:00</span><span>{format_mmss(total_s)}</span>"
        "</div>"
        f"{top_html}"
        "<div style='display:flex; flex-direction:column; border-top: 1px solid #181818;'>"
        f"{''.join(rows)}</div>"
        "</div>"
    )


def render_report_html(p: Prediction, cal: dict) -> str:
    """Wrap verdict, percentile track, and segment ledger into one flat editorial panel."""
    return (
        "<div style='box-sizing:border-box; width:100%; background:#0d0d0d; "
        "border: 1px solid #1f1f1f; border-radius: 4px; padding: 24px 26px;'>"
        f"{render_verdict_html(p)}"
        f"{render_percent_bar_html(p)}"
        f"{render_timeline_html(p.windows, cal)}"
        "</div>"
    )


def score_audio(path: str | None, active_predictor: Predictor) -> str:
    """Run Zigard prediction on an uploaded audio file and return the report HTML."""
    if not path:
        return render_placeholder_verdict()
    try:
        p = active_predictor(path)
    except (ClipTooShortError, NoSpeechError) as exc:
        return render_error_verdict(str(exc))

    return render_report_html(p, active_predictor.cal)


def build_demo(active_predictor: Predictor) -> gr.Blocks:
    """Construct the stark monochrome two-column Gradio interface."""
    with gr.Blocks(title="Zigard — Cloned Voice Detector") as demo:
        gr.HTML(value=render_header_html())

        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=290):
                gr.HTML(
                    value=(
                        "<div style='font-size: 0.80rem; font-weight: 500; color: #d4d4d8; margin-bottom: 6px;'>"
                        "Audio clip <span style='color:#71717a; font-weight:400;'>(&ge; 1 s · WAV, MP3, M4A)</span>"
                        "</div>"
                    )
                )
                audio_input = gr.Audio(
                    sources=["upload"],
                    type="filepath",
                    show_label=False,
                    elem_classes=["zig-audio-wrap"],
                )
                gr.HTML(value=render_reference_html())

            with gr.Column(scale=7, min_width=380):
                report_out = gr.HTML(
                    value=render_placeholder_verdict(),
                    show_progress="minimal",
                )

        audio_input.change(
            fn=lambda path: score_audio(path, active_predictor),
            inputs=[audio_input],
            outputs=[report_out],
        )

    return demo


predictor = Predictor.from_run(DEFAULT_RUN_DIR)
demo = build_demo(predictor)

if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Base(primary_hue="neutral", secondary_hue="neutral", neutral_hue="neutral"),
        css=CUSTOM_CSS,
        footer_links=[],
    )
