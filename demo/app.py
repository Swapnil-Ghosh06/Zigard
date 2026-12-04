"""Gradio web demo for Zigard cloned-voice detection (Tasks A9 & A17).

Run from the repository root:
    uv run python demo/app.py
"""

from __future__ import annotations

import html
import math
from pathlib import Path

import gradio as gr

try:
    from demo.models import DEFAULT_MODEL_NAME, ModelStore, available_model_names
except ModuleNotFoundError:
    from models import DEFAULT_MODEL_NAME, ModelStore, available_model_names
from zigard.data.audio import ClipTooShortError
from zigard.predict import NoSpeechError, Prediction, Predictor, real_percent

REPO_ROOT = Path(__file__).resolve().parent.parent
FAVICON_PATH = REPO_ROOT / "docs" / "results" / "assets" / "zigard_favicon.png"

SAMPLE_REAL = REPO_ROOT / "data" / "raw" / "kathbath" / "hi" / "844424930324980-261-f.m4a"
SAMPLE_CLONED = REPO_ROOT / "data" / "raw" / "indicsynth" / "hi" / "train-00001-of-00107_00678.wav"

DISCLAIMER_TEXT = (
    "Research prototype for Hindi phone-call audio, not for real-world decisions. "
    "Built for Hindi: English and other languages, very short clips, and browser recordings give more 'unsure' results."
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

*, *::before, *::after {
    box-sizing: border-box;
}

html, body, .gradio-container {
    background: var(--zig-bg) !important;
    color: var(--zig-text) !important;
    font-family: var(--zig-sans) !important;
    overflow-x: hidden !important;
}

.gradio-container {
    max-width: 1080px !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding: 18px 16px 32px !important;
}

.gradio-container .main,
.gradio-container .app,
.gradio-container .contain {
    padding: 0 !important;
    margin: 0 !important;
    max-width: 100% !important;
}

.gradio-container .html-container {
    padding: 0 !important;
}

.gradio-container .block {
    background: transparent !important;
    border-color: var(--zig-border) !important;
    box-shadow: none !important;
}

.gradio-container .zig-workspace {
    gap: 20px !important;
    align-items: flex-start !important;
    flex-wrap: wrap !important;
}

.gradio-container .zig-sample-row,
.gradio-container .zig-sample-row > div {
    min-width: 0 !important;
}

.gradio-container .zig-audio-wrap {
    background: var(--zig-well) !important;
    border: 1px solid var(--zig-border) !important;
    border-radius: 4px !important;
    padding: 8px !important;
    width: 100% !important;
}

.gradio-container .zig-audio-wrap .wrap,
.gradio-container .zig-audio-wrap .upload-container {
    width: 100% !important;
    min-height: 148px !important;
    background: var(--zig-panel) !important;
    border: 1px dashed #2e2e2e !important;
    border-radius: 3px !important;
}

.gradio-container .zig-sample-row {
    gap: 8px !important;
    margin-top: 2px !important;
}

.gradio-container .zig-sample-btn {
    background: #141414 !important;
    border: 1px solid #262626 !important;
    border-radius: 4px !important;
    color: #e4e4e7 !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    padding: 8px 10px !important;
    min-height: 36px !important;
    box-shadow: none !important;
}

.gradio-container .zig-sample-btn:hover {
    background: #1c1c1c !important;
    border-color: #3f3f46 !important;
    color: #ffffff !important;
}

.gradio-container .zig-model-select .wrap,
.gradio-container .zig-model-select .wrap-inner,
.gradio-container .zig-model-select input {
    background: #141414 !important;
    border-color: #262626 !important;
    color: #e4e4e7 !important;
    border-radius: 4px !important;
    font-size: 0.80rem !important;
}

.gradio-container .zig-model-select label > span {
    font-size: 0.75rem !important;
    color: #a1a1aa !important;
}

.zig-hdr {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px 16px;
    padding-bottom: 16px;
    margin-bottom: 20px;
    border-bottom: 1px solid #1c1c1c;
}

.zig-hdr-left {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px 10px;
    min-width: 0;
}

.zig-bands-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
}

.zig-ledger-row {
    display: grid;
    grid-template-columns: 116px 1fr 68px;
    align-items: center;
    padding: 8px 2px;
    border-bottom: 1px solid #181818;
}

@media (max-width: 768px) {
    .gradio-container {
        padding: 14px 14px 28px !important;
    }
    .gradio-container .zig-workspace {
        flex-direction: column !important;
        gap: 14px !important;
    }
    .gradio-container .zig-workspace > div {
        width: 100% !important;
        max-width: 100% !important;
        flex: 1 1 100% !important;
    }
    .gradio-container .zig-audio-wrap .wrap,
    .gradio-container .zig-audio-wrap .upload-container {
        min-height: 120px !important;
    }
    .zig-hdr {
        margin-bottom: 14px;
        padding-bottom: 12px;
    }
    .zig-hdr-slash,
    .zig-hdr-sub {
        display: none;
    }
    .zig-bands-grid {
        grid-template-columns: 1fr;
        gap: 6px;
    }
    .zig-panel-pad {
        padding: 16px !important;
    }
    .zig-verdict-head {
        flex-direction: column !important;
        gap: 12px !important;
    }
    .zig-verdict-pct {
        text-align: left !important;
    }
    .zig-ledger-row {
        grid-template-columns: 96px 1fr 58px;
    }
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
    """Generate a compact monochrome halftone dot-matrix acoustic waveform SVG."""
    cols = 41
    rows = 15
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
                cx = 6 + c * 7
                cy = 6 + r * 6
                dots.append(f"<rect x='{cx}' y='{cy}' width='2.1' height='2.1' fill='{fill}'/>")
    w = 6 + cols * 7 + 4
    h = 6 + rows * 6 + 4
    return (
        f"<svg viewBox='0 0 {w} {h}' width='{w}' height='{h}' "
        "xmlns='http://www.w3.org/2000/svg' style='max-width:100%; height:auto; display:block;'>"
        f"{''.join(dots)}</svg>"
    )


def render_header_html(model_name: str = DEFAULT_MODEL_NAME) -> str:
    """Render responsive monochrome header with custom Zigard Split-Blade Z mark."""
    mark = (
        "<svg width='24' height='24' viewBox='0 0 256 256' fill='none' xmlns='http://www.w3.org/2000/svg' style='flex-shrink:0;'>"
        "<path d='M48 64H204L114 154H48V130H104L146 88H48V64Z' fill='#FAFAFA'/>"
        "<path d='M208 192H52L142 102H208V126H152L110 168H208V192Z' fill='#F59E0B'/>"
        "</svg>"
    )
    return (
        "<div class='zig-hdr'>"
        "<div class='zig-hdr-left'>"
        f"{mark}"
        "<span style='font-size: 1.04rem; font-weight: 600; letter-spacing: -0.02em; color: #fafafa;'>Zigard</span>"
        "<span class='zig-hdr-slash' style='color:#3f3f46;'>/</span>"
        "<span class='zig-hdr-sub' style='font-size: 0.85rem; color: #71717a;'>Hindi Phone-Call Voice Detector</span>"
        "</div>"
        "<span style='font-family: var(--zig-mono); font-size: 0.74rem; color: #71717a; white-space: nowrap;'>"
        f"{html.escape(model_name)} &middot; XLS-R 300M"
        "</span>"
        "</div>"
    )


def render_reference_footer_html() -> str:
    """Render full-width calibration bands and research notice below the workspace."""
    card = (
        "display:flex; align-items:center; justify-content:space-between; gap:10px; "
        "padding: 10px 12px; background: #0d0d0d; border: 1px solid #1c1c1c; border-radius: 4px;"
    )
    dot = "display:inline-block; width:7px; height:7px; border-radius:50%; margin-right:8px; flex-shrink:0;"
    mono = "font-family: var(--zig-mono); font-size: 0.74rem; color: #a1a1aa; white-space: nowrap;"
    return (
        "<div style='margin-top: 18px; padding-top: 16px; border-top: 1px solid #181818;'>"
        "<div style='font-size: 0.76rem; font-weight: 500; color: #71717a; margin-bottom: 8px;'>"
        "How verdicts are calibrated (against real Hindi phone calls of the same length)"
        "</div>"
        "<div class='zig-bands-grid'>"
        f"<div style='{card}'><span style='font-size:0.80rem; color:#e4e4e7; display:flex; align-items:center;'>"
        f"<span style='{dot} background:#22c55e;'></span>Likely real</span>"
        f"<span style='{mono}'>&lt; 90th pct</span></div>"
        f"<div style='{card}'><span style='font-size:0.80rem; color:#e4e4e7; display:flex; align-items:center;'>"
        f"<span style='{dot} background:#eab308;'></span>Unsure</span>"
        f"<span style='{mono}'>90 – 99th pct</span></div>"
        f"<div style='{card}'><span style='font-size:0.80rem; color:#e4e4e7; display:flex; align-items:center;'>"
        f"<span style='{dot} background:#ef4444;'></span>Likely cloned</span>"
        f"<span style='{mono}'>&ge; 99th pct</span></div>"
        "</div>"
        "<div style='margin-top: 10px; font-size: 0.75rem; line-height: 1.5; color: #52525b;'>"
        f"{html.escape(DISCLAIMER_TEXT)}"
        "</div>"
        "</div>"
    )


def render_placeholder_verdict(has_samples: bool = False) -> str:
    """Render guided 3-step walkthrough in the result panel before a recording is scored."""
    step_row = (
        "display:grid; grid-template-columns: 28px 1fr; gap: 10px; align-items: start; "
        "padding: 10px 0; border-top: 1px solid #181818;"
    )
    step_num = (
        "font-family: var(--zig-mono); font-size: 0.74rem; color: #71717a; padding-top: 2px;"
    )
    step1_desc = (
        "Drop a Hindi call recording (WAV, MP3, or M4A, &ge; 1 s) or click a sample clip on the left to test right away."
        if has_samples
        else "Drop a Hindi call recording (WAV, MP3, or M4A, &ge; 1 s) on the left to run an inspection."
    )
    return (
        "<div class='zig-panel-pad' style='box-sizing:border-box; width:100%; background:#0d0d0d; "
        "border: 1px solid #1f1f1f; border-radius: 4px; padding: 22px 24px;'>"
        "<div style='display:flex; flex-direction:column; align-items:center; text-align:center; padding-bottom: 16px;'>"
        f"<div style='margin-bottom: 14px;'>{_dithered_wave_svg()}</div>"
        "<div style='font-size: 0.98rem; font-weight: 600; color: #fafafa; letter-spacing: -0.015em;'>"
        "How Zigard inspects a recording</div>"
        "<div style='font-size: 0.80rem; color: #71717a; margin-top: 4px; max-width: 420px; line-height: 1.45;'>"
        "Three quick steps from raw phone audio to a calibrated authenticity timeline."
        "</div>"
        "</div>"
        f"<div style='{step_row}'>"
        f"<span style='{step_num}'>01</span>"
        "<div><div style='font-size:0.83rem; font-weight:500; color:#e4e4e7;'>Load audio</div>"
        f"<div style='font-size:0.78rem; color:#71717a; margin-top:2px; line-height:1.45;'>{step1_desc}</div></div>"
        "</div>"
        f"<div style='{step_row}'>"
        f"<span style='{step_num}'>02</span>"
        "<div><div style='font-size:0.83rem; font-weight:500; color:#e4e4e7;'>Scan 4-second speech windows</div>"
        "<div style='font-size:0.78rem; color:#71717a; margin-top:2px; line-height:1.45;'>"
        "Audio is standardised (16 kHz mono, 16-bit, ~6.7 kHz band-limit) and scored across 4 s windows; silent pauses are skipped."
        "</div></div>"
        "</div>"
        f"<div style='{step_row}'>"
        f"<span style='{step_num}'>03</span>"
        "<div><div style='font-size:0.83rem; font-weight:500; color:#e4e4e7;'>Review verdict &amp; suspicious ranges</div>"
        "<div style='font-size:0.78rem; color:#71717a; margin-top:2px; line-height:1.45;'>"
        "See the calibrated real-call percentile, a colour-coded call timeline, and the top 3 highest-scoring time spans."
        "</div></div>"
        "</div>"
        "</div>"
    )


def render_error_verdict(reason: str) -> str:
    """Render minimal flat error panel when a clip cannot be scored."""
    return (
        "<div class='zig-panel-pad' style='box-sizing:border-box; width:100%; background:#0d0d0d; "
        "border:1px solid #262626; border-radius:4px; padding: 22px;'>"
        "<div style='font-size: 0.80rem; font-weight: 500; color: #eab308; margin-bottom: 6px;'>"
        "Cannot score file</div>"
        f"<div style='font-size: 0.94rem; color: #fafafa;'>{html.escape(reason)}</div>"
        "<div style='font-size: 0.80rem; color: #71717a; margin-top: 8px;'>"
        "Provide a recording containing at least 1 second of audible speech."
        "</div>"
        "</div>"
    )


def render_verdict_html(p: Prediction, model_name: str = DEFAULT_MODEL_NAME) -> str:
    """Render flat editorial verdict section including the active model name."""
    theme = _VERDICT_THEME.get(p.verdict, _VERDICT_THEME["unsure"])
    total_s = p.windows[-1][1] if p.windows else 0.0
    n_total = len(p.windows)
    n_speech = sum(1 for _, _, s in p.windows if s is not None)
    pct_str = f"{p.percent:.1f}%" if p.percent < 99.95 else "~100%"

    return (
        "<div style='padding-bottom: 18px; border-bottom: 1px solid #1c1c1c;'>"
        "<div class='zig-verdict-head' style='display:flex; align-items:flex-start; justify-content:space-between; gap:16px;'>"
        "<div style='min-width:0;'>"
        "<div style='display:flex; flex-wrap:wrap; align-items:center; gap: 8px; margin-bottom: 6px;'>"
        "<span style='font-size: 0.76rem; color: #71717a;'>Assessment</span>"
        "<span style='font-family: var(--zig-mono); font-size: 0.70rem; color: #a1a1aa; "
        "padding: 1px 6px; border: 1px solid #262626; border-radius: 3px; background: #141414;'>"
        f"{html.escape(model_name)}</span>"
        "</div>"
        "<div style='display:flex; align-items:center; gap: 10px;'>"
        f"<span style='width:9px; height:9px; border-radius:2px; background:{theme['dot']}; flex-shrink:0;'></span>"
        f"<span style='font-size: clamp(1.45rem, 3.5vw, 1.8rem); font-weight: 600; letter-spacing: -0.025em; "
        f"color: #fafafa; line-height: 1.1;'>{theme['title']}</span>"
        "</div>"
        "<div style='font-family: var(--zig-mono); font-size: 0.74rem; color: #71717a; margin-top: 8px; line-height: 1.4;'>"
        f"{total_s:.1f} s &middot; {n_speech}/{n_total} speech windows &middot; peak {p.score:+.2f}"
        "</div>"
        "</div>"
        "<div class='zig-verdict-pct' style='text-align:right; flex-shrink:0;'>"
        "<div style='font-size: 0.76rem; color: #71717a; margin-bottom: 4px;'>Real-call percentile</div>"
        f"<div style='font-family: var(--zig-mono); font-size: clamp(1.45rem, 3.5vw, 1.8rem); font-weight: 600; "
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
        "<div style='padding: 16px 0; border-bottom: 1px solid #1c1c1c;'>"
        f"<div style='font-size: 0.81rem; color: #a1a1aa; margin-bottom: 12px; line-height: 1.4;'>{caption}</div>"
        "<div style='position: relative; width: 100%; height: 6px; background: #1e1e1e; border-radius: 2px;'>"
        f"<div style='width: {pct:.2f}%; height: 100%; background: {theme['bar']}; border-radius: 2px;'></div>"
        "<div style='position:absolute; left:90%; top:-3px; bottom:-3px; width:1px; background:#71717a;'></div>"
        "<div style='position:absolute; left:99%; top:-3px; bottom:-3px; width:1px; background:#d4d4d8;'></div>"
        "</div>"
        "<div style='display:flex; justify-content:space-between; font-family: var(--zig-mono); "
        "font-size: 0.71rem; color: #71717a; margin-top: 8px;'>"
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
            "<div class='zig-ledger-row'>"
            f"<span style='font-family: var(--zig-mono); font-size: 0.75rem; color: #d4d4d8; "
            f"font-variant-numeric: tabular-nums;'>{span_text}</span>"
            "<span style='display:inline-flex; align-items:center; gap: 7px; font-size: 0.77rem; color: #a1a1aa;'>"
            f"<span style='width:6px; height:6px; border-radius:50%; background:{color}; flex-shrink:0;'></span>"
            f"{wt['label']}</span>"
            f"<span style='font-family: var(--zig-mono); font-size: 0.74rem; color: #71717a; "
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
        "<div style='padding-top: 16px;'>"
        "<div style='display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; "
        "gap: 8px; margin-bottom: 10px;'>"
        "<span style='font-size: 0.80rem; color: #a1a1aa;'>Call timeline (4 s windows)</span>"
        "<div style='display:flex; flex-wrap:wrap; align-items:center; gap: 10px; font-size: 0.72rem; color: #71717a;'>"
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


def _render_warning_banner(warning: str | None) -> str:
    """Render a compact amber banner when model loading falls back to v1."""
    if not warning:
        return ""
    return (
        "<div style='padding: 9px 12px; margin-bottom: 10px; background: #141414; "
        "border: 1px solid #eab308; border-radius: 3px; font-size: 0.78rem; color: #fde68a;'>"
        f"{html.escape(warning)}</div>"
    )


def render_report_html(
    p: Prediction,
    cal: dict,
    model_name: str = DEFAULT_MODEL_NAME,
    warning: str | None = None,
) -> str:
    """Wrap optional fallback warning, verdict, percentile track, and segment ledger into one flat editorial panel."""
    return (
        "<div class='zig-panel-pad' style='box-sizing:border-box; width:100%; background:#0d0d0d; "
        "border: 1px solid #1f1f1f; border-radius: 4px; padding: 22px 24px;'>"
        f"{_render_warning_banner(warning)}"
        f"{render_verdict_html(p, model_name=model_name)}"
        f"{render_percent_bar_html(p)}"
        f"{render_timeline_html(p.windows, cal)}"
        "</div>"
    )


def score_audio(
    path: str | None,
    active_store: ModelStore | Predictor,
    model_name: str = DEFAULT_MODEL_NAME,
    has_samples: bool = False,
) -> tuple[str, str]:
    """Run Zigard prediction with the selected model (falling back cleanly to v1 on error)."""
    warning: str | None = None
    active_model = model_name
    if isinstance(active_store, Predictor):
        active_predictor = active_store
    else:
        active_predictor, active_model, warning = active_store.get(model_name)

    if not path:
        return _render_warning_banner(warning) + render_placeholder_verdict(has_samples=has_samples), active_model

    try:
        p = active_predictor(path)
    except (ClipTooShortError, NoSpeechError) as exc:
        return _render_warning_banner(warning) + render_error_verdict(str(exc)), active_model

    return render_report_html(p, active_predictor.cal, model_name=active_model, warning=warning), active_model


def build_demo(active_store: ModelStore | Predictor) -> gr.Blocks:
    """Construct the responsive monochrome Gradio interface with model picker and walkthrough."""
    has_real = SAMPLE_REAL.exists()
    has_cloned = SAMPLE_CLONED.exists()
    has_samples = has_real or has_cloned
    model_choices = (
        available_model_names(active_store.registry)
        if isinstance(active_store, ModelStore)
        else [DEFAULT_MODEL_NAME]
    )

    with gr.Blocks(title="Zigard — Cloned Voice Detector") as demo:
        header_out = gr.HTML(value=render_header_html(DEFAULT_MODEL_NAME))

        with gr.Row(equal_height=False, elem_classes=["zig-workspace"]):
            with gr.Column(scale=5, min_width=320):
                model_select = gr.Dropdown(
                    choices=model_choices,
                    value=DEFAULT_MODEL_NAME,
                    label="Model",
                    interactive=True,
                    elem_classes=["zig-model-select"],
                )
                gr.HTML(
                    value=(
                        "<div style='font-size: 0.80rem; font-weight: 500; color: #d4d4d8; margin: 4px 0 6px;'>"
                        "1. Audio clip <span style='color:#71717a; font-weight:400;'>(&ge; 1 s &middot; WAV, MP3, M4A)</span>"
                        "</div>"
                    )
                )
                audio_input = gr.Audio(
                    sources=["upload"],
                    type="filepath",
                    show_label=False,
                    elem_classes=["zig-audio-wrap"],
                )
                if has_samples:
                    gr.HTML(
                        value=(
                            "<div style='font-size: 0.75rem; color: #71717a; margin: 8px 0 4px;'>"
                            "Or load a sample Hindi call in one click:</div>"
                        )
                    )
                    with gr.Row(elem_classes=["zig-sample-row"]):
                        if has_real:
                            btn_real = gr.Button(
                                "Sample: Real Hindi call",
                                size="sm",
                                elem_classes=["zig-sample-btn"],
                            )
                            btn_real.click(
                                fn=lambda: str(SAMPLE_REAL),
                                inputs=None,
                                outputs=[audio_input],
                            )
                        if has_cloned:
                            btn_cloned = gr.Button(
                                "Sample: Cloned Hindi call",
                                size="sm",
                                elem_classes=["zig-sample-btn"],
                            )
                            btn_cloned.click(
                                fn=lambda: str(SAMPLE_CLONED),
                                inputs=None,
                                outputs=[audio_input],
                            )

            with gr.Column(scale=7, min_width=380):
                report_out = gr.HTML(
                    value=render_placeholder_verdict(has_samples=has_samples),
                    show_progress="minimal",
                )

        gr.HTML(value=render_reference_footer_html())

        def _on_update(path: str | None, selected_model: str):
            report_html, active_model = score_audio(
                path, active_store, model_name=selected_model, has_samples=has_samples
            )
            return (
                render_header_html(active_model),
                report_html,
                (gr.skip() if active_model == selected_model else active_model),
            )

        audio_input.change(
            fn=_on_update,
            inputs=[audio_input, model_select],
            outputs=[header_out, report_out, model_select],
        )
        model_select.change(
            fn=_on_update,
            inputs=[audio_input, model_select],
            outputs=[header_out, report_out, model_select],
        )

    return demo


model_store = ModelStore()
predictor = model_store.get(DEFAULT_MODEL_NAME)[0]
demo = build_demo(model_store)

if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Base(primary_hue="neutral", secondary_hue="neutral", neutral_hue="neutral"),
        css=CUSTOM_CSS,
        head=f"<style>{CUSTOM_CSS}</style>",
        footer_links=[],
        favicon_path=str(FAVICON_PATH) if FAVICON_PATH.exists() else None,
    )
