"""Gradio web demo for Zigard cloned-voice detection (Task A9).

Run from the repository root:
    uv run python demo/app.py
"""

from __future__ import annotations

import html
from pathlib import Path

import gradio as gr

from zigard.data.audio import ClipTooShortError
from zigard.predict import NoSpeechError, Prediction, Predictor

DEFAULT_RUN_DIR = Path(__file__).resolve().parent.parent / "runs" / "2026-12-02-xlsr-head-v1"

DISCLAIMER_TEXT = (
    "Research prototype for Hindi telephony audio, not for real-world decisions. "
    "About 1 in 8 real calls from unseen speakers may be flagged; clips under 3 s carry higher variance."
)

CUSTOM_CSS = """
:root, .dark {
    --zig-bg: #090b0f;
    --zig-surface: #11141b;
    --zig-surface-2: #161a23;
    --zig-border: rgba(255, 255, 255, 0.08);
    --zig-border-strong: rgba(255, 255, 255, 0.14);
    --zig-text: #eef2f6;
    --zig-text-muted: #94a3b8;
    --zig-text-dim: #64748b;
    --zig-mono: 'JetBrains Mono', 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
    --zig-sans: 'Inter', 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

html, body, .gradio-container {
    background: var(--zig-bg) !important;
    color: var(--zig-text) !important;
    font-family: var(--zig-sans) !important;
}

.gradio-container {
    max-width: 1080px !important;
    margin: 0 auto !important;
    padding: 20px 24px 36px !important;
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
    background: var(--zig-surface) !important;
    border: 1px solid var(--zig-border) !important;
    border-radius: 12px !important;
    padding: 14px 16px 16px !important;
}

.gradio-container .zig-audio-wrap [data-testid="block-label"],
.gradio-container .zig-audio-wrap .label-wrap {
    position: static !important;
    display: flex !important;
    background: transparent !important;
    border: none !important;
    padding: 0 0 10px 0 !important;
    margin: 0 !important;
    transform: none !important;
}

.gradio-container .zig-audio-wrap .wrap,
.gradio-container .zig-audio-wrap .upload-container {
    width: 100% !important;
    min-height: 152px !important;
    background: var(--zig-surface-2) !important;
    border: 1px dashed rgba(255, 255, 255, 0.12) !important;
    border-radius: 8px !important;
}

.gradio-container label > span,
.gradio-container .label-wrap > span {
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    color: var(--zig-text-muted) !important;
}

footer {
    display: none !important;
}
"""

_VERDICT_THEME = {
    "likely real": {
        "title": "Likely Real",
        "tag": "AUTHENTIC SPEECH PROFILE",
        "accent": "#10b981",
        "accent_soft": "rgba(16, 185, 129, 0.12)",
        "accent_border": "rgba(16, 185, 129, 0.28)",
        "glow": "rgba(16, 185, 129, 0.07)",
        "bar_grad": "linear-gradient(90deg, rgba(16, 185, 129, 0.35) 0%, #10b981 100%)",
    },
    "unsure": {
        "title": "Unsure",
        "tag": "BORDERLINE SIGNAL",
        "accent": "#f59e0b",
        "accent_soft": "rgba(245, 158, 11, 0.12)",
        "accent_border": "rgba(245, 158, 11, 0.30)",
        "glow": "rgba(245, 158, 11, 0.07)",
        "bar_grad": "linear-gradient(90deg, rgba(245, 158, 11, 0.30) 0%, #f59e0b 100%)",
    },
    "likely cloned": {
        "title": "Likely Cloned",
        "tag": "SYNTHETIC SIGNATURE DETECTED",
        "accent": "#f43f5e",
        "accent_soft": "rgba(244, 63, 94, 0.12)",
        "accent_border": "rgba(244, 63, 94, 0.30)",
        "glow": "rgba(244, 63, 94, 0.07)",
        "bar_grad": "linear-gradient(90deg, rgba(244, 63, 94, 0.28) 0%, #f43f5e 100%)",
    },
}

_WINDOW_THEME = {
    "not_speech": {
        "label": "Silent",
        "strip": "#334155",
        "dot": "#64748b",
        "text": "#94a3b8",
        "bg": "rgba(51, 65, 85, 0.18)",
    },
    "real": {
        "label": "Real",
        "strip": "#10b981",
        "dot": "#34d399",
        "text": "#a7f3d0",
        "bg": "rgba(16, 185, 129, 0.08)",
    },
    "unsure": {
        "label": "Unsure",
        "strip": "#f59e0b",
        "dot": "#fbbf24",
        "text": "#fde68a",
        "bg": "rgba(245, 158, 11, 0.09)",
    },
    "cloned": {
        "label": "Cloned",
        "strip": "#f43f5e",
        "dot": "#fb7185",
        "text": "#fecdd3",
        "bg": "rgba(244, 63, 94, 0.09)",
    },
}

_CARD_STYLE = (
    "box-sizing: border-box; width: 100%; border-radius: 12px; "
    "border: 1px solid rgba(255, 255, 255, 0.08); "
    "background: #11141b;"
)


def classify_window(score: float | None, cal: dict) -> str:
    """Map one window score to 'not_speech', 'cloned', 'unsure', or 'real'."""
    if score is None:
        return "not_speech"
    if score >= cal["window_cloned_threshold"]:
        return "cloned"
    if score >= cal["window_unsure_threshold"]:
        return "unsure"
    return "real"


def render_header_html() -> str:
    """Render compact studio header bar."""
    logo_svg = (
        "<svg width='26' height='26' viewBox='0 0 28 28' fill='none' "
        "xmlns='http://www.w3.org/2000/svg' style='flex-shrink:0;'>"
        "<rect x='1.5' y='1.5' width='25' height='25' rx='7' fill='#161a23' stroke='rgba(255,255,255,0.14)'/>"
        "<path d='M7 14V14M10.5 10V18M14 7.5V20.5M17.5 11V17M21 13V15' "
        "stroke='#e2e8f0' stroke-width='1.8' stroke-linecap='round'/>"
        "</svg>"
    )
    pill_style = (
        "font-family: var(--zig-mono); font-size: 0.72rem; color: #94a3b8; "
        "padding: 4px 9px; border-radius: 6px; background: #161a23; "
        "border: 1px solid rgba(255,255,255,0.07); white-space: nowrap;"
    )
    return (
        "<div style='display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; "
        "gap: 12px; padding-bottom: 16px; margin-bottom: 18px; "
        "border-bottom: 1px solid rgba(255,255,255,0.08);'>"
        "<div style='display:flex; align-items:center; gap: 11px;'>"
        f"{logo_svg}"
        "<div>"
        "<div style='display:flex; align-items:baseline; gap: 9px;'>"
        "<span style='font-size: 1.08rem; font-weight: 600; letter-spacing: -0.02em; color: #f8fafc;'>Zigard</span>"
        "<span style='font-size: 0.82rem; color: #64748b;'>Voice Authenticity Lab</span>"
        "</div>"
        "</div>"
        "</div>"
        "<div style='display:flex; flex-wrap:wrap; align-items:center; gap: 7px;'>"
        f"<span style='{pill_style}'>v1 · XLS-R 300M</span>"
        f"<span style='{pill_style}'>Hindi Telephony</span>"
        f"<span style='{pill_style}'>4 s Windowed</span>"
        "</div>"
        "</div>"
    )


def render_reference_card_html() -> str:
    """Render quiet calibration guide and research notice beneath the audio input."""
    row = (
        "display:flex; align-items:center; justify-content:space-between; gap:10px; "
        "padding: 7px 0; font-size: 0.80rem;"
    )
    dot = "display:inline-block; width:7px; height:7px; border-radius:50%; margin-right:8px; flex-shrink:0;"
    mono = "font-family: var(--zig-mono); font-size: 0.74rem; color: #94a3b8; font-variant-numeric: tabular-nums;"
    return (
        f"<div style='{_CARD_STYLE} padding: 14px 16px; margin-top: 2px;'>"
        "<div style='font-size: 0.70rem; font-weight: 600; letter-spacing: 0.06em; "
        "text-transform: uppercase; color: #64748b; margin-bottom: 8px;'>Operating Bands</div>"
        "<div style='display:flex; flex-direction:column;'>"
        f"<div style='{row} border-bottom: 1px solid rgba(255,255,255,0.05);'>"
        f"<span style='color:#cbd5e1; display:flex; align-items:center;'><span style='{dot} background:#10b981;'></span>Likely Real</span>"
        f"<span style='{mono}'>&lt; 90th pct</span>"
        "</div>"
        f"<div style='{row} border-bottom: 1px solid rgba(255,255,255,0.05);'>"
        f"<span style='color:#cbd5e1; display:flex; align-items:center;'><span style='{dot} background:#f59e0b;'></span>Unsure</span>"
        f"<span style='{mono}'>90 – 99th pct</span>"
        "</div>"
        f"<div style='{row}'>"
        f"<span style='color:#cbd5e1; display:flex; align-items:center;'><span style='{dot} background:#f43f5e;'></span>Likely Cloned</span>"
        f"<span style='{mono}'>&ge; 99th pct</span>"
        "</div>"
        "</div>"
        "<div style='margin-top: 12px; padding-top: 11px; border-top: 1px solid rgba(255,255,255,0.07); "
        "font-size: 0.76rem; line-height: 1.5; color: #64748b;'>"
        f"{html.escape(DISCLAIMER_TEXT)}"
        "</div>"
        "</div>"
    )


def render_placeholder_verdict() -> str:
    """Initial forensic workstation state before an audio clip is uploaded."""
    wave_svg = (
        "<svg width='22' height='22' viewBox='0 0 24 24' fill='none' xmlns='http://www.w3.org/2000/svg'>"
        "<path d='M4 12H6M8.5 8V16M12 5V19M15.5 9V15M18 12H20' "
        "stroke='#64748b' stroke-width='1.75' stroke-linecap='round'/>"
        "</svg>"
    )
    slot = (
        "padding: 12px 14px; border-radius: 8px; background: #161a23; "
        "border: 1px solid rgba(255,255,255,0.05);"
    )
    return (
        f"<div style='{_CARD_STYLE} padding: 28px 24px;'>"
        "<div style='display:flex; flex-direction:column; align-items:center; text-align:center; padding: 14px 0 22px;'>"
        "<div style='width: 44px; height: 44px; border-radius: 10px; background: #161a23; "
        "border: 1px solid rgba(255,255,255,0.08); display:flex; align-items:center; "
        f"justify-content:center; margin-bottom: 14px;'>{wave_svg}</div>"
        "<div style='font-size: 1.0rem; font-weight: 600; color: #e2e8f0; letter-spacing: -0.01em;'>"
        "Ready for audio inspection</div>"
        "<div style='font-size: 0.84rem; color: #64748b; margin-top: 5px; max-width: 360px; line-height: 1.45;'>"
        "Drop a recording in the panel on the left to compute calibrated authenticity scores across 4-second windows."
        "</div>"
        "</div>"
        "<div style='display:grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; "
        "padding-top: 16px; border-top: 1px solid rgba(255,255,255,0.06);'>"
        f"<div style='{slot}'><div style='font-size:0.68rem; text-transform:uppercase; letter-spacing:0.06em; color:#64748b;'>Verdict</div>"
        "<div style='font-family:var(--zig-mono); font-size:0.9rem; color:#475569; margin-top:4px;'>—</div></div>"
        f"<div style='{slot}'><div style='font-size:0.68rem; text-transform:uppercase; letter-spacing:0.06em; color:#64748b;'>Percentile</div>"
        "<div style='font-family:var(--zig-mono); font-size:0.9rem; color:#475569; margin-top:4px;'>—</div></div>"
        f"<div style='{slot}'><div style='font-size:0.68rem; text-transform:uppercase; letter-spacing:0.06em; color:#64748b;'>Windows</div>"
        "<div style='font-family:var(--zig-mono); font-size:0.9rem; color:#475569; margin-top:4px;'>—</div></div>"
        "</div>"
        "</div>"
    )


def render_error_verdict(reason: str) -> str:
    """Render calm, informative error card when a clip cannot be scored."""
    msg = html.escape(reason)
    return (
        f"<div style='{_CARD_STYLE} padding: 20px 22px; border-color: rgba(245, 158, 11, 0.25);'>"
        "<div style='display:flex; align-items:center; gap: 8px; margin-bottom: 8px;'>"
        "<span style='display:inline-block; width:7px; height:7px; border-radius:50%; background:#f59e0b;'></span>"
        "<span style='font-size: 0.70rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; "
        "color: #fbbf24;'>Unable to Analyze</span>"
        "</div>"
        f"<div style='font-size: 0.96rem; font-weight: 500; color: #f1f5f9;'>{msg}</div>"
        "<div style='font-size: 0.80rem; color: #64748b; margin-top: 6px;'>"
        "Upload a recording with at least 1 second of audible speech."
        "</div>"
        "</div>"
    )


def render_verdict_html(p: Prediction, cal: dict | None = None) -> str:
    """Render restrained, executive-grade verdict and telemetry card."""
    theme = _VERDICT_THEME.get(p.verdict, _VERDICT_THEME["unsure"])
    total_s = p.windows[-1][1] if p.windows else 0.0
    n_total = len(p.windows)
    n_speech = sum(1 for _, _, s in p.windows if s is not None)
    pct_display = f"{p.percent:.1f}%" if p.percent < 99.95 else "~100%"

    flagged_summary = f"{n_speech} speech"
    if cal is not None and p.windows:
        counts = {"cloned": 0, "unsure": 0, "real": 0, "not_speech": 0}
        for _, _, s in p.windows:
            counts[classify_window(s, cal)] += 1
        flagged_summary = (
            f"{counts['cloned']} cloned · {counts['unsure']} unsure · {counts['real']} real"
        )

    kpi_cell = "padding: 12px 14px; border-right: 1px solid rgba(255,255,255,0.06);"
    kpi_label = (
        "font-size: 0.68rem; font-weight: 600; letter-spacing: 0.06em; "
        "text-transform: uppercase; color: #64748b; margin-bottom: 4px;"
    )
    kpi_val = (
        "font-family: var(--zig-mono); font-size: 0.88rem; font-weight: 500; "
        "color: #e2e8f0; font-variant-numeric: tabular-nums;"
    )

    return (
        f"<div style='{_CARD_STYLE} overflow: hidden; "
        f"background: radial-gradient(120% 90% at 0% 0%, {theme['glow']} 0%, #11141b 60%);'>"
        "<div style='padding: 20px 22px 18px; display:flex; align-items:flex-start; justify-content:space-between; gap:16px;'>"
        "<div>"
        f"<div style='display:inline-flex; align-items:center; gap: 7px; padding: 3px 9px; "
        f"border-radius: 999px; background: {theme['accent_soft']}; border: 1px solid {theme['accent_border']}; "
        "margin-bottom: 10px;'>"
        f"<span style='width:6px; height:6px; border-radius:50%; background:{theme['accent']};'></span>"
        f"<span style='font-size: 0.68rem; font-weight: 600; letter-spacing: 0.07em; color: {theme['accent']};'>"
        f"{theme['tag']}</span>"
        "</div>"
        f"<div style='font-size: 1.75rem; font-weight: 600; letter-spacing: -0.025em; "
        f"color: #f8fafc; line-height: 1.15;'>{theme['title']}</div>"
        f"<div style='font-size: 0.80rem; color: #94a3b8; margin-top: 5px;'>{html.escape(flagged_summary)}</div>"
        "</div>"
        "<div style='text-align: right; flex-shrink: 0;'>"
        f"<div style='font-family: var(--zig-mono); font-size: 2.0rem; font-weight: 600; "
        f"letter-spacing: -0.03em; line-height: 1.05; color: {theme['accent']}; font-variant-numeric: tabular-nums;'>"
        f"{pct_display}</div>"
        "<div style='font-size: 0.72rem; color: #64748b; margin-top: 5px;'>real-call percentile</div>"
        "</div>"
        "</div>"
        "<div style='display:grid; grid-template-columns: repeat(3, minmax(0, 1fr)); "
        "border-top: 1px solid rgba(255,255,255,0.07); background: rgba(255,255,255,0.015);'>"
        f"<div style='{kpi_cell}'><div style='{kpi_label}'>Clip Span</div>"
        f"<div style='{kpi_val}'>{total_s:.1f} s</div></div>"
        f"<div style='{kpi_cell}'><div style='{kpi_label}'>Speech Windows</div>"
        f"<div style='{kpi_val}'>{n_speech} / {n_total}</div></div>"
        "<div style='padding: 12px 14px;'><div style='font-size: 0.68rem; font-weight: 600; "
        "letter-spacing: 0.06em; text-transform: uppercase; color: #64748b; margin-bottom: 4px;'>Peak Logit</div>"
        f"<div style='{kpi_val}'>{p.score:+.2f}</div></div>"
        "</div>"
        "</div>"
    )


def render_percent_bar_html(p: Prediction) -> str:
    """Render calibrated percentile distribution gauge with threshold markers."""
    theme = _VERDICT_THEME.get(p.verdict, _VERDICT_THEME["unsure"])
    pct = max(0.0, min(100.0, float(p.percent)))
    marker_left = max(1.0, min(99.0, pct))
    caption = html.escape(
        f"More fake-sounding than ~{p.percent:.0f}% of real recordings with the same speech duration"
    )
    tick_label = "font-family: var(--zig-mono); font-size: 0.71rem; color: #64748b;"

    return (
        f"<div style='{_CARD_STYLE} padding: 16px 20px;'>"
        "<div style='display:flex; flex-wrap:wrap; align-items:baseline; justify-content:space-between; "
        "gap: 8px; margin-bottom: 12px;'>"
        "<span style='font-size: 0.72rem; font-weight: 600; letter-spacing: 0.06em; "
        "text-transform: uppercase; color: #94a3b8;'>Calibration Position</span>"
        f"<span style='font-size: 0.80rem; color: #cbd5e1;'>{caption}</span>"
        "</div>"
        "<div style='position: relative; padding: 6px 0;'>"
        "<div style='position: relative; width: 100%; height: 8px; border-radius: 999px; "
        "background: rgba(255,255,255,0.07); overflow: hidden;'>"
        "<div style='position:absolute; left:90%; width:9%; top:0; bottom:0; background:rgba(245,158,11,0.20);'></div>"
        "<div style='position:absolute; left:99%; width:1%; top:0; bottom:0; background:rgba(244,63,94,0.32);'></div>"
        f"<div style='width: {pct:.2f}%; height: 100%; background: {theme['bar_grad']}; border-radius: 999px;'></div>"
        "<div style='position:absolute; left:90%; top:0; bottom:0; width:1px; background:rgba(255,255,255,0.35);'></div>"
        "<div style='position:absolute; left:99%; top:0; bottom:0; width:1px; background:rgba(255,255,255,0.55);'></div>"
        "</div>"
        f"<div style='position:absolute; left:{marker_left:.2f}%; top:50%; transform:translate(-50%, -50%); "
        f"width:12px; height:12px; border-radius:50%; background:#f8fafc; "
        f"border: 2.5px solid {theme['accent']}; box-shadow: 0 0 0 2px #11141b;'></div>"
        "</div>"
        "<div style='display:flex; justify-content:space-between; align-items:center; margin-top: 6px;'>"
        f"<span style='{tick_label}'>0%</span>"
        f"<span style='{tick_label}'>90% unsure · 99% cloned</span>"
        "</div>"
        "</div>"
    )


def render_timeline_html(windows: list[tuple[float, float, float | None]], cal: dict) -> str:
    """Render proportional timeline strip plus structured per-window readout grid."""
    if not windows:
        return ""

    strip_segments: list[str] = []
    cards: list[str] = []
    for start_s, end_s, score in windows:
        bucket = classify_window(score, cal)
        wt = _WINDOW_THEME[bucket]
        dur = max(0.5, end_s - start_s)
        span_text = f"{start_s:.1f}–{end_s:.1f}s"
        logit_text = "—" if score is None else f"{score:+.2f}"

        strip_segments.append(
            f"<div style='flex: {dur:.2f} 1 0; height: 100%; background: {wt['strip']}; "
            "border-radius: 2px; opacity: 0.9;'></div>"
        )

        cards.append(
            f"<div style='padding: 9px 11px; border-radius: 8px; background: {wt['bg']}; "
            f"border: 1px solid rgba(255,255,255,0.06); border-left: 2.5px solid {wt['strip']};'>"
            "<div style='display:flex; align-items:center; justify-content:space-between; gap:6px;'>"
            f"<span style='font-family: var(--zig-mono); font-size: 0.72rem; color: #cbd5e1; "
            f"font-variant-numeric: tabular-nums;'>{span_text}</span>"
            f"<span style='width:6px; height:6px; border-radius:50%; background:{wt['dot']}; flex-shrink:0;'></span>"
            "</div>"
            "<div style='display:flex; align-items:baseline; justify-content:space-between; gap:6px; margin-top: 5px;'>"
            f"<span style='font-size: 0.78rem; font-weight: 600; color: {wt['text']};'>{wt['label']}</span>"
            f"<span style='font-family: var(--zig-mono); font-size: 0.71rem; color: #94a3b8; "
            f"font-variant-numeric: tabular-nums;'>{logit_text}</span>"
            "</div>"
            "</div>"
        )

    total_s = windows[-1][1]
    legend_item = (
        "display:inline-flex; align-items:center; gap:5px; font-size:0.73rem; color:#94a3b8;"
    )
    dot = "width:7px; height:7px; border-radius:50%; display:inline-block;"

    return (
        f"<div style='{_CARD_STYLE} padding: 16px 20px;'>"
        "<div style='display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; "
        "gap: 8px; margin-bottom: 12px;'>"
        "<div>"
        "<span style='font-size: 0.72rem; font-weight: 600; letter-spacing: 0.06em; "
        "text-transform: uppercase; color: #94a3b8;'>Segment Timeline</span>"
        "<span style='font-size: 0.76rem; color: #64748b; margin-left: 8px;'>4 s windows · logit readout</span>"
        "</div>"
        "<div style='display:flex; flex-wrap:wrap; gap: 11px;'>"
        f"<span style='{legend_item}'><span style='{dot} background:#10b981;'></span>Real</span>"
        f"<span style='{legend_item}'><span style='{dot} background:#f59e0b;'></span>Unsure</span>"
        f"<span style='{legend_item}'><span style='{dot} background:#f43f5e;'></span>Cloned</span>"
        f"<span style='{legend_item}'><span style='{dot} background:#475569;'></span>Silent</span>"
        "</div>"
        "</div>"
        "<div style='display:flex; gap: 3px; width: 100%; height: 8px; border-radius: 4px; overflow: hidden; "
        "background: rgba(255,255,255,0.04);'>"
        f"{''.join(strip_segments)}</div>"
        "<div style='display:flex; justify-content:space-between; font-family:var(--zig-mono); "
        "font-size:0.69rem; color:#64748b; margin-top: 5px; margin-bottom: 12px;'>"
        f"<span>0.0s</span><span>{total_s:.1f}s</span>"
        "</div>"
        "<div style='display:grid; grid-template-columns: repeat(auto-fill, minmax(124px, 1fr)); gap: 8px;'>"
        f"{''.join(cards)}</div>"
        "</div>"
    )


def render_report_html(p: Prediction, cal: dict) -> str:
    """Compose verdict, calibration distribution, and segment timeline into one stack."""
    return (
        "<div style='display:flex; flex-direction:column; gap:14px;'>"
        f"{render_verdict_html(p, cal)}"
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
    """Construct the two-column forensic studio Gradio interface."""
    with gr.Blocks(title="Zigard — Voice Authenticity Lab") as demo:
        gr.HTML(value=render_header_html())

        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=300):
                audio_input = gr.Audio(
                    sources=["upload"],
                    type="filepath",
                    label="Input Recording (≥ 1 s · WAV / MP3 / M4A)",
                    elem_classes=["zig-audio-wrap"],
                )
                gr.HTML(value=render_reference_card_html())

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
        theme=gr.themes.Base(primary_hue="slate", secondary_hue="zinc", neutral_hue="zinc"),
        css=CUSTOM_CSS,
        footer_links=[],
    )
