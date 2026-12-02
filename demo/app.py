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
    "Demo only, not for real decisions. Hindi only. About 1 in 8 real calls from voices the "
    "model hasn't heard is wrongly flagged; very short clips (under 3 s) are less reliable."
)

_VERDICT_STYLES = {
    "likely real": {
        "label": "LIKELY REAL",
        "fg": "#14532d",
        "bg": "#dcfce7",
        "border": "#4ade80",
        "accent": "#16a34a",
    },
    "unsure": {
        "label": "UNSURE",
        "fg": "#78350f",
        "bg": "#fef3c7",
        "border": "#fbbf24",
        "accent": "#d97706",
    },
    "likely cloned": {
        "label": "LIKELY CLONED",
        "fg": "#7f1d1d",
        "bg": "#fee2e2",
        "border": "#f87171",
        "accent": "#dc2626",
    },
}

_WINDOW_STYLES = {
    "not_speech": {
        "label": "not speech",
        "bg": "#e5e7eb",
        "border": "#9ca3af",
        "fg": "#374151",
    },
    "real": {
        "label": "likely real",
        "bg": "#22c55e",
        "border": "#15803d",
        "fg": "#ffffff",
    },
    "unsure": {
        "label": "unsure",
        "bg": "#f59e0b",
        "border": "#b45309",
        "fg": "#ffffff",
    },
    "cloned": {
        "label": "likely cloned",
        "bg": "#ef4444",
        "border": "#b91c1c",
        "fg": "#ffffff",
    },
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


def render_placeholder_verdict() -> str:
    """Initial empty verdict banner before any clip is uploaded."""
    return (
        "<div style='padding: 20px; border-radius: 12px; border: 1px dashed #cbd5e1; "
        "background: #f8fafc; text-align: center; color: #475569;'>"
        "<div style='font-size: 1.15rem; font-weight: 600; color: #475569;'>Upload an audio file (≥ 1 s) to score</div>"
        "</div>"
    )


def render_error_verdict(reason: str) -> str:
    """Render user-friendly error banner when a clip cannot be scored."""
    msg = html.escape(f"Can't score this file: {reason}")
    return (
        "<div style='padding: 20px; border-radius: 12px; border: 2px solid #94a3b8; "
        "background: #f1f5f9; text-align: center; color: #1e293b;'>"
        f"<div style='font-size: 1.35rem; font-weight: 700; color: #1e293b;'>{msg}</div>"
        "</div>"
    )


def render_verdict_html(p: Prediction) -> str:
    """Render big colored verdict banner for LIKELY REAL / UNSURE / LIKELY CLONED."""
    style = _VERDICT_STYLES.get(p.verdict, _VERDICT_STYLES["unsure"])
    return (
        f"<div style='padding: 22px 18px; border-radius: 12px; border: 2px solid {style['border']}; "
        f"background: {style['bg']}; text-align: center;'>"
        f"<div style='font-size: 2.35rem; font-weight: 800; letter-spacing: 0.04em; "
        f"color: {style['fg']}; line-height: 1.15;'>{style['label']}</div>"
        "</div>"
    )


def render_percent_bar_html(p: Prediction) -> str:
    """Render calibrated real-recording percentile bar."""
    style = _VERDICT_STYLES.get(p.verdict, _VERDICT_STYLES["unsure"])
    pct = max(0.0, min(100.0, float(p.percent)))
    caption = html.escape(
        f"More fake-sounding than ~{p.percent:.0f}% of real recordings this long"
    )
    return (
        "<div style='padding: 14px 16px; border-radius: 10px; border: 1px solid #e2e8f0; background: #ffffff;'>"
        f"<div style='font-size: 1.02rem; font-weight: 600; color: #0f172a; margin-bottom: 10px;'>{caption}</div>"
        "<div style='position: relative; width: 100%; height: 22px; background: #e2e8f0; "
        "border-radius: 999px; overflow: hidden;'>"
        f"<div style='width: {pct:.2f}%; height: 100%; background: {style['accent']}; "
        "border-radius: 999px; transition: width 0.25s ease;'></div>"
        "<div title='Unsure threshold (90%)' style='position: absolute; left: 90%; top: 0; bottom: 0; "
        "width: 2px; background: #78350f; opacity: 0.45;'></div>"
        "<div title='Likely cloned threshold (99%)' style='position: absolute; left: 99%; top: 0; bottom: 0; "
        "width: 2px; background: #7f1d1d; opacity: 0.65;'></div>"
        "</div>"
        "<div style='display: flex; justify-content: space-between; font-size: 0.78rem; color: #475569; margin-top: 5px;'>"
        "<span style='color: #475569;'>0% (typical real)</span>"
        "<span style='color: #475569;'>90% unsure · 99% cloned</span>"
        "</div>"
        "</div>"
    )


def render_timeline_html(windows: list[tuple[float, float, float | None]], cal: dict) -> str:
    """Render one colored timeline bar per 4 s window."""
    if not windows:
        return ""

    bars: list[str] = []
    for start_s, end_s, score in windows:
        bucket = classify_window(score, cal)
        ws = _WINDOW_STYLES[bucket]
        dur = max(0.5, end_s - start_s)
        span_text = f"{start_s:.1f}–{end_s:.1f}s"
        if score is None:
            status_text = "not speech"
            tooltip = f"{span_text}: not speech (skipped)"
        else:
            status_text = ws["label"]
            tooltip = f"{span_text}: {status_text} (logit {score:.2f})"

        bars.append(
            f"<div title='{html.escape(tooltip)}' style='flex: {dur:.2f} 1 78px; min-width: 78px; "
            "display: flex; flex-direction: column; align-items: stretch; gap: 4px;'>"
            f"<div style='height: 44px; border-radius: 8px; background: {ws['bg']}; "
            f"border: 1px solid {ws['border']}; color: {ws['fg']}; display: flex; "
            "align-items: center; justify-content: center; font-size: 0.78rem; font-weight: 700; "
            "padding: 0 6px; text-align: center;'>"
            f"{html.escape(status_text)}</div>"
            f"<div style='font-size: 0.75rem; color: #475569; text-align: center;'>{span_text}</div>"
            "</div>"
        )

    legend = (
        "<div style='display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.82rem; color: #334155; margin-bottom: 10px;'>"
        "<span style='color: #334155;'><span style='display:inline-block;width:11px;height:11px;border-radius:3px;background:#22c55e;margin-right:5px;vertical-align:middle;'></span>Likely real</span>"
        "<span style='color: #334155;'><span style='display:inline-block;width:11px;height:11px;border-radius:3px;background:#f59e0b;margin-right:5px;vertical-align:middle;'></span>Unsure</span>"
        "<span style='color: #334155;'><span style='display:inline-block;width:11px;height:11px;border-radius:3px;background:#ef4444;margin-right:5px;vertical-align:middle;'></span>Likely cloned</span>"
        "<span style='color: #334155;'><span style='display:inline-block;width:11px;height:11px;border-radius:3px;background:#e5e7eb;border:1px solid #9ca3af;margin-right:5px;vertical-align:middle;'></span>Not speech</span>"
        "</div>"
    )

    return (
        "<div style='padding: 14px 16px; border-radius: 10px; border: 1px solid #e2e8f0; background: #ffffff;'>"
        "<div style='font-size: 1.0rem; font-weight: 600; color: #0f172a; margin-bottom: 6px;'>"
        "Per-window timeline (4 s segments)</div>"
        f"{legend}"
        "<div style='display: flex; flex-wrap: wrap; gap: 8px; align-items: flex-start;'>"
        f"{''.join(bars)}</div>"
        "</div>"
    )


def score_audio(path: str | None, active_predictor: Predictor) -> tuple[str, str, str]:
    """Run Zigard prediction on an uploaded audio file and return UI HTML blocks."""
    if not path:
        return render_placeholder_verdict(), "", ""
    try:
        p = active_predictor(path)
    except (ClipTooShortError, NoSpeechError) as exc:
        return render_error_verdict(str(exc)), "", ""

    return (
        render_verdict_html(p),
        render_percent_bar_html(p),
        render_timeline_html(p.windows, active_predictor.cal),
    )


def build_demo(active_predictor: Predictor) -> gr.Blocks:
    """Construct the Gradio Blocks interface."""
    with gr.Blocks(title="Zigard — Cloned Voice Detector") as demo:
        gr.Markdown(
            "# Zigard — Cloned Voice Detector\n"
            "Upload a phone-call or speech recording (any length, ≥ 1 s) to check for synthetic or cloned speech."
        )
        gr.Markdown(f"> **Notice:** {DISCLAIMER_TEXT}")

        audio_input = gr.Audio(
            sources=["upload"],
            type="filepath",
            label="Audio file (≥ 1 s, WAV / MP3 / M4A / FLAC / OGG)",
        )
        verdict_out = gr.HTML(value=render_placeholder_verdict())
        bar_out = gr.HTML(value="")
        timeline_out = gr.HTML(value="")

        audio_input.change(
            fn=lambda path: score_audio(path, active_predictor),
            inputs=[audio_input],
            outputs=[verdict_out, bar_out, timeline_out],
        )

    return demo


predictor = Predictor.from_run(DEFAULT_RUN_DIR)
demo = build_demo(predictor)

if __name__ == "__main__":
    demo.launch()
