"""Zigard 2 Open as a Hugging Face Space (Gradio, CPU).

Same pipeline as our evaluations and the HTTP service: zigard.predict (load_clip preprocessing, 4 s speech windows,
XLS-R + the trained head) and the head's calibration.json (thresholds from val real clips, not 0.5), then
zigard.service.summarize for the words shown. Uploaded audio is deleted as soon as it is scored.

Built by scripts/build_space.py, which copies this file next to the zigard package, model/ and samples/.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import gradio as gr

from zigard.data.audio import ClipTooShortError
from zigard.predict import NoSpeechError, Predictor
from zigard.service import ServiceUnavailable, probe_seconds, summarize

HERE = Path(__file__).parent
RUN_DIR = HERE / "model"  # head.pt + config.json + calibration.json of runs/2026-12-03-xlsr-head-v2c-v4
MAX_SECONDS = 120.0  # free CPU Space: about 1 s of compute per 4 s of speech
SAMPLES = [
    (HERE / "samples" / "real_fleurs_hi.wav",
     "Real Hindi speaker: FLEURS hi_in test clip (Google, CC BY 4.0)"),
    (HERE / "samples" / "ai_indic_parler.wav",
     "AI voice: made with Indic Parler-TTS (AI4Bharat, Apache-2.0); a described voice, not a real person's"),
]

REPO = "https://github.com/Swapnil-Ghosh06/Zigard"
AUTHOR = "https://github.com/Swapnil-Ghosh06"

INTRO = """# Zigard 2 Open
**Research preview** · Does this voice sound like a real person or an AI clone? Built for **Hindi phone-call audio**; Indian English works
less reliably. *If the demo was asleep, the first check can take a minute while the model loads.*"""

DISCLAIMER = """**Research preview, not proof of fraud.** Results are probabilistic and **can be wrong**, in both
directions: real voices can be flagged and cloned voices can be missed, especially with new cloning tools, Indian
English, or recordings processed by browser noise suppression. **Do not use a result as the sole basis for any legal,
financial, employment or other decision**, or to accuse someone or block an account. If a call asks for money or
OTPs, hang up and call back on a known number (in India, report cyber fraud on **1930** or at
[cybercrime.gov.in](https://cybercrime.gov.in))."""

PRIVACY = """**Privacy:** your recording is processed temporarily, only to compute the result, and is deleted right
after scoring (anything uploaded but not checked is cleared automatically within about 10 minutes). It is never
stored and never used for training.
**Upload terms:** only upload audio you have the right to share, and never a recording of a person without their
consent."""

FOOTER = f"""Created by **Swapnil Ghosh** ([GitHub]({AUTHOR})) · All rights reserved ([terms]({REPO}/blob/main/LICENSE)).
Built on [`facebook/wav2vec2-xls-r-300m`](https://huggingface.co/facebook/wav2vec2-xls-r-300m) (Apache-2.0).
Trained on public speech datasets: Kathbath / IndicSUPERB (AI4Bharat, CC0 / CC BY 4.0),
FLEURS `hi_in` (Google, CC BY 4.0), and IndicVoices (AI4Bharat, CC BY 4.0),
with synthetic test/training voices from Indic Parler-TTS (AI4Bharat, Apache-2.0),
Chatterbox Multilingual (Resemble AI, MIT), and OpenVoice V2 (MyShell AI, MIT).
Full credits and licences: see this Space's README."""

WAKING = "⏳ **Waking up:** the model is loading, this may take a minute. Your result will appear here."
CHECKING = "⏳ Checking this voice…"

ICONS = {"likely_real": "🟢", "unsure": "🟡", "likely_cloned": "🔴"}
LEVEL_WORDS = {"real": "sounds real", "unsure": "slightly unusual", "cloned": "sounds machine-made",
               "silence": "no speech"}

_lock = threading.Lock()  # one inference at a time
_load_lock = threading.Lock()  # the startup warm-up and the first request must not load the model twice
_predictor: Predictor | None = None


def predictor() -> Predictor:
    global _predictor
    with _load_lock:
        if _predictor is None:
            _predictor = Predictor.from_run(RUN_DIR, device="cpu")
    return _predictor


def status(path: str | None) -> str:
    """Shown while analyze runs: a friendly note when the model still has to load (first request after sleep)."""
    if not path:
        return "Upload or record a voice clip first."
    return WAKING if _predictor is None else CHECKING


def _warm_up() -> None:
    try:
        predictor()  # load XLS-R + the head at startup so the first visitor waits less
    except Exception:  # noqa: BLE001 - analyze() reports load errors to the user
        pass


def _clock(s: int) -> str:
    return f"{s // 60}:{s % 60:02d}"


def _span(start_s: float, end_s: float) -> str:
    st, en = round(start_s), round(end_s)
    return f"{_clock(st)}–{_clock(max(en, st + 1))}"  # a short tail reads 0:13-0:14, not 0:13-0:13


def render(result: dict) -> str:
    lines = [f"## {ICONS[result['verdict']]} {result['headline']}", "", result["reason"], ""]
    if len(result["timeline"]) > 1:
        lines += ["**Timeline**", ""]
        lines += [f"- {_span(t['start_s'], t['end_s'])}: {LEVEL_WORDS[t['level']]}" for t in result["timeline"]]
        lines.append("")
    lines += [f"*{n}*" for n in result["notes"]]
    return "\n".join(lines)


def analyze(path: str | None) -> str:
    if not path:
        return "Upload or record a voice clip first."
    try:
        try:
            seconds = probe_seconds(path)
        except (ServiceUnavailable, OSError):
            return "Zigard can't analyse recordings right now. Please try again later."
        except ValueError:
            return "We couldn't read that file as audio. Try WAV, MP3, M4A or OGG."
        if seconds > MAX_SECONDS:
            return f"That recording is too long for this free demo. The limit is {int(MAX_SECONDS // 60)} minutes."
        with _lock:
            p = predictor()
            try:
                pred = p(path)
            except ClipTooShortError:
                return "That recording is too short. Zigard needs at least 1 second of speech."
            except NoSpeechError:
                return "We couldn't hear any speech in that recording."
        return render(summarize(pred, p.cal, seconds, "v2c"))
    finally:
        if path and not _is_sample(Path(path)):
            Path(path).unlink(missing_ok=True)  # audio is not stored


def _is_sample(p: Path) -> bool:
    """A sample clip, or Gradio's cached copy of one (kept so the example keeps working for the next visitor)."""
    try:
        return any(p.name == s.name and p.stat().st_size == s.stat().st_size for s, _ in SAMPLES)
    except OSError:
        return False


def build() -> gr.Blocks:
    with gr.Blocks(title="Zigard 2 Open (research preview): cloned-voice check", delete_cache=(300, 300),
                   analytics_enabled=False) as demo:
        gr.Markdown(INTRO)
        gr.Markdown(DISCLAIMER)
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Voice recording")
                button = gr.Button("Check this voice", variant="primary")
                gr.Examples([[str(p)] for p, _ in SAMPLES], inputs=audio, cache_examples=False,
                            example_labels=[label for _, label in SAMPLES], label="Try a sample")
            with gr.Column():
                out = gr.Markdown("Upload or record a clip, then press **Check this voice**.")
        gr.Markdown(PRIVACY)
        button.click(status, audio, out, queue=False).then(analyze, audio, out, concurrency_limit=1)
        gr.Markdown(FOOTER)
    return demo


if __name__ == "__main__":
    threading.Thread(target=_warm_up, daemon=True).start()
    # run_history=False: Gradio would otherwise keep each check in the visitor's browser ("never stored").
    build().queue(max_size=8).launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
                                     run_history=False, footer_links=["gradio"])
