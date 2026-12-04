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

DISCLAIMER = """**Research prototype, not proof of fraud.** Zigard is built and tuned for **Hindi phone-call audio**.
It is weaker on **Indian English** (about 1 in 5 real English clips returns *"Can't tell for sure"*) and on recordings
processed by browser noise suppression, and brand-new cloning tools never seen in training can still slip through.
Uploaded audio is processed only to compute the result and is **not stored** after your request finishes.
Treat the result as a signal only: never use a score on its own to accuse someone or block an account.
If a call asks for money or OTPs, hang up and verify on a known number (in India, report cyber fraud on **1930**
or at [cybercrime.gov.in](https://cybercrime.gov.in))."""

FOOTER = """Model: **Zigard 2 Open** by Swapnil Ghosh ([GitHub](https://github.com/Swapnil-Ghosh06/Zigard), MIT).
Built on [`facebook/wav2vec2-xls-r-300m`](https://huggingface.co/facebook/wav2vec2-xls-r-300m) (Apache-2.0).
Trained on public speech datasets: Kathbath / IndicSUPERB (AI4Bharat, CC0 / CC BY 4.0),
FLEURS `hi_in` (Google, CC BY 4.0), and IndicVoices (AI4Bharat, CC BY 4.0),
with synthetic test/training voices from Indic Parler-TTS (AI4Bharat, Apache-2.0),
Chatterbox Multilingual (Resemble AI, MIT), and OpenVoice V2 (MyShell AI, MIT)."""

ICONS = {"likely_real": "🟢", "unsure": "🟡", "likely_cloned": "🔴"}
LEVEL_WORDS = {"real": "sounds real", "unsure": "slightly unusual", "cloned": "sounds machine-made",
               "silence": "no speech"}

_lock = threading.Lock()  # one inference at a time
_predictor: Predictor | None = None


def predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        _predictor = Predictor.from_run(RUN_DIR, device="cpu")
    return _predictor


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
    with gr.Blocks(title="Zigard: cloned-voice check for Hindi calls", delete_cache=(300, 300)) as demo:
        gr.Markdown("# Zigard 2 Open\nDoes this voice sound like a real person or an AI clone? "
                    "Built for **Hindi phone calls**.")
        gr.Markdown(DISCLAIMER)
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Voice recording")
                button = gr.Button("Check this voice", variant="primary")
                gr.Examples([[str(p)] for p, _ in SAMPLES], inputs=audio, cache_examples=False,
                            example_labels=[label for _, label in SAMPLES], label="Try a sample")
            with gr.Column():
                out = gr.Markdown("Upload or record a clip, then press **Check this voice**.")
        button.click(analyze, audio, out, concurrency_limit=1)
        gr.Markdown(FOOTER)
    return demo


if __name__ == "__main__":
    build().queue(max_size=8).launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))
