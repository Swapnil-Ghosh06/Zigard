"""Zigard HTTP service (F22 step 2): upload a recording -> verdict in plain words, a short reason, a timeline.

    uv run uvicorn zigard.service:app --port 8000

Endpoints: GET /health, GET /models, POST /analyze (multipart: `file`, optional `model`). Responses carry no raw
model scores: the front end shows words, time ranges and three levels (real / unsure / cloned) only.
Env: ZIGARD_CORS_ORIGINS (comma-separated; default local dev servers).
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from zigard.data.audio import ClipTooShortError
from zigard.predict import DEFAULT_RUN, NoSpeechError, Prediction

# id -> (label, run dir). The first entry is the default.
MODELS: dict[str, tuple[str, Path]] = {
    "v2": ("v2 (current)", DEFAULT_RUN),
    "v1": ("v1 (previous)", Path("runs/2026-12-02-xlsr-head-v1")),
    "v2c": ("v2c (commercial data only)", Path("runs/2026-12-03-xlsr-head-v2c")),
}
DEFAULT_MODEL = next(iter(MODELS))
MAX_UPLOAD_BYTES = 50 * 2**20
MAX_SECONDS = 10 * 60.0
SHORT_SECONDS = 10.0

VERDICTS = {"likely real": "likely_real", "unsure": "unsure", "likely cloned": "likely_cloned"}
HEADLINES = {"likely_real": "Sounds like a real person", "unsure": "Can't tell for sure",
             "likely_cloned": "Sounds like a cloned voice"}
NOTES = [
    "Built for Hindi phone calls. English and other languages give more \"can't tell\" results.",
    "A research prototype: don't use it as the only basis for a decision.",
]
SHORT_NOTE = "Short recording: results on less than 10 seconds of speech are less reliable."


def clock(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 60}:{s % 60:02d}"


def window_level(score: float | None, cal: dict) -> str:
    """One window's level, using the same per-window thresholds the demo timeline uses."""
    if score is None:
        return "silence"
    if score >= cal["window_cloned_threshold"]:
        return "cloned"
    return "unsure" if score >= cal["window_unsure_threshold"] else "real"


def flagged_ranges(windows: list[tuple[float, float, float | None]], cal: dict) -> list[dict]:
    """Merge touching / overlapping unsure-or-cloned windows into ranges; each range takes its worst window's level.
    Strongest range first."""
    order = {"unsure": 1, "cloned": 2}
    hits = sorted((st, en, s) for st, en, s in windows if window_level(s, cal) in order)
    ranges: list[dict] = []
    for st, en, s in hits:
        if ranges and st <= ranges[-1]["end_s"] + 1e-6:
            r = ranges[-1]
            r["end_s"], r["peak"] = max(r["end_s"], en), max(r["peak"], s)
        else:
            ranges.append(dict(start_s=st, end_s=en, peak=s))
    for r in ranges:
        r["level"] = window_level(r["peak"], cal)
        r["start_s"], r["end_s"] = round(r["start_s"], 2), round(r["end_s"], 2)
    ranges.sort(key=lambda r: -r["peak"])
    return [{k: v for k, v in r.items() if k != "peak"} for r in ranges]


def _parts(n: int) -> str:
    return "1 part" if n == 1 else f"{n} parts"


def summarize(pred: Prediction, cal: dict, seconds: float, model: str) -> dict:
    """Prediction -> the JSON the front end shows. Pure: no I/O, no raw scores in the output."""
    verdict = VERDICTS[pred.verdict]
    timeline = [dict(start_s=round(st, 2), end_s=round(en, 2), level=window_level(s, cal)) for st, en, s in pred.windows]
    ranges = flagged_ranges(pred.windows, cal)
    suspicious = [dict(start_s=r["start_s"], end_s=r["end_s"], level=r["level"],
                       label=f"{clock(r['start_s'])}-{clock(r['end_s'])}") for r in ranges[:3]]
    speech = [(st, en) for st, en, s in pred.windows if s is not None]
    covered = max((r["end_s"] - r["start_s"] for r in ranges), default=0.0)
    span = (max(en for _, en in speech) - min(st for st, _ in speech)) if speech else 0.0
    whole = bool(ranges) and len(ranges) == 1 and covered >= 0.9 * span
    where = suspicious[0]["label"] if suspicious else ""
    if verdict == "likely_real":
        reason = "None of the recording sounded machine-made to the model."
    elif verdict == "unsure":
        lead = ("The whole recording sounded slightly unusual" if whole else
                f"Most of it sounds real, but {_parts(max(len(ranges), 1))} sounded slightly unusual"
                + (f", most of all {where}" if where else ""))
        reason = (lead + ". Real recordings can do this too, especially in English, in noisy places, or when "
                  "recorded in a web browser.")
    else:
        machine = [r for r in ranges if r["level"] == "cloned"]
        reason = ("The whole recording sounded machine-made." if whole else
                  f"{_parts(max(len(machine), 1)).capitalize()} sounded machine-made"
                  + (f", most strongly {where}" if where else "") + ".")
    speech_seconds = sum(t["end_s"] - t["start_s"] for t in timeline if t["level"] != "silence")
    notes = ([SHORT_NOTE] if min(seconds, speech_seconds) < SHORT_SECONDS else []) + NOTES
    return dict(verdict=verdict, headline=HEADLINES[verdict], reason=reason, notes=notes, seconds=round(seconds, 2),
                timeline=timeline, suspicious=suspicious, model=dict(id=model, label=MODELS.get(model, (model,))[0]))


def probe_seconds(path: str) -> float:
    """Duration of any audio file ffmpeg can read; raises ValueError if it cannot."""
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except ValueError as e:
        raise ValueError("unreadable audio") from e


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, detail=dict(code=code, message=message))


def _shared_loader() -> Callable[[Path], object]:
    """Load predictors lazily, all sharing one XLS-R encoder."""
    from zigard.models.ssl import DEFAULT_ENCODER, SSLEncoder
    from zigard.predict import Predictor

    state: dict = {}

    def load(run: Path):
        if "encoder" not in state:
            state["encoder"] = SSLEncoder(DEFAULT_ENCODER)
        return Predictor.from_run(run, encoder=state["encoder"])

    return load


def create_app(load_predictor: Callable[[Path], object] | None = None, duration: Callable[[str], float] = probe_seconds,
               max_upload_bytes: int = MAX_UPLOAD_BYTES, max_seconds: float = MAX_SECONDS) -> FastAPI:
    app = FastAPI(title="Zigard", version="0.2", description="Detect cloned voices in Hindi phone-call audio.")
    origins = os.environ.get("ZIGARD_CORS_ORIGINS",
                             "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173")
    app.add_middleware(CORSMiddleware, allow_origins=[o for o in origins.split(",") if o],
                       allow_methods=["GET", "POST"], allow_headers=["*"])
    load = load_predictor or _shared_loader()
    cache: dict[str, object] = {}
    lock = threading.Lock()  # one inference at a time: the encoder is not thread-safe on MPS

    def predictor(model: str):
        if model not in cache:
            cache[model] = load(MODELS[model][1])
        return cache[model]

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "default_model": DEFAULT_MODEL}

    @app.get("/models")
    def models() -> dict:
        return {"models": [dict(id=k, label=label, default=k == DEFAULT_MODEL) for k, (label, _) in MODELS.items()]}

    @app.post("/analyze")
    def analyze(file: UploadFile = File(...), model: str = Form(DEFAULT_MODEL)) -> dict:
        if model not in MODELS:
            raise _error(404, "unknown_model", f"There is no model called {model!r}. Try one of: {', '.join(MODELS)}.")
        suffix = Path(file.filename or "upload").suffix.lower()[:8] or ".audio"
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / f"upload{suffix}"
            size = 0
            with path.open("wb") as out:
                while chunk := file.file.read(2**20):
                    size += len(chunk)
                    if size > max_upload_bytes:
                        raise _error(413, "too_large",
                                     f"That file is too big. The limit is {max_upload_bytes // 2**20} MB.")
                    out.write(chunk)
            if size == 0:
                raise _error(422, "empty", "That file is empty.")
            try:
                seconds = duration(str(path))
            except ValueError:
                raise _error(422, "unreadable", "We couldn't read that file as audio. Try WAV, MP3, M4A or OGG.")
            if seconds > max_seconds:
                raise _error(413, "too_long", f"That recording is too long. The limit is {int(max_seconds // 60)} minutes.")
            with lock:
                try:
                    p = predictor(model)
                except Exception:  # noqa: BLE001 - a broken model is our problem, never the uploaded file's
                    raise _error(503, "model_unavailable",
                                 "Zigard can't analyse recordings right now. Please try again later.")
                try:
                    pred = p(str(path))
                except ClipTooShortError:
                    raise _error(422, "too_short",
                                 "That recording is too short. Please use at least 1 second of speech.")
                except NoSpeechError:
                    raise _error(422, "no_speech", "We couldn't hear any speech in that recording.")
                except (RuntimeError, ValueError, OSError):
                    raise _error(422, "unreadable", "We couldn't read that file as audio. Try WAV, MP3, M4A or OGG.")
        return summarize(pred, p.cal, seconds, model)

    return app


app = create_app()
