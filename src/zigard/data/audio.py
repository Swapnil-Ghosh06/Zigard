"""Load any audio file as a mono 16 kHz float32 clip, peak-normalised.

Every clip, real or fake and whatever its native sample rate, goes through the same steps:
round to 16-bit, resample to 16 kHz, trim leading/trailing silence, band-limit to ~6.7 kHz, cut to length, and
normalise. That way the source dataset can't leak into the clip as a resampling, silence or
band-edge artefact.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

PREPROCESS_VERSION = 2  # bump whenever load_clip's output changes; caches and runs record it
TARGET_PEAK = 0.95
BAND_SR = 14000  # band-limit by a round trip through this rate (cutoff ~= 0.95 * 7 kHz)
TRIM_TOP_DB = 40.0
TRIM_FRAME = 320  # 20 ms at 16 kHz
_KAISER = dict(resampling_method="sinc_interp_kaiser", lowpass_filter_width=64, rolloff=0.95, beta=14.769656459379492)


class ClipTooShortError(ValueError):
    """Raised when a clip is shorter than the minimum length."""


def _decode_with_ffmpeg(path: Path, sr: int) -> np.ndarray:
    cmd = ["ffmpeg", "-loglevel", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg could not decode {path}: {proc.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _read(path: Path, target_sr: int) -> tuple[np.ndarray, int]:
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return data.mean(axis=1), sr
    except (sf.LibsndfileError, RuntimeError):
        return _decode_with_ffmpeg(path, target_sr), target_sr


def quantize_16bit(wav: np.ndarray) -> np.ndarray:
    """Round to the 16-bit PCM grid (no dither), so 24-bit sources carry no extra low-order detail.

    16-bit files read by soundfile are already on this grid and come back unchanged.
    """
    return (np.clip(np.round(wav * 32768.0), -32768, 32767) / 32768.0).astype(np.float32)


def band_limit(wav: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Identical low-pass for every clip: resample sr -> BAND_SR -> sr with a Kaiser sinc filter."""
    x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
    y = AF.resample(AF.resample(x, sr, BAND_SR, **_KAISER), BAND_SR, sr, **_KAISER)
    return _fit(y.numpy(), len(wav))


def _fit(x: np.ndarray, n: int) -> np.ndarray:
    return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))


def trim_bounds(wav: np.ndarray, top_db: float = TRIM_TOP_DB, frame: int = TRIM_FRAME) -> tuple[int, int]:
    """(start, end) sample indices that `trim_silence` keeps."""
    n = len(wav) // frame
    if n == 0:
        return 0, len(wav)
    rms = np.sqrt(np.mean(wav[: n * frame].reshape(n, frame) ** 2, axis=1))
    if rms.max() < 1e-8:
        return 0, len(wav)  # silent clip: nothing to anchor on; normalize() keeps it all-zero
    db = 20 * np.log10(np.maximum(rms, 1e-12) / rms.max())
    loud = np.flatnonzero(db > -top_db)
    return int(loud[0] * frame), int((loud[-1] + 1) * frame)


def trim_silence(wav: np.ndarray, top_db: float = TRIM_TOP_DB, frame: int = TRIM_FRAME) -> np.ndarray:
    """Drop leading/trailing frames whose RMS is more than `top_db` below the loudest frame."""
    start, end = trim_bounds(wav, top_db, frame)
    return wav[start:end]


def normalize(wav: np.ndarray) -> np.ndarray:
    """Scale so the peak is TARGET_PEAK; silent input stays all-zero."""
    peak = float(np.abs(wav).max()) if wav.size else 0.0
    if peak < 1e-8:
        return np.zeros_like(wav, dtype=np.float32)
    return (wav * (TARGET_PEAK / peak)).astype(np.float32)


def load_clip_with_offset(
    path: str | Path,
    target_sr: int = 16000,
    max_seconds: float = 10.0,
    min_seconds: float = 1.0,
) -> tuple[np.ndarray, float]:
    """`load_clip`, plus the seconds of leading silence it trimmed off: add it to a time measured in the clip to get
    the time in the original file (F23)."""
    path = Path(path)
    wav, sr = _read(path, target_sr)
    if not len(wav):
        raise ClipTooShortError(f"{path} is empty, minimum is {min_seconds}s")
    wav = quantize_16bit(wav)
    if sr != target_sr:
        wav = AF.resample(torch.from_numpy(np.ascontiguousarray(wav)), sr, target_sr).numpy()
    start, end = trim_bounds(wav)
    wav = band_limit(wav[start:end], target_sr)
    if len(wav) < int(min_seconds * target_sr):
        raise ClipTooShortError(f"{path} is {len(wav) / target_sr:.2f}s, minimum is {min_seconds}s")
    wav = wav[: int(max_seconds * target_sr)]
    return normalize(wav), start / target_sr


def load_clip(
    path: str | Path,
    target_sr: int = 16000,
    max_seconds: float = 10.0,
    min_seconds: float = 1.0,
) -> np.ndarray:
    """Return a 1-D float32 array: mono, `target_sr`, at most `max_seconds`, peak-normalised."""
    return load_clip_with_offset(path, target_sr, max_seconds, min_seconds)[0]
