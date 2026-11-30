"""Load any audio file as a mono 16 kHz float32 clip, peak-normalised."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

TARGET_PEAK = 0.95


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


def normalize(wav: np.ndarray) -> np.ndarray:
    """Scale so the peak is TARGET_PEAK; silent input stays all-zero."""
    peak = float(np.abs(wav).max()) if wav.size else 0.0
    if peak < 1e-8:
        return np.zeros_like(wav, dtype=np.float32)
    return (wav * (TARGET_PEAK / peak)).astype(np.float32)


def load_clip(
    path: str | Path,
    target_sr: int = 16000,
    max_seconds: float = 10.0,
    min_seconds: float = 1.0,
) -> np.ndarray:
    """Return a 1-D float32 array: mono, `target_sr`, at most `max_seconds`, peak-normalised."""
    path = Path(path)
    wav, sr = _read(path, target_sr)
    if sr != target_sr:
        wav = AF.resample(torch.from_numpy(np.ascontiguousarray(wav)), sr, target_sr).numpy()
    if len(wav) < int(min_seconds * target_sr):
        raise ClipTooShortError(f"{path} is {len(wav) / target_sr:.2f}s, minimum is {min_seconds}s")
    wav = wav[: int(max_seconds * target_sr)]
    return normalize(wav)
