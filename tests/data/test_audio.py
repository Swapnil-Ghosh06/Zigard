import subprocess

import numpy as np
import pytest
import soundfile as sf

from zigard.data.audio import ClipTooShortError, load_clip


def _sine(seconds, sr, freq=440.0, channels=1, amp=0.3):
    t = np.arange(int(seconds * sr)) / sr
    x = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return np.stack([x] * channels, axis=1) if channels > 1 else x


def test_stereo_48k_becomes_mono_16k(tmp_path):
    p = tmp_path / "s.wav"
    sf.write(p, _sine(2, 48000, channels=2), 48000)
    out = load_clip(p)
    assert out.ndim == 1
    assert len(out) == 32000
    assert out.dtype == np.float32


def test_truncates_to_max_seconds(tmp_path):
    p = tmp_path / "long.wav"
    sf.write(p, _sine(15, 16000), 16000)
    assert len(load_clip(p)) == 160000


def test_rejects_short_clip(tmp_path):
    p = tmp_path / "short.wav"
    sf.write(p, _sine(0.5, 16000), 16000)
    with pytest.raises(ClipTooShortError):
        load_clip(p)


def test_peak_normalised(tmp_path):
    p = tmp_path / "n.wav"
    sf.write(p, _sine(2, 16000, amp=0.1), 16000)
    assert np.isclose(np.abs(load_clip(p)).max(), 0.95, atol=1e-3)


def test_silent_clip_no_nan(tmp_path):
    p = tmp_path / "z.wav"
    sf.write(p, np.zeros(32000, dtype=np.float32), 16000)
    out = load_clip(p)
    assert not np.isnan(out).any()
    assert out.max() == 0


def test_mp3_loads(tmp_path):
    wav = tmp_path / "a.wav"
    mp3 = tmp_path / "a.mp3"
    sf.write(wav, _sine(2, 44100, channels=2), 44100)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(wav), str(mp3)], check=True)
    out = load_clip(mp3)
    assert out.ndim == 1
    assert abs(len(out) - 32000) <= 320
