import numpy as np
import pytest

from zigard.channel.recording import RECORDING_CONDITIONS, apply_recording, recording_fingerprint
from zigard.channel.simulator import presets_fingerprint

SR = 16000


def _voiceish(seconds=3.0):
    t = np.arange(int(seconds * SR)) / SR
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)  # syllable-rate envelope
    x = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate([180, 360, 540, 1200, 2500, 4000], 1))
    noise = np.random.default_rng(0).standard_normal(len(t)) * 0.01
    return (0.1 * env * x + noise).astype(np.float32)


EXPECTED = {"mp3_48k", "aac_48k", "agc", "noise_suppression", "mic_eq", "browser_mp3", "phone_memo_aac"}


def test_conditions_exist():
    assert set(RECORDING_CONDITIONS) == EXPECTED


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_length_kept_deterministic_and_changes_audio(name):
    x = _voiceish()
    a, b = apply_recording(x, name), apply_recording(x, name)
    assert a.dtype == np.float32 and len(a) == len(x)
    assert np.array_equal(a, b)  # same input -> same output (usable for cached augmentation)
    assert np.abs(a - x).max() > 1e-4  # not a no-op


def test_agc_lifts_quiet_speech():
    x = _voiceish() * 0.05
    rms = lambda v: float(np.sqrt(np.mean(v**2)))
    assert rms(apply_recording(x, "agc")) > 2 * rms(x)


def test_unknown_condition_raises():
    with pytest.raises(KeyError):
        apply_recording(_voiceish(), "studio")


def test_conditions_do_not_touch_phone_preset_fingerprint():
    assert isinstance(recording_fingerprint(), str) and recording_fingerprint() != presets_fingerprint()
