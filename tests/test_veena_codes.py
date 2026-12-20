import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("veena_run", Path(__file__).parents[1] / "scripts/gen/veena/run.py")
veena = importlib.util.module_from_spec(spec)
spec.loader.exec_module(veena)


def test_snac_codes_deinterleaves_frames_and_drops_partial():
    frame = [veena.AUDIO_BASE + k * 4096 + 10 * k for k in range(7)]  # code at position k = 10k
    levels = veena.snac_codes(frame * 2 + frame[:3])
    assert levels == [[0, 0], [10, 40, 10, 40], [20, 30, 50, 60, 20, 30, 50, 60]]


def test_snac_codes_rejects_empty_and_wrong_codebook():
    with pytest.raises(ValueError):
        veena.snac_codes([1, 2, 3])
    with pytest.raises(ValueError):
        veena.snac_codes([veena.AUDIO_BASE + 4096] * 7)  # position 0 holding a level-1 code
