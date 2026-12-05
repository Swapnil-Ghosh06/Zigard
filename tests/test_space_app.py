"""The Hugging Face Space app (web/hf-space/app.py) and its builder (scripts/build_space.py)."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("gradio")
ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


app = _load("space_app", ROOT / "web/hf-space/app.py")
build_space = _load("build_space", ROOT / "scripts/build_space.py")


def test_span_never_zero_length():
    assert app._span(13.0, 13.4) == "0:13–0:14"
    assert app._span(0.3, 4.3) == "0:00–0:04"
    assert app._span(64.0, 68.0) == "1:04–1:08"


class FakePredictor:
    cal = {"window_cloned_threshold": 5.0, "window_unsure_threshold": 1.0}

    def __call__(self, path):
        from zigard.predict import Prediction
        return Prediction(score=-3.0, percent=10.0, verdict="likely real", windows=[(0.0, 4.0, -3.0)])


def test_upload_is_deleted_and_verdict_shown(tmp_path, monkeypatch):
    upload = tmp_path / "call.wav"
    upload.write_bytes(b"x" * 100)
    monkeypatch.setattr(app, "predictor", lambda: FakePredictor())
    monkeypatch.setattr(app, "probe_seconds", lambda p: 4.0)
    out = app.analyze(str(upload))
    assert "Sounds like a real person" in out
    assert not upload.exists()


def test_sample_copies_are_kept(tmp_path, monkeypatch):
    sample = tmp_path / "real_fleurs_hi.wav"
    sample.write_bytes(b"y" * 50)
    cached = tmp_path / "cache" / "real_fleurs_hi.wav"
    cached.parent.mkdir()
    cached.write_bytes(b"y" * 50)
    monkeypatch.setattr(app, "SAMPLES", [(sample, "real")])
    monkeypatch.setattr(app, "predictor", lambda: FakePredictor())
    monkeypatch.setattr(app, "probe_seconds", lambda p: 4.0)
    app.analyze(str(cached))
    assert cached.exists() and sample.exists()


def test_too_long_is_refused_and_deleted(tmp_path, monkeypatch):
    upload = tmp_path / "long.wav"
    upload.write_bytes(b"z")
    monkeypatch.setattr(app, "probe_seconds", lambda p: app.MAX_SECONDS + 1)
    assert "too long" in app.analyze(str(upload))
    assert not upload.exists()


def test_builder_refuses_indicvoices_samples(monkeypatch, tmp_path):
    monkeypatch.setattr(build_space, "SAMPLES", {"x.flac": Path("data/raw/indicvoices/hi/a.flac")})
    with pytest.raises(ValueError, match="not FLEURS"):
        build_space.build(tmp_path / "out")


def test_builder_samples_are_fleurs_and_parler_only():
    assert all(str(p).startswith(build_space.ALLOWED_SAMPLE_ROOTS) for p in build_space.SAMPLES.values())
    assert not any("indicvoices" in str(p).lower() for p in build_space.SAMPLES.values())


def test_status_says_waking_up_until_the_model_is_loaded(monkeypatch):
    monkeypatch.setattr(app, "_predictor", None)
    assert app.status("call.wav") == app.WAKING
    monkeypatch.setattr(app, "_predictor", object())
    assert app.status("call.wav") == app.CHECKING
    assert "Upload" in app.status(None)


def test_page_text_is_a_research_preview_without_numbers():
    page = "\n".join([app.INTRO, app.DISCLAIMER, app.PRIVACY, app.FOOTER])
    assert "research preview" in page.lower()
    assert "sole basis" in page and "deleted" in page and "consent" in page
    assert "All rights reserved" in page and "Swapnil Ghosh" in page
    assert "MIT)" not in page.replace("Resemble AI, MIT)", "").replace("MyShell AI, MIT)", "")
    assert "%" not in page and "1 in 5" not in page
    for banned in ("Zigard 2 (", "MLAAD", "IndicSynth", "EER"):
        assert banned not in page
