import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from zigard.data.audio import ClipTooShortError
from zigard.predict import NoSpeechError, Prediction, calibrate
from zigard.service import create_app, summarize

CAL = calibrate(np.linspace(-20, 0, 1000), "sha")  # window thresholds: unsure ~ -2, cloned ~ -0.2


def _pred(verdict, windows, percent=50.0):
    scores = [s for _, _, s in windows if s is not None]
    return Prediction(max(scores), percent, verdict, windows)


REAL = _pred("likely real", [(0.0, 4.0, -15.0), (4.0, 8.0, -12.0), (8.0, 12.0, None), (8.5, 12.5, -14.0)], 40.0)
UNSURE = _pred("unsure", [(0.0, 4.0, -1.0), (4.0, 8.0, -12.0), (8.0, 12.0, -1.5)], 95.0)
CLONED = _pred("likely cloned", [(0.0, 4.0, 5.0), (4.0, 8.0, 3.0), (8.0, 12.0, -15.0)], 99.9)


def test_summarize_real_has_plain_words_and_no_scores():
    out = summarize(REAL, CAL, seconds=12.5, model="v2")
    assert out["verdict"] == "likely_real" and out["headline"] == "Sounds like a real person"
    assert [w["level"] for w in out["timeline"]] == ["real", "real", "silence", "real"]
    assert out["suspicious"] == []
    text = json.dumps(out)
    assert "score" not in text and "percent" not in text and "-15" not in text


def test_summarize_unsure_names_the_strongest_part_and_why_real_audio_can_do_this():
    out = summarize(UNSURE, CAL, seconds=12.0, model="v2")
    assert out["verdict"] == "unsure"
    assert out["suspicious"][0] == {"start_s": 0.0, "end_s": 4.0, "level": "unsure", "label": "0:00-0:04"}
    assert "0:00-0:04" in out["reason"] and "English" in out["reason"]


def test_summarize_merges_touching_and_overlapping_flagged_windows_into_ranges():
    out = summarize(CLONED, CAL, seconds=12.0, model="v2")
    assert out["verdict"] == "likely_cloned" and out["headline"] == "Sounds like a cloned voice"
    assert [s["label"] for s in out["suspicious"]] == ["0:00-0:08"]  # 0-4 and 4-8 touch: one part
    assert out["suspicious"][0]["level"] == "cloned" and "1 part" in out["reason"]
    overlap = _pred("likely cloned", [(0.0, 4.0, -15.0), (4.0, 8.0, 3.0), (6.5, 10.5, 4.0)], 99.9)
    assert [s["label"] for s in summarize(overlap, CAL, 10.5, "v2")["suspicious"]] == ["0:04-0:10"]


def test_summarize_strongest_range_first_and_level_is_the_worst_window():
    mixed = _pred("unsure", [(0.0, 4.0, -1.0), (4.0, 8.0, -15.0), (8.0, 12.0, 3.0), (12.0, 16.0, -1.5)], 98.0)
    out = summarize(mixed, CAL, 16.0, "v2")
    assert [(s["label"], s["level"]) for s in out["suspicious"]] == [("0:08-0:16", "cloned"), ("0:00-0:04", "unsure")]


def test_summarize_says_whole_recording_when_one_range_covers_it():
    whole = _pred("likely cloned", [(0.0, 4.0, 5.0), (4.0, 8.0, 3.0), (5.0, 9.0, 4.0)], 99.9)
    assert "whole recording" in summarize(whole, CAL, 9.0, "v2")["reason"]


def test_summarize_adds_short_recording_note():
    assert any("Short" in n for n in summarize(UNSURE, CAL, seconds=6.0, model="v2")["notes"])
    assert not any("Short" in n for n in summarize(UNSURE, CAL, seconds=30.0, model="v2")["notes"])


class FakePredictor:
    cal = CAL

    def __init__(self, result=UNSURE, error=None):
        self.result, self.error, self.paths = result, error, []

    def __call__(self, path):
        self.paths.append(path)
        if self.error:
            raise self.error
        return self.result


def _client(predictor=None, max_bytes=10_000):
    fake = predictor or FakePredictor()
    app = create_app(load_predictor=lambda run: fake, duration=lambda path: 12.0, max_upload_bytes=max_bytes)
    return TestClient(app), fake


def _upload(client, data=b"RIFF....fake", name="call.mp3", **form):
    return client.post("/analyze", files={"file": (name, io.BytesIO(data), "audio/mpeg")}, data=form)


def test_health_and_models():
    client, _ = _client()
    assert client.get("/health").json()["status"] == "ok"
    models = client.get("/models").json()["models"]
    default = [m for m in models if m["default"]]
    assert len(default) == 1 and default[0]["id"] == "v2"
    assert {m["id"] for m in models} >= {"v2", "v1"}


def test_models_use_product_display_names():
    # F24: people see "Zigard 2" etc.; the ids and run folders stay v1/v2/v2c
    client, _ = _client()
    labels = {m["id"]: m["label"] for m in client.get("/models").json()["models"]}
    assert labels == {"v2": "Zigard 2", "v1": "Zigard 1", "v2c": "Zigard 2 Open", "v2c1": "Zigard 2.1 Open",
                      "v2c2": "Zigard 2.2 Open", "v2c2l": "Zigard 2.2 Open Large"}


def test_analyze_returns_summary_and_keeps_file_extension():
    client, fake = _client()
    r = _upload(client)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["verdict"] == "unsure" and body["model"]["id"] == "v2" and body["seconds"] == 12.0
    assert fake.paths[0].endswith(".mp3")


def test_analyze_unknown_model_is_404():
    client, _ = _client()
    r = _upload(client, model="v9")
    assert r.status_code == 404 and "v9" in r.json()["detail"]["message"]


@pytest.mark.parametrize("error,code", [(ClipTooShortError("short"), "too_short"), (NoSpeechError("quiet"), "no_speech"),
                                        (RuntimeError("bad mp3"), "unreadable")])
def test_analyze_errors_are_plain_422s(error, code):
    client, _ = _client(FakePredictor(error=error))
    r = _upload(client)
    assert r.status_code == 422 and r.json()["detail"]["code"] == code
    assert "bad mp3" not in r.json()["detail"]["message"]  # no internals leaked


def test_analyze_rejects_empty_and_oversized_uploads():
    client, fake = _client(max_bytes=100)
    assert _upload(client, data=b"").status_code == 422
    r = _upload(client, data=b"x" * 101)
    assert r.status_code == 413 and r.json()["detail"]["code"] == "too_large"
    assert fake.paths == []


def test_analyze_rejects_recordings_over_the_length_limit():
    fake = FakePredictor()
    app = create_app(load_predictor=lambda run: fake, duration=lambda path: 3600.0)
    r = _upload(TestClient(app))
    assert r.status_code == 413 and r.json()["detail"]["code"] == "too_long" and fake.paths == []


def test_model_that_fails_to_load_is_a_503_not_blamed_on_the_file():
    from zigard.predict import StaleCalibrationError

    def broken(run):
        raise StaleCalibrationError("calibration.json was made for another head.pt")

    client = TestClient(create_app(load_predictor=broken, duration=lambda path: 12.0))
    r = _upload(client)
    assert r.status_code == 503 and r.json()["detail"]["code"] == "model_unavailable"
    assert "file" not in r.json()["detail"]["message"].lower() and "head.pt" not in r.json()["detail"]["message"]


# F23 ---------------------------------------------------------------------------------------------------------------

def test_timeline_clips_the_overlapping_final_window_so_it_cannot_hide_a_flagged_part():
    pred = _pred("likely cloned", [(0.0, 4.0, -15.0), (4.0, 8.0, 3.0), (5.0, 9.0, -15.0)], 99.9)
    tl = summarize(pred, CAL, 9.0, "v2")["timeline"]
    assert [(t["start_s"], t["end_s"], t["level"]) for t in tl] == [(0.0, 4.0, "real"), (4.0, 8.0, "cloned"),
                                                                   (8.0, 9.0, "real")]


def test_timeline_clipping_keeps_silence_and_original_file_offsets():
    pred = _pred("likely real", [(1.5, 5.5, -15.0), (5.5, 9.5, None), (6.0, 10.0, -14.0)], 30.0)
    tl = summarize(pred, CAL, 10.0, "v2")["timeline"]
    assert [(t["start_s"], t["end_s"], t["level"]) for t in tl] == [(1.5, 5.5, "real"), (5.5, 9.5, "silence"),
                                                                   (9.5, 10.0, "real")]


def test_reason_when_unsure_but_no_single_part_stands_out():
    calm = _pred("unsure", [(0.0, 4.0, -5.0), (4.0, 8.0, -5.0), (8.0, 12.0, -5.0)], 92.0)  # all below unsure line
    out = summarize(calm, CAL, 12.0, "v2")
    assert out["suspicious"] == [] and "1 part" not in out["reason"]
    assert "no single part" in out["reason"].lower()


def test_reason_when_cloned_but_no_window_reaches_the_cloned_level():
    adds_up = _pred("likely cloned", [(0.0, 4.0, -1.0), (4.0, 8.0, -15.0), (8.0, 12.0, -1.5)], 99.5)
    out = summarize(adds_up, CAL, 12.0, "v2")
    assert "machine-made" in out["reason"] and "1 part sounded machine-made" not in out["reason"]
    assert "0:00-0:04" in out["reason"]


def test_short_note_uses_speech_union_not_the_sum_of_overlapping_windows():
    # windows 0-4, 4-8, 5-9 = 9 s of speech (the sum would be 12 s)
    pred = _pred("likely real", [(0.0, 4.0, -15.0), (4.0, 8.0, -14.0), (5.0, 9.0, -14.0)], 30.0)
    assert any("Short" in n for n in summarize(pred, CAL, 12.0, "v2")["notes"])


def test_missing_ffprobe_is_a_structured_503():
    def no_ffprobe(path):
        raise FileNotFoundError("ffprobe")

    fake = FakePredictor()
    client = TestClient(create_app(load_predictor=lambda run: fake, duration=no_ffprobe))
    r = _upload(client)
    assert r.status_code == 503 and r.json()["detail"]["code"] == "model_unavailable" and fake.paths == []


def test_probe_seconds_turns_os_errors_into_service_errors(monkeypatch):
    import subprocess

    from zigard import service

    def boom(*a, **k):
        raise FileNotFoundError("ffprobe")

    monkeypatch.setattr(subprocess, "run", boom)
    with pytest.raises(service.ServiceUnavailable):
        service.probe_seconds("x.mp3")


def test_samples_list_and_serve(tmp_path):
    clip = tmp_path / "real.wav"
    clip.write_bytes(b"RIFF fake wav")
    samples = {"real": dict(path=clip, label="Real Hindi call", media_type="audio/wav", credit="Kathbath, CC BY 4.0"),
               "cloned": dict(path=tmp_path / "missing.wav", label="Cloned", media_type="audio/wav", credit="x")}
    client = TestClient(create_app(load_predictor=lambda run: FakePredictor(), samples=samples))
    listed = {s["id"]: s for s in client.get("/samples").json()["samples"]}
    assert listed["real"]["available"] is True and listed["cloned"]["available"] is False
    assert listed["real"]["url"] == "/samples/real" and "path" not in listed["real"]  # no server paths leaked
    r = client.get("/samples/real")
    assert r.status_code == 200 and r.content == b"RIFF fake wav" and r.headers["content-type"] == "audio/wav"
    assert client.get("/samples/cloned").status_code == 404
    assert client.get("/samples/../../etc/passwd").status_code == 404
    assert client.get("/samples/nope").json()["detail"]["code"] == "unknown_sample"


def test_samples_answer_head_requests(tmp_path):
    clip = tmp_path / "real.wav"
    clip.write_bytes(b"RIFF fake wav")
    samples = {"real": dict(path=clip, label="Real", media_type="audio/wav", credit="c"),
               "cloned": dict(path=tmp_path / "missing.wav", label="Cloned", media_type="audio/wav", credit="c")}
    client = TestClient(create_app(load_predictor=lambda run: FakePredictor(), samples=samples))
    assert client.head("/samples").status_code == 200
    r = client.head("/samples/real")
    assert r.status_code == 200 and r.content == b"" and r.headers["content-type"] == "audio/wav"
    assert client.head("/samples/cloned").status_code == 404
