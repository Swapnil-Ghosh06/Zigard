import numpy as np
import pandas as pd
import soundfile as sf

from zigard.data.generate import (JOB_COLUMNS, gen_part, parler_speaker_split, plan_clone_jobs, plan_parler_jobs,
                                  plan_vc_jobs, run_jobs)
from zigard.data.manifest import MANIFEST_COLUMNS

SR = 16000


def _reals():
    rows = []
    for split, n_spk in [("train", 14), ("val", 3), ("test", 3)]:
        for src, key in [("kathbath", "hi-{}"), ("indicvoices", "indicvoices/{}")]:
            for s in range(n_spk):
                spk = key.format(f"{split}{s}")
                for c in range(3):
                    rows.append(dict(path=f"{src}/{split}/{s}_{c}.wav", label=0, speaker=spk, language="hi",
                                     system="bonafide", split=split, source=src))
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def _texts(reals):
    return pd.DataFrame({"path": reals.path, "split": reals.split, "source": reals.source,
                         "text": [f"वाक्य {i}" for i in range(len(reals))]})


def test_clone_jobs_same_split_and_foreign_text():
    reals = _reals()
    texts = _texts(reals)
    jobs = plan_clone_jobs(reals, texts, "chatterbox_mtl", n=60, seed=0)
    assert list(jobs.columns) == JOB_COLUMNS and len(jobs) == 60
    ref_split = dict(zip(reals.path, reals.split))
    text_of = dict(zip(texts.path, texts.text))
    text_split = dict(zip(texts.text, texts.split))
    assert (jobs.ref_path.map(ref_split) == jobs.split).all()
    assert (jobs.text.map(text_split) == jobs.split).all()
    assert (jobs.text != jobs.ref_path.map(text_of)).all()
    assert set(jobs.split) == {"train", "val", "test"} and jobs.job_id.is_unique
    assert (jobs.speaker == jobs.ref_path.map(dict(zip(reals.path, reals.speaker)))).all()
    assert jobs.out_path.str.startswith("data/gen/chatterbox_mtl/").all()


def test_clone_jobs_cap_per_speaker():
    reals = _reals()
    jobs = plan_clone_jobs(reals, _texts(reals), "chatterbox_mtl", n=500, per_speaker=2, seed=0)
    assert jobs.groupby("speaker").size().max() <= 2
    assert len(jobs) == reals.speaker.nunique() * 2  # capped: fewer than asked


def test_clone_jobs_balance_sources():
    reals = _reals()
    jobs = plan_clone_jobs(reals, _texts(reals), "chatterbox_mtl", n=60, seed=0)
    by_src = jobs.ref_path.str.split("/").str[0].value_counts()
    assert abs(by_src["kathbath"] - by_src["indicvoices"]) <= 0.1 * len(jobs)


def test_indicf5_jobs_only_test_speakers_and_test_unseen():
    reals = _reals()
    jobs = plan_clone_jobs(reals, _texts(reals), "indicf5_own", n=10, seed=0)
    test_spk = set(reals[reals.split == "test"].speaker)
    assert set(jobs.speaker) <= test_spk and set(jobs.split) == {"test_unseen"}


def test_vc_jobs_two_speakers_same_split():
    reals = _reals()
    jobs = plan_vc_jobs(reals, "openvoice_v2", n=40, seed=0)
    spk = dict(zip(reals.path, reals.speaker))
    split = dict(zip(reals.path, reals.split))
    assert (jobs.src_path.map(spk) != jobs.ref_path.map(spk)).all()
    assert (jobs.src_path.map(split) == jobs.split).all() and (jobs.ref_path.map(split) == jobs.split).all()
    assert (jobs.speaker == jobs.ref_path.map(spk)).all() and jobs.text.eq("").all()


def test_parler_jobs_pin_voices():
    reals = _reals()
    voices = [f"v{i}" for i in range(10)]
    mapping = parler_speaker_split(voices, seed=0)
    assert set(mapping) == {f"indic_parler/{v}" for v in voices} and set(mapping.values()) == {"train", "val", "test"}
    jobs = plan_parler_jobs(voices, _texts(reals), n=40, seed=0)
    assert (jobs.split == jobs.speaker.map(mapping)).all()
    assert (jobs.text.map(dict(zip(_texts(reals).text, reals.split))) == jobs.split).all()
    assert jobs.ref_path.eq("").all() and jobs.src_path.eq("").all()
    other = plan_parler_jobs(voices, _texts(reals), n=40, seed=0, tool="kokoro")
    assert other.speaker.str.startswith("kokoro/").all() and other.tool.eq("kokoro").all()


def _job(tmp_path, i, tool="chatterbox_mtl"):
    return dict(job_id=f"{tool}_train_{i:05d}", tool=tool, split="train", speaker=f"hi-{i}", ref_path="r.wav",
                src_path="", text="t", out_path=str(tmp_path / f"{i}.wav"))


def test_gen_part_drops_missing_and_short(tmp_path):
    rng = np.random.default_rng(0)
    jobs = pd.DataFrame([_job(tmp_path, i) for i in range(4)], columns=JOB_COLUMNS)
    sf.write(tmp_path / "0.wav", rng.uniform(-0.5, 0.5, 6 * SR).astype(np.float32), SR)  # good
    sf.write(tmp_path / "1.wav", rng.uniform(-0.5, 0.5, 2 * SR).astype(np.float32), SR)  # too short
    (tmp_path / "2.wav").write_bytes(b"not audio")  # unreadable
    rows, dropped = gen_part(jobs)  # 3.wav missing
    assert list(rows.columns) == MANIFEST_COLUMNS and rows.path.tolist() == [str(tmp_path / "0.wav")]
    assert rows.iloc[0][["label", "system", "source", "speaker"]].tolist() == [1, "chatterbox_mtl", "zigard_gen", "hi-0"]
    assert dict(zip(dropped.job_id.str[-1], dropped.reason)) == {"1": "short", "2": "unloadable", "3": "missing"}


def test_runner_skips_only_complete_outputs(tmp_path):
    jobs = pd.DataFrame([_job(tmp_path, i) for i in range(3)], columns=JOB_COLUMNS)
    jobs_csv = tmp_path / "jobs.csv"
    jobs.to_csv(jobs_csv, index=False)
    sf.write(tmp_path / "0.wav", np.zeros(SR, dtype=np.float32), SR)  # already done
    (tmp_path / "1.wav.part").write_bytes(b"half")  # leftover from a crash: not done
    calls = []

    def synth(job):
        calls.append(job.job_id)
        if job.job_id.endswith("2"):
            raise RuntimeError("model fell over")
        return np.full(SR, 0.1, dtype=np.float32), 24000

    counts = run_jobs(jobs_csv, synth)
    assert calls == ["chatterbox_mtl_train_00001", "chatterbox_mtl_train_00002"]
    assert counts == {"done_before": 1, "written": 1, "failed": 1}
    info = sf.info(tmp_path / "1.wav")
    assert info.samplerate == 24000 and info.subtype == "PCM_16" and not (tmp_path / "1.wav.part").exists()
    fails = pd.read_csv(f"{jobs_csv}.failures.csv")
    assert fails.job_id.tolist() == ["chatterbox_mtl_train_00002"] and "fell over" in fails.error[0]


def test_runner_writes_16bit_and_clips(tmp_path):
    jobs = pd.DataFrame([_job(tmp_path, 0)], columns=JOB_COLUMNS)
    jobs.to_csv(tmp_path / "jobs.csv", index=False)
    run_jobs(tmp_path / "jobs.csv", lambda job: (np.array([1.5, -2.0, 0.5], dtype=np.float32), SR))
    wav, _ = sf.read(tmp_path / "0.wav", dtype="int16")
    assert wav.tolist()[:2] == [32767, -32767] and abs(wav[2] - 16384) <= 1


def test_runner_prints_seconds_per_written_clip(tmp_path, capsys):
    jobs = pd.DataFrame([_job(tmp_path, i) for i in range(2)], columns=JOB_COLUMNS)
    jobs.to_csv(tmp_path / "jobs.csv", index=False)
    run_jobs(tmp_path / "jobs.csv", lambda job: (np.full(SR, 0.1, dtype=np.float32), SR))
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("clip ")]
    assert [l.split()[1] for l in lines] == ["chatterbox_mtl_train_00000", "chatterbox_mtl_train_00001"]
    assert all(l.split()[2].endswith("s") and float(l.split()[2][:-1]) >= 0 for l in lines)


def test_strip_tags_removes_transcript_tags_and_extra_spaces():
    from zigard.data.generate import strip_tags
    assert strip_tags("घर <unintelligible> जाओ [noise] अभी") == "घर जाओ अभी"
    assert strip_tags("<laugh>") == ""
    assert strip_tags("साफ़ वाक्य") == "साफ़ वाक्य"


def test_gen_part_drops_silent_output(tmp_path):
    jobs = pd.DataFrame([_job(tmp_path, 0)], columns=JOB_COLUMNS)
    sf.write(tmp_path / "0.wav", np.zeros(6 * SR, dtype=np.float32), SR)
    rows, dropped = gen_part(jobs)
    assert rows.empty and dropped.reason.tolist() == ["silent"]


def test_runner_fails_silent_or_nonfinite_output(tmp_path):
    jobs = pd.DataFrame([_job(tmp_path, i) for i in range(2)], columns=JOB_COLUMNS)
    jobs_csv = tmp_path / "jobs.csv"
    jobs.to_csv(jobs_csv, index=False)

    def synth(job):
        wav = np.zeros(SR * 5, dtype=np.float32)
        if job.job_id.endswith("1"):
            wav[100] = np.nan
        return wav, 24000

    counts = run_jobs(jobs_csv, synth)
    assert counts == {"done_before": 0, "written": 0, "failed": 2}
    assert not list(tmp_path.glob("*.wav"))
