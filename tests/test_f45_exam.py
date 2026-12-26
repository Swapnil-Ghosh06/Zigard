import importlib.util
import re
import sys
import types
from pathlib import Path

import pandas as pd
import pytest



def _load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/kaggle/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


be, ef, lt = _load("build_exam_gen"), _load("exam_features"), _load("large_train")


def test_exam_jobs_use_only_real_test_voices_and_test_texts_once_each():
    rows = [(f"r{i}", 0, f"s{i % 5}", "test", "kathbath" if i % 2 else "fleurs") for i in range(20)]
    rows += [("train_real", 0, "x", "train", "fleurs"), ("fake", 1, "y", "test", "mlaad")]
    man = pd.DataFrame(rows, columns=["path", "label", "speaker", "split", "source"])
    texts = pd.DataFrame({"path": [f"t{i}" for i in range(12)], "split": ["test"] * 10 + ["train"] * 2,
                          "text": [f"{i:02d}" + "क" * 80 for i in range(12)]})
    jobs = be.pick_jobs(man, texts, 6)
    assert len(jobs) == 6 and all(j["path"].startswith("r") for j in jobs)
    assert len({j["path"] for j in jobs}) == 6 and len({j["speaker"] for j in jobs}) == 5
    assert len({j["text"] for j in jobs}) == 6 and not {j["text"][:2] for j in jobs} & {"10", "11"}


def test_exam_downloads_are_locked_to_exact_versions():
    code = (Path(__file__).parents[1] / "scripts/kaggle/exam_gen.py").read_text()
    gits = re.findall(r"git\+https://\S+", code)
    assert len(gits) == 5 and all(re.search(r"@[0-9a-f]{40}", g) for g in gits)
    repos = set(re.findall(r'"((?:OpenMOSS-Team|Zyphra|SPRINGLab|Aratako|saryps-labs|maya-research|kyutai|speechbrain|herimor|Supertone|KittenML|kenpath|hubertsiuzdak)/[^"]+)"', code))
    pinned = dict(re.findall(r'"([^"]+/[^"]+)": "([0-9a-f]{40})"', code))
    assert repos <= set(pinned)


def test_character_error_rate_ignores_punctuation_and_spaces():
    assert ef.cer("नमस्ते, आप कैसे हैं?", "नमस्ते आप कैसे हैं") == 0
    assert ef.cer("abcd", "abxd") == 0.25 and ef.cer("abcd", "") == 1


def test_exam_reals_are_only_the_real_test_unseen_clips(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "k_clean.npy").write_bytes(b"x")
    pd.DataFrame({"path": ["a", "b", "c"], "split": ["test_unseen", "test_unseen", "test"], "label": [0, 1, 0], "k": [1, 2, 1]}).to_csv(src / "rows.csv", index=False)
    d = lt.exam_reals(src, tmp_path / "dst")
    assert pd.read_csv(d / "rows.csv").values.tolist() == [["a", "exam", 0, 1]] and (d / "k_clean.npy").read_bytes() == b"x"


@pytest.mark.parametrize("part, x, new", [("exam", "f45", 0), ("exam2", "f49", 9)])
def test_exam_parts_score_the_fixed_heads_and_train_nothing(tmp_path, monkeypatch, part, x, new):
    inp, out, repo, bundle = (tmp_path / d for d in ("in", "out", "repo", "in/xlsr1b-bundle"))
    for d in (inp, out, repo, bundle):
        d.mkdir(parents=True, exist_ok=True)
    (bundle / "distill_train.py").touch()
    cols = ["path", "label", "speaker", "language", "system", "split", "source"]
    pd.DataFrame(columns=cols).to_csv(repo / "m.csv", index=False)
    for i in range(9):
        for name in ["f46-large", *(["f48-new"] if new else [])]:
            (inp / f"runs/{name}-seed{i}").mkdir(parents=True)
            (inp / f"runs/{name}-seed{i}/head.pt").touch()
    for d, row in [(f"{x}-features/1b", ["f", 1, "s", "hi", "maya2", "exam", "exam", 0]), (f"{x}-features/300m", ["f", 1, "s", "hi", "maya2", "exam", "exam", 0]),
                   ("xlsr1b-eval", ["r", 0, "s", "hi", "bonafide", "test_unseen", "x", 0]), ("xlsr300m-eval", ["r", 0, "s", "hi", "bonafide", "test_unseen", "x", 0])]:
        (inp / d).mkdir(parents=True)
        pd.DataFrame([row], columns=[*cols, "k"]).to_csv(inp / d / "rows.csv", index=False)
    calls = []
    stub = types.SimpleNamespace(MANIFEST="m.csv", PRESETS=["clean"], repo=lambda: repo, sh=lambda cmd, cwd: calls.append(list(map(str, cmd))),
                                 feature_dirs=lambda tag: sorted(p.parent for p in inp.rglob("rows.csv") if tag in str(p.relative_to(inp))))
    monkeypatch.setitem(sys.modules, "distill_train", stub)
    monkeypatch.setattr(lt, "IN", inp)
    monkeypatch.setattr(lt, "OUT", out)
    monkeypatch.setattr(lt, "PART", part)
    monkeypatch.setattr(lt, "exam_reals", lambda s, d, real=lt.exam_reals: real(s, tmp_path / d.name))
    lt.main()
    names = [c[c.index("--run-name") + 1] for c in calls if "scripts/score_cached.py" in c]
    assert names == [f"{x}-large-exam-seed{i}" for i in range(9)] + [f"{x}-new-exam-seed{i}" for i in range(new)] + [f"{x}-v2c2-exam-seed{i}" for i in range(3)]
    assert not any("scripts/train_head.py" in c for c in calls)
    assert pd.read_csv(out / "exam_manifest.csv").split.tolist() == ["exam", "exam"]


@pytest.mark.parametrize("new,member", [(False, "f46-large-seed"), (True, "f48-new-seed")])
def test_pack_part_builds_one_calibrated_run_from_nine_heads(tmp_path, monkeypatch, new, member):
    inp, out, repo = (tmp_path / d for d in ("in", "out", "repo"))
    (inp / "xlsr1b-bundle").mkdir(parents=True)
    (inp / "xlsr1b-bundle/distill_train.py").touch()
    (repo / "runs").mkdir(parents=True)
    for m in ("f46-large-seed", "f48-new-seed"):
        for i in range(9):
            (inp / f"runs/{m}{i}").mkdir(parents=True)
            (inp / f"runs/{m}{i}/head.pt").touch()
    calls = []

    def sh(cmd, cwd):
        cmd = list(map(str, cmd))
        calls.append(cmd)
        if "--run-name" in cmd:
            (repo / "runs" / f"2026-01-01-{cmd[cmd.index('--run-name') + 1]}").mkdir()

    monkeypatch.setitem(sys.modules, "distill_train", types.SimpleNamespace(
        MANIFEST="m.csv", PRESETS=["clean"], repo=lambda: repo, sh=sh, feature_dirs=lambda tag: [inp / tag]))
    monkeypatch.setattr(lt, "IN", inp)
    monkeypatch.setattr(lt, "OUT", out)
    monkeypatch.setattr(lt, "PART", "pack")
    monkeypatch.setattr(lt, "NEW", new)
    lt.main()
    assert [c[1] for c in calls] == [f"scripts/{s}.py" for s in ("import_kaggle_features", "build_ensemble", "score_cached", "calibrate")]
    assert sum(member in a for a in calls[1]) == 9 and sum("seed" in a for a in calls[1]) == 9
    run = f"runs/2026-01-01-{lt.PACKED}"
    assert calls[2][calls[2].index("--head") + 1] == calls[3][calls[3].index("--run") + 1] == run
    assert (out / run).is_dir() and (out / "runs/2026-01-01-v2c2l-on-v5-val").is_dir()


def test_f48_jobs_use_train_voices_and_train_texts():
    man = pd.DataFrame([("tr", 0, "a", "train", "fleurs"), ("te", 0, "b", "test", "fleurs"), ("f", 1, "c", "train", "x")],
                       columns=["path", "label", "speaker", "split", "source"])
    texts = pd.DataFrame({"path": ["p", "q", "r"], "split": ["train", "test", "train"], "text": ["क" * 80, "ख" * 80, "ग" * 150]})
    assert be.pick_jobs(man, texts, 1, split="train", chars=(70, 110)) == [dict(path="tr", speaker="a", text="क" * 80)]


def test_f48_training_adds_the_new_clips_and_never_scores_the_test_sets(tmp_path, monkeypatch):
    inp, repo = tmp_path / "in", tmp_path / "repo"
    (inp / "xlsr1b-bundle").mkdir(parents=True)
    (inp / "xlsr1b-bundle/distill_train.py").touch()
    (repo / "data/manifests").mkdir(parents=True)
    cols = ["path", "label", "speaker", "language", "system", "split", "source"]
    pd.DataFrame([["old", 0, "s", "hi", "bonafide", "train", "fleurs"]], columns=cols).to_csv(repo / "m.csv", index=False)
    for d, row in [("xlsr1b-fit", ["old", 0, "s", "hi", "bonafide", "train", "fleurs", 0]), ("f48-features", ["new", 1, "v", "hi", "libra", "train", "zigard_gen", 0]),
                   ("f46-practice", ["p", 1, "w", "hi", "mlaad/Voxtral", "practice", "mlaad", 0])]:
        (inp / d).mkdir()
        pd.DataFrame([row], columns=[*cols, "k"]).to_csv(inp / d / "rows.csv", index=False)
    calls = []
    monkeypatch.setitem(sys.modules, "distill_train", types.SimpleNamespace(
        MANIFEST="m.csv", PRESETS=["clean"], repo=lambda: repo, sh=lambda cmd, cwd: calls.append(list(map(str, cmd))), feature_dirs=lambda tag: [inp / tag]))
    for k, v in dict(IN=inp, OUT=tmp_path, PART="b", NEW=True).items():
        monkeypatch.setattr(lt, k, v)
    lt.main()
    assert pd.read_csv(repo / "data/manifests/hindi_v5_f48.csv").path.tolist() == ["old", "new", "p"]
    train = calls[1:]
    assert [c[c.index("--run-name") + 1] for c in train] == ["f48-new-seed3", "f48-new-seed4", "f48-new-seed5"]
    assert all(c[c.index("--score-splits") + 1:c.index("--run-name")] == ["practice"] for c in train)
    assert not any("eval" in a for a in calls[0])


def test_f48_test_scores_only_the_nine_new_heads(tmp_path, monkeypatch):
    inp = tmp_path / "in"
    (inp / "xlsr1b-bundle").mkdir(parents=True)
    (inp / "xlsr1b-bundle/distill_train.py").touch()
    for name in ("f48-new", "f46-large"):
        for i in range(9):
            (inp / f"2026-01-01-{name}-seed{i}").mkdir()
            (inp / f"2026-01-01-{name}-seed{i}/head.pt").touch()
    calls = []
    monkeypatch.setitem(sys.modules, "distill_train", types.SimpleNamespace(
        MANIFEST="m.csv", PRESETS=["clean"], repo=lambda: tmp_path, sh=lambda cmd, cwd: calls.append(list(map(str, cmd))), feature_dirs=lambda tag: [inp / tag]))
    for k, v in dict(IN=inp, OUT=tmp_path, PART="f48-test").items():
        monkeypatch.setattr(lt, k, v)
    lt.main()
    score = calls[1:]
    assert [c[c.index("--run-name") + 1] for c in score] == [f"f48-test-seed{i}" for i in range(9)]
    assert all("f48-new-seed" in c[c.index("--head") + 1] for c in score)
    assert all(c[c.index("--splits") + 1:c.index("--presets")] == ["test", "test_unseen"] for c in score)


def test_svara_tokens_become_three_snac_layers():
    torch = pytest.importorskip("torch")
    eg = _load("exam_gen")
    frames = torch.arange(14).reshape(2, 7) + 128266 + 4096 * torch.arange(7)
    a, b, c = eg.snac_layers(torch.cat([frames.flatten(), torch.tensor([128266])]))  # a cut-off third frame is dropped
    assert a.tolist() == [[0, 7]] and b.tolist() == [[1, 4, 8, 11]] and c.tolist() == [[2, 3, 5, 6, 9, 10, 12, 13]]
    with pytest.raises(ValueError):
        eg.snac_layers(frames.flatten().flip(0))
