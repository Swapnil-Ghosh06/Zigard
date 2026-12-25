import importlib.util
import re
from pathlib import Path

import pandas as pd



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
    assert len(gits) == 4 and all(re.search(r"@[0-9a-f]{40}", g) for g in gits)
    repos = set(re.findall(r'"((?:OpenMOSS-Team|Zyphra|SPRINGLab|Aratako|saryps-labs|maya-research|kyutai|speechbrain)/[^"]+)"', code))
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
