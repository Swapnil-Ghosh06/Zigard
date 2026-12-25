import importlib.util
import re
from pathlib import Path

import pandas as pd

spec = importlib.util.spec_from_file_location("build_exam_gen", Path(__file__).parents[1] / "scripts/kaggle/build_exam_gen.py")
be = importlib.util.module_from_spec(spec)
spec.loader.exec_module(be)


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
