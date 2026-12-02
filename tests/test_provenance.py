import json
import subprocess

import pandas as pd

from zigard.channel.simulator import PRESETS
from zigard.data import audio
from zigard.eval.harness import RESULT_COLUMNS, save_run
from zigard.provenance import run_provenance


def test_provenance_has_git_and_preprocess():
    p = run_provenance()
    assert len(p["git_sha"]) == 40 and isinstance(p["git_dirty"], bool)
    assert p["preprocess_version"] == audio.PREPROCESS_VERSION
    assert set(p["presets"]) == set(PRESETS) and p["feature_store"] is None
    assert len(p["presets_fingerprint"]) == 64


def test_provenance_flags_dirty_tree(tmp_path):
    git = ["git", "-C", str(tmp_path), "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run([*git, "init", "-q"], check=True)
    (tmp_path / "f.txt").write_text("a")
    subprocess.run([*git, "add", "f.txt"], check=True)
    subprocess.run([*git, "commit", "-qm", "x"], check=True)
    assert run_provenance(repo=tmp_path)["git_dirty"] is False
    (tmp_path / "f.txt").write_text("b")
    assert run_provenance(repo=tmp_path)["git_dirty"] is True


def test_save_run_embeds_provenance(tmp_path):
    save_run(tmp_path, pd.DataFrame(columns=RESULT_COLUMNS), {"model": "x"}, store_meta={"encoder": "e"})
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["model"] == "x" and cfg["provenance"]["feature_store"] == {"encoder": "e"}


def test_save_run_keeps_start_provenance(tmp_path):
    start = {**run_provenance(), "git_sha": "0" * 40, "git_dirty": True}
    save_run(tmp_path, pd.DataFrame(columns=RESULT_COLUMNS), {"model": "x"}, store_meta={"encoder": "e"},
             provenance=start)
    p = json.loads((tmp_path / "config.json").read_text())["provenance"]
    assert p["git_sha"] == "0" * 40 and p["git_dirty"] is True
    assert p["feature_store"] == {"encoder": "e"} and p["git_changed_during_run"] is True
