"""Write the private Kaggle kernel zigard-f45-gen: exam_gen.py with its jobs (reference clip, speaker, text) written in.

    uv run python scripts/kaggle/build_exam_gen.py --limit 3     # trial; --limit 0 = all 200 jobs per tool
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from zigard.data.manifest import read_manifest

REPO = Path(__file__).resolve().parents[2]
USER = "swapnilgh0sh"


def pick_jobs(manifest: pd.DataFrame, texts: pd.DataFrame, n: int, seed: int = 45) -> list[dict]:
    """n jobs: real `test` clips spread over corpora and speakers, each with a different `test` text."""
    real = manifest[(manifest.split == "test") & (manifest.label == 0)].sample(frac=1.0, random_state=seed)
    real = real.assign(rank=real.groupby("speaker").cumcount(), turn=0)
    real = real.sort_values("rank", kind="stable")
    real["turn"] = real.groupby("source").cumcount()
    refs = real.sort_values("turn", kind="stable").head(n)
    t = texts[(texts.split == "test") & texts.text.str.len().between(70, 160)].drop_duplicates("text")
    t = t[~t.path.isin(refs.path)].sample(n, random_state=seed)
    return [dict(path=p, speaker=str(s), text=x) for p, s, x in zip(refs.path, refs.speaker, t.text)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=REPO / "build/kaggle-xlsr1b/kernel-f45-gen")
    a = ap.parse_args()
    jobs = pick_jobs(read_manifest(REPO / "data/manifests/hindi_v5.csv"),
                     pd.read_csv(REPO / "data/manifests/texts_hi.csv", keep_default_na=False), a.n)
    code = (REPO / "scripts/kaggle/exam_gen.py").read_text()
    assert "\nLIMIT = 3\nJOBS = []\n" in code
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "zigard-f45-gen.py").write_text(code.replace(
        "\nLIMIT = 3\nJOBS = []\n", f"\nLIMIT = {a.limit}\nJOBS = json.loads({json.dumps(json.dumps(jobs))})\n"))
    (a.out / "kernel-metadata.json").write_text(json.dumps(
        {"id": f"{USER}/zigard-f45-gen", "title": "zigard-f45-gen", "code_file": "zigard-f45-gen.py", "language": "python",
         "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
         "dataset_sources": [f"{USER}/zigard-aasist-bundle"] + [f"{USER}/zigard-aasist-clips-{i:02d}" for i in range(4)],
         "competition_sources": [], "kernel_sources": [], "machine_shape": "NvidiaTeslaT4"}, indent=1))
    print(f"{len(jobs)} jobs, {len({j['speaker'] for j in jobs})} speakers, limit {a.limit} -> {a.out}")


if __name__ == "__main__":
    main()
