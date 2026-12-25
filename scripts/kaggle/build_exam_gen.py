"""Write the private Kaggle kernel zigard-f45-gen (or --name): exam_gen.py with its jobs (reference clip, speaker, text) written in.

    uv run python scripts/kaggle/build_exam_gen.py --limit 3     # trial; --limit 0 = all 200 jobs per tool
    uv run python scripts/kaggle/build_exam_gen.py --name f45-gen-a --tools maya2 indic_mio pocket_hindi
    uv run python scripts/kaggle/build_exam_gen.py --name f48-gen --tools libra audio8 --train --n 500 --limit 3
    uv run python scripts/kaggle/build_exam_gen.py --name f49-gen-cpu --tools voxtream3 supertonic kitten --cpu --limit 3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from zigard.data.manifest import read_manifest

REPO = Path(__file__).resolve().parents[2]
USER = "swapnilgh0sh"


def pick_jobs(manifest: pd.DataFrame, texts: pd.DataFrame, n: int, seed: int = 45, split: str = "test", chars: tuple[int, int] = (70, 160)) -> list[dict]:
    """n jobs: real clips of `split` spread over corpora and speakers, each with a different text of the same split."""
    real = manifest[(manifest.split == split) & (manifest.label == 0)].sample(frac=1.0, random_state=seed)
    real = real.assign(rank=real.groupby("speaker").cumcount(), turn=0)
    real = real.sort_values("rank", kind="stable")
    real["turn"] = real.groupby("source").cumcount()
    refs = real.sort_values("turn", kind="stable").head(n)
    t = texts[(texts.split == split) & texts.text.str.len().between(*chars)].drop_duplicates("text")
    t = t[~t.path.isin(refs.path)].sample(n, random_state=seed)
    return [dict(path=p, speaker=str(s), text=x) for p, s, x in zip(refs.path, refs.speaker, t.text)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--name", default="f45-gen")
    ap.add_argument("--tools", nargs="*", default=[], choices=["moss", "zonos3", "indic_mio", "pocket_hindi", "maya2", "libra", "audio8",
                                                                "voxtream3", "supertonic", "kitten", "svara"])
    ap.add_argument("--cpu", action="store_true", help="F49: a kernel without a GPU, for tools that run on a CPU")
    ap.add_argument("--train", action="store_true", help="F48: training clips (train references and shorter train texts)")
    a = ap.parse_args()
    out, slug = REPO / f"build/kaggle-xlsr1b/kernel-{a.name}", f"zigard-{a.name}"
    jobs = pick_jobs(read_manifest(REPO / "data/manifests/hindi_v5.csv"),
                     pd.read_csv(REPO / "data/manifests/texts_hi.csv", keep_default_na=False), a.n,
                     **(dict(split="train", chars=(70, 110)) if a.train else {}))
    code = (REPO / "scripts/kaggle/exam_gen.py").read_text()
    for line in ["\nLIMIT = 3\n", "\nONLY = []  #", "\nJOBS = []\n", '\nSPLIT = "test"  #']:
        assert code.count(line) == 1, line
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{slug}.py").write_text(code.replace("\nLIMIT = 3\n", f"\nLIMIT = {a.limit}\n").replace(
        "\nONLY = []  #", f"\nONLY = {a.tools}  #").replace('\nSPLIT = "test"  #', f'\nSPLIT = "{"train" if a.train else "test"}"  #').replace("\nJOBS = []\n", f"\nJOBS = json.loads({json.dumps(json.dumps(jobs))})\n"))
    (out / "kernel-metadata.json").write_text(json.dumps(
        {"id": f"{USER}/{slug}", "title": slug, "code_file": f"{slug}.py", "language": "python",
         "kernel_type": "script", "is_private": True, "enable_gpu": not a.cpu, "enable_tpu": False, "enable_internet": True,
         "dataset_sources": [f"{USER}/zigard-aasist-bundle"] + [f"{USER}/zigard-aasist-clips-{i:02d}" for i in range(4)],
         "competition_sources": [], "kernel_sources": [], **({} if a.cpu else {"machine_shape": "NvidiaTeslaT4"})}, indent=1))
    print(f"{len(jobs)} jobs, {len({j['speaker'] for j in jobs})} speakers, limit {a.limit}, tools {a.tools or "all"} -> {out}")


if __name__ == "__main__":
    main()
