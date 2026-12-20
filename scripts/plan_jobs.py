"""Write data/gen/<tool>/jobs.csv for one generator (F13). Pure planning: no audio is made.

    uv run python scripts/plan_jobs.py --tool chatterbox_mtl --n 500
    uv run python scripts/plan_jobs.py --tool openvoice_v2 --n 2000
    uv run python scripts/plan_jobs.py --tool indic_parler --n 2000
    uv run python scripts/plan_jobs.py --tool indicf5_own --n 1000
    uv run python scripts/plan_jobs.py --tool kokoro --n 800
    uv run python scripts/plan_jobs.py --tool veena --n 1000

Reals = Kathbath reals of hindi_v2.csv (their v2 split) + the IndicVoices part (split from its speaker map).
Texts = data/manifests/texts_hi.csv. Refuses to overwrite an existing jobs.csv (job ids name output files).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from zigard.data.generate import GEN_ROOT, plan_clone_jobs, plan_parler_jobs, plan_vc_jobs

CLONE_TOOLS = {"chatterbox_mtl", "indicf5_own"}
VC_TOOLS = {"openvoice_v2"}
PRESET_VOICES = {"indic_parler": ["Rohit", "Divya", "Aman", "Rani"],  # the model card's Hindi preset voices
                 "kokoro": ["hf_alpha", "hf_beta", "hm_omega", "hm_psi"],  # Kokoro-82M VOICES.md, Hindi
                 "veena": ["kavya", "agastya", "maitri", "vinaya"]}  # Veena model card


def load_reals(d: Path) -> pd.DataFrame:
    v2 = pd.read_csv(d / "manifests/hindi_v2.csv", keep_default_na=False)
    kath = v2[(v2.label == 0) & (v2.source == "kathbath") & (v2.split != "test_unseen")]
    iv = pd.read_csv(d / "manifests/parts/hindi_indicvoices.csv", keep_default_na=False)
    iv["split"] = iv.speaker.map(json.loads((d / "manifests/speaker_split_indicvoices.json").read_text()))
    return pd.concat([kath, iv], ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tool", required=True, choices=sorted(CLONE_TOOLS | VC_TOOLS | set(PRESET_VOICES)))
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    args = ap.parse_args()
    out = Path(GEN_ROOT) / args.tool / "jobs.csv"
    if out.exists():
        raise SystemExit(f"{out} exists; delete it (and its outputs) to re-plan")

    texts = pd.read_csv(args.data_dir / "manifests/texts_hi.csv", keep_default_na=False)
    if args.tool in PRESET_VOICES:
        jobs = plan_parler_jobs(PRESET_VOICES[args.tool], texts, args.n, seed=args.seed, tool=args.tool)
    elif args.tool in VC_TOOLS:
        jobs = plan_vc_jobs(load_reals(args.data_dir), args.tool, args.n, seed=args.seed)
    else:
        jobs = plan_clone_jobs(load_reals(args.data_dir), texts, args.tool, args.n, seed=args.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    jobs.to_csv(out, index=False)
    print(f"{out}: {len(jobs)} jobs, {jobs.speaker.nunique()} speakers")
    print(jobs.split.value_counts().to_string())


if __name__ == "__main__":
    main()
