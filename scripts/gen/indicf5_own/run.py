"""Generate IndicF5 (ai4bharat, gated) Hindi clones for a jobs CSV (F13; held-out tool, test_unseen only).

    uv run --project scripts/gen/indicf5_own python scripts/gen/indicf5_own/run.py data/gen/indicf5_own/jobs.csv \
        [--limit 3] [--device cuda]

IndicF5 needs the reference clip's transcript: <jobs dir>/ref_texts.csv (ref_path,ref_text), written by
scripts/kaggle/build_bundle.py. The reference is loaded with zigard's load_clip (<= 15 s, so the transcript still
matches) and written to a temporary 16 kHz WAV. Needs HF_TOKEN (gated repo) and, in practice, a CUDA GPU.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"  # a notebook parent passes its inline backend, which this env lacks
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from zigard.data.audio import load_clip  # noqa: E402
from zigard.data.generate import run_jobs  # noqa: E402

REPO = "ai4bharat/IndicF5"
SR = 24000
SEED = 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs_csv", type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    ref_texts = pd.read_csv(args.jobs_csv.parent / "ref_texts.csv", dtype=str, keep_default_na=False)
    ref_text = dict(zip(ref_texts.ref_path, ref_texts.ref_text))

    from transformers import AutoModel

    model = AutoModel.from_pretrained(REPO, trust_remote_code=True).to(args.device)
    tmp = Path(tempfile.mkdtemp())

    def synth(job):
        if not ref_text.get(job.ref_path):
            raise ValueError(f"no transcript for {job.ref_path}")
        torch.manual_seed(SEED)
        ref = tmp / "ref.wav"
        sf.write(ref, load_clip(ROOT / job.ref_path, max_seconds=15.0), 16000)
        audio = np.asarray(model(job.text, ref_audio_path=str(ref), ref_text=ref_text[job.ref_path]))
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        return audio.astype(np.float32), SR

    print(run_jobs(args.jobs_csv, synth, limit=args.limit), flush=True)


if __name__ == "__main__":
    main()
