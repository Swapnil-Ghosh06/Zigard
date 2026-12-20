"""Generate Kokoro-82M (Apache 2.0) Hindi speech for a jobs CSV. Runs in its own uv project, on CPU in minutes:

    uv run --project scripts/gen/kokoro python scripts/gen/kokoro/run.py data/gen/kokoro/jobs.csv [--limit 3]

The job's speaker is a Hindi preset voice (`kokoro/<voice>`); speed is picked deterministically from the job id
(0.85-1.15) so clips of one voice still vary in pace.
"""

from __future__ import annotations

import argparse
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from zigard.data.generate import run_jobs  # noqa: E402

REPO = "hexgrad/Kokoro-82M"
SPEEDS = [0.85, 0.95, 1.0, 1.05, 1.15]
SR = 24000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs_csv", type=Path)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    from kokoro import KPipeline

    pipe = KPipeline(lang_code="h", repo_id=REPO, device="cpu")

    def synth(job):
        voice = job.speaker.split("/", 1)[1]
        speed = SPEEDS[zlib.crc32(job.job_id.encode()) % len(SPEEDS)]
        parts = [np.asarray(r.audio, dtype=np.float32) for r in pipe(job.text, voice=voice, speed=speed)]
        if not parts:
            raise ValueError("kokoro returned no audio")
        return np.concatenate(parts), SR

    print(run_jobs(args.jobs_csv, synth, limit=args.limit), flush=True)


if __name__ == "__main__":
    main()
