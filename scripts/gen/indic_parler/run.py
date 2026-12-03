"""Generate Indic Parler-TTS (Apache 2.0) Hindi speech for a jobs CSV (F13). Runs in its own uv project:

    uv run --project scripts/gen/indic_parler python scripts/gen/indic_parler/run.py data/gen/indic_parler/jobs.csv [--limit 3]

The job's speaker is a preset voice (`indic_parler/<Voice>`); the description names that voice and a speaking
style picked deterministically from the job id, so clips of one voice still vary in pace, pitch and expression.
"""

from __future__ import annotations

import argparse
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from zigard.data.generate import run_jobs  # noqa: E402

REPO = "ai4bharat/indic-parler-tts"
HINDI_VOICES = ["Rohit", "Divya", "Aman", "Rani"]
PACE = ["slow", "moderate", "slightly fast", "fast"]
PITCH = ["low", "moderate", "slightly high"]
TONE = ["monotone", "slightly expressive and animated", "expressive"]
ROOM = ["very close recording that almost has no background noise", "slightly distant recording with a little room echo",
        "close recording of high quality"]
SEED = 0


def description(voice: str, job_id: str) -> str:
    h = zlib.crc32(job_id.encode())
    pick = lambda xs, k: xs[(h >> (4 * k)) % len(xs)]  # noqa: E731
    return (f"{voice}'s voice is {pick(TONE, 0)}, with a {pick(PACE, 1)} pace and {pick(PITCH, 2)} pitch, "
            f"in a {pick(ROOM, 3)}.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs_csv", type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer

    model = ParlerTTSForConditionalGeneration.from_pretrained(REPO).to(args.device)
    tok = AutoTokenizer.from_pretrained(REPO)
    desc_tok = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)

    def synth(job):
        torch.manual_seed(SEED)
        voice = job.speaker.split("/", 1)[1]
        d = desc_tok(description(voice, job.job_id), return_tensors="pt").to(args.device)
        p = tok(job.text, return_tensors="pt").to(args.device)
        out = model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                             prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask)
        return out.to(torch.float32).cpu().numpy().squeeze(), model.config.sampling_rate

    print(run_jobs(args.jobs_csv, synth, limit=args.limit), flush=True)


if __name__ == "__main__":
    main()
