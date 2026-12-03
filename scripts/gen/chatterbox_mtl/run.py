"""Generate Chatterbox Multilingual (MIT) Hindi clones for a jobs CSV (F13). Runs in its own uv project:

    uv run --project scripts/gen/chatterbox_mtl python scripts/gen/chatterbox_mtl/run.py data/gen/chatterbox_mtl/jobs.csv [--limit 3]

Each job's reference clip is loaded with zigard's load_clip (any format, 16 kHz) and written to a temporary WAV
for the voice prompt. Outputs keep Resemble's PerTh watermark (spec F13: not removed).
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from zigard.data.audio import load_clip  # noqa: E402
from zigard.data.generate import run_jobs  # noqa: E402

SEED = 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs_csv", type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    model = ChatterboxMultilingualTTS.from_pretrained(device=args.device)
    tmp = Path(tempfile.mkdtemp())

    def synth(job):
        torch.manual_seed(SEED)
        ref = tmp / "ref.wav"
        sf.write(ref, load_clip(ROOT / job.ref_path, max_seconds=10.0), 16000)
        wav = model.generate(job.text, language_id="hi", audio_prompt_path=str(ref))
        return wav.squeeze(0).cpu().numpy(), model.sr

    print(run_jobs(args.jobs_csv, synth, limit=args.limit), flush=True)


if __name__ == "__main__":
    main()
