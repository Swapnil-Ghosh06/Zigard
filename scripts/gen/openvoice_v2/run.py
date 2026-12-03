"""Generate OpenVoice V2 (MIT) voice conversions for a jobs CSV (F13): the content of `src_path` re-voiced with
the timbre of `ref_path`. Runs in its own uv project (Python 3.10; OpenVoice pins numpy 1.22):

    uv run --project scripts/gen/openvoice_v2 python scripts/gen/openvoice_v2/run.py data/gen/openvoice_v2/jobs.csv [--limit 3]

Only the tone-colour converter is used (language-independent). OpenVoice's default wavmark watermark is kept.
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
from huggingface_hub import hf_hub_download  # noqa: E402

from zigard.data.audio import load_clip  # noqa: E402
from zigard.data.generate import run_jobs  # noqa: E402

REPO = "myshell-ai/OpenVoiceV2"
SEED = 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs_csv", type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="cpu", help="OpenVoice's converter is small; CPU avoids MPS op gaps")
    args = ap.parse_args()

    from openvoice.api import ToneColorConverter

    conv = ToneColorConverter(hf_hub_download(REPO, "converter/config.json"), device=args.device)
    conv.load_ckpt(hf_hub_download(REPO, "converter/checkpoint.pth"))
    tmp = Path(tempfile.mkdtemp())

    def as_wav(path: str, name: str) -> str:
        out = tmp / name
        sf.write(out, load_clip(ROOT / path, max_seconds=10.0), 16000)
        return str(out)

    def synth(job):
        torch.manual_seed(SEED)
        src, ref = as_wav(job.src_path, "src.wav"), as_wav(job.ref_path, "ref.wav")
        src_se, tgt_se = conv.extract_se([src]), conv.extract_se([ref])
        return conv.convert(src, src_se, tgt_se), conv.hps.data.sampling_rate

    print(run_jobs(args.jobs_csv, synth, limit=args.limit), flush=True)


if __name__ == "__main__":
    main()
