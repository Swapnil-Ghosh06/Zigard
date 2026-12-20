"""Generate Veena (Maya Research, Apache 2.0) Hindi speech for a jobs CSV. Needs a CUDA GPU (3.8B Llama + SNAC codec):
runs on the Kaggle image (torch, transformers) plus `pip install snac`, via scripts/kaggle/veena_gen.py.

    python scripts/gen/veena/run.py data/gen/veena/jobs.csv [--limit 3]

The job's speaker is a preset voice (`veena/<voice>`). Sampling follows the model card (temperature 0.4, top-p 0.9).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

REPO, SNAC_REPO, SR = "maya-research/Veena", "hubertsiuzdak/snac_24khz", 24000
SOS, EOS, SOH, EOH, SOA, EOA = 128257, 128258, 128259, 128260, 128261, 128262  # control tokens, from the model card
AUDIO_BASE = 128266
MAX_NEW = 1050  # 150 SNAC frames ~ 12.5 s; longer speech is cut at a whole frame (the model input caps at 10 s anyway)


def snac_codes(tokens: list[int]) -> list[list[int]]:
    """Audio tokens -> SNAC's 3 code levels (1, 2, 4 codes per 7-token frame). A trailing partial frame is dropped."""
    frames = [tokens[i:i + 7] for i in range(0, len(tokens) - len(tokens) % 7, 7)]
    if not frames:
        raise ValueError("no audio tokens generated")
    off = [[t - AUDIO_BASE - k * 4096 for k, t in enumerate(f)] for f in frames]
    levels = [[f[0] for f in off], [c for f in off for c in (f[1], f[4])], [c for f in off for c in (f[2], f[3], f[5], f[6])]]
    if any(not 0 <= c < 4096 for lvl in levels for c in lvl):
        raise ValueError("audio token out of its codebook")
    return levels


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs_csv", type=Path)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    import torch
    from snac import SNAC
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from zigard.data.generate import run_jobs

    tok = AutoTokenizer.from_pretrained(REPO)
    model = AutoModelForCausalLM.from_pretrained(REPO, torch_dtype=torch.float16).cuda().eval()  # T4: no bf16
    snac = SNAC.from_pretrained(SNAC_REPO).eval().cuda()

    def synth(job):
        voice = job.speaker.split("/", 1)[1]
        ids = [SOH, *tok.encode(f"<spk_{voice}> {job.text}", add_special_tokens=False), EOH, SOA, SOS]
        with torch.no_grad():
            out = model.generate(torch.tensor([ids], device="cuda"), max_new_tokens=MAX_NEW, do_sample=True,
                                 temperature=0.4, top_p=0.9, repetition_penalty=1.05,
                                 pad_token_id=tok.pad_token_id or EOA, eos_token_id=[EOS, EOA])
            audio = [t for t in out[0, len(ids):].tolist() if AUDIO_BASE <= t < AUDIO_BASE + 7 * 4096]
            codes = [torch.tensor([c], dtype=torch.int32, device="cuda") for c in snac_codes(audio)]
            wav = snac.decode(codes).squeeze().clamp(-1, 1).float().cpu().numpy()
        return wav, SR

    print(run_jobs(args.jobs_csv, synth, limit=args.limit), flush=True)


if __name__ == "__main__":
    main()
