"""Pack what the Kaggle AASIST fine-tune (F31, scripts/kaggle/aasist_finetune.py) needs, for a PRIVATE Kaggle dataset.

    uv run python scripts/kaggle/build_aasist_bundle.py --manifest data/manifests/hindi_v4.csv --out data/kaggle/aasist

Writes to --out:
  aasist_clips_NN.flac  every train/val/test/test_unseen clip's fixed 4 s clean crop (Zigard's own loader: trim,
                      band-limit, peak-normalise, crop at speech onset), back to back, 16-bit; clip k is
                      samples [k*64000, (k+1)*64000) of the parts joined in name order (parts of
                      PART clips, about 550 MB, so a failed upload only costs one part)
  aasist_rows.csv     split, path, label, system, source, speaker, k (a clip listed in two splits is stored once)
  aasist_config.json  the AASIST architecture config
  AASIST.pth          the published ASVspoof 2019 LA weights (clovaai/aasist, MIT) the fine-tune starts from
  zigard_src.tar      the package code; the kernel applies the phone presets with zigard.channel.simulator
  aasist_finetune.py  the kernel script

Includes gated IndicVoices audio: the Kaggle dataset must stay private (no redistribution).
"""

from __future__ import annotations

import argparse
import json
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from torch.utils.data import DataLoader

from zigard.data.dataset import ClipDataset
from zigard.data.manifest import read_manifest
from zigard.features.encode import load_with_retry
from zigard.models.aasist import CONFIG, WEIGHTS_PATH

SPLITS = ["train", "val", "test", "test_unseen"]
N = 64000  # 4 s at 16 kHz, Zigard's crop
REPO = Path(__file__).resolve().parents[2]
PART = 7500  # clips per FLAC part


def split_flac(path: Path) -> None:
    """Cut one FLAC into <stem>_00.flac, <stem>_01.flac, ... of PART clips each, then delete it."""
    with sf.SoundFile(path) as f:
        for n, block in enumerate(f.blocks(blocksize=PART * N, dtype="int16")):
            sf.write(path.with_name(f"{path.stem}_{n:02d}.flac"), block, 16000, subtype="PCM_16")
    path.unlink()


class _Indexed:
    """(i, ClipDataset item or None): a clip that fails twice is skipped, not fatal."""

    def __init__(self, ds: ClipDataset) -> None:
        self.ds = ds

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int):
        return i, load_with_retry(self.ds, i)[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    manifest = read_manifest(args.manifest)
    args.out.mkdir(parents=True, exist_ok=True)

    rows, seen, failed = [], {}, 0
    with sf.SoundFile(args.out / "aasist_clips.flac", "w", samplerate=16000, channels=1, subtype="PCM_16") as f:
        for split in SPLITS:
            ds = ClipDataset(manifest, split, channel="clean", clip_seconds=N / 16000, deterministic=True)
            for i, item in DataLoader(_Indexed(ds), batch_size=None, num_workers=args.workers):
                row = ds.df.iloc[i]
                if item is None:
                    failed += 1
                    continue
                if row.path not in seen:  # crops are deterministic, so a clip in two splits is the same audio
                    seen[row.path] = len(seen)
                    f.write(item["wav"].numpy())
                rows.append({**row[["split", "path", "label", "system", "source", "speaker"]].to_dict(), "k": seen[row.path]})
            print(f"{split}: {sum(r['split'] == split for r in rows)} of {len(ds)} clips", flush=True)
    split_flac(args.out / "aasist_clips.flac")
    pd.DataFrame(rows).to_csv(args.out / "aasist_rows.csv", index=False)
    (args.out / "aasist_config.json").write_text(json.dumps(CONFIG))
    shutil.copy(WEIGHTS_PATH, args.out / "AASIST.pth")
    shutil.copy(REPO / "scripts/kaggle/aasist_finetune.py", args.out / "aasist_finetune.py")
    with tarfile.open(args.out / "zigard_src.tar", "w") as t:
        t.add(REPO / "src/zigard", arcname="zigard", filter=lambda i: None if "__pycache__" in i.name else i)
    print(f"{len(seen)} unique clips, {failed} failed to load -> {args.out}")


if __name__ == "__main__":
    main()
