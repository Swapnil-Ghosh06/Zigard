"""Download FLEURS Hindi (google/fleurs, hi_in, CC BY 4.0, ungated) as a second source of real clips.

Audio bytes are written unchanged (16 kHz float WAV); load_clip does all preprocessing. FLEURS has no
speaker ids, so each FLEURS split is pinned to the matching Zigard split (its train speakers differ
from its validation/test speakers).

Writes data/raw/fleurs/hi/<split>_<row>.wav, the unsplit part data/manifests/parts/hindi_fleurs.csv
and data/manifests/speaker_split_fleurs.json. Resumable: existing audio files are skipped.

    uv run python scripts/fetch_fleurs_hindi.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from zigard.data.manifest import MANIFEST_COLUMNS
from zigard.data.sources import FLEURS_SPLITS, drop_unloadable, fleurs_row, write_atomic

REPO = "google/fleurs"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    args = ap.parse_args()
    out_dir = args.data_dir / "raw/fleurs/hi"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for split in FLEURS_SPLITS:
        parquet = hf_hub_download(REPO, f"parquet-data/hi_in/{split}-00000-of-00001.parquet", repo_type="dataset")
        pf = pq.ParquetFile(parquet)
        row = 0
        for rg in range(pf.metadata.num_row_groups):
            table = pf.read_row_group(rg, columns=["id", "audio"]).to_pylist()
            for rec in table:
                path = out_dir / f"{split}_{row:05d}.wav"
                if not path.exists():
                    write_atomic(path, rec["audio"]["bytes"])
                rows.append(fleurs_row(rec, str(path), split))
                row += 1
        print(f"{split}: {row} clips", flush=True)

    df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    df, dropped = drop_unloadable(df)
    if len(dropped):
        print(f"dropped {len(dropped)} unreadable / too-short clips")
    parts = args.data_dir / "manifests/parts"
    parts.mkdir(parents=True, exist_ok=True)
    df.to_csv(parts / "hindi_fleurs.csv", index=False)
    mapping = {spk: FLEURS_SPLITS[spk.split("/")[1]] for spk in sorted(df.speaker.unique())}
    (args.data_dir / "manifests/speaker_split_fleurs.json").write_text(json.dumps(mapping, indent=1))
    print(f"\npart: {parts / 'hindi_fleurs.csv'} ({len(df)} rows, {len(mapping)} speaker keys)")


if __name__ == "__main__":
    main()
