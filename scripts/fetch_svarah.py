"""Fetch Svarah (ai4bharat/Svarah, CC BY 4.0, gated): Indian-accented English, 117 speakers. Test only (F22).

Streams the 3 parquet files row group by row group (HfFileSystem: no Hugging Face cache copy) and writes the audio
bytes unchanged to data/raw/svarah/. Every speaker goes to test; the part is not merged into a training manifest.

Writes data/manifests/parts/english_svarah.csv (split "test"). Resumable.

    uv run python scripts/fetch_svarah.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from zigard.data.manifest import MANIFEST_COLUMNS
from zigard.data.sources import SVARAH_SPEAKER_FIELDS, drop_unloadable, svarah_row, write_atomic

ROOT = "datasets/ai4bharat/Svarah/data"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    args = ap.parse_args()
    out_dir = args.data_dir / "raw/svarah"
    out_dir.mkdir(parents=True, exist_ok=True)

    fs = HfFileSystem()
    rows = []
    for path in sorted(fs.glob(f"{ROOT}/*.parquet")):
        with fs.open(path, block_size=2**20) as f:
            pf = pq.ParquetFile(f)
            for rg in range(pf.metadata.num_row_groups):
                meta = pf.read_row_group(rg, columns=["audio_filepath.path", *SVARAH_SPEAKER_FIELDS]).to_pylist()
                names = [Path(r["audio_filepath"]["path"]).name for r in meta]
                if not all((out_dir / n).exists() for n in names):  # only then stream the audio bytes
                    for n, rec in zip(names, pf.read_row_group(rg, columns=["audio_filepath"]).to_pylist()):
                        if not (out_dir / n).exists():
                            write_atomic(out_dir / n, rec["audio_filepath"]["bytes"])
                rows += [svarah_row(r, str(out_dir / n)) for n, r in zip(names, meta)]
            print(f"{path.rsplit('/', 1)[1]}: {pf.metadata.num_rows} clips", flush=True)

    df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS).drop_duplicates("path").assign(split="test")
    df, dropped = drop_unloadable(df)
    if len(dropped):
        print(f"dropped {len(dropped)} unreadable / too-short clips")
    parts = args.data_dir / "manifests/parts"
    parts.mkdir(parents=True, exist_ok=True)
    df.to_csv(parts / "english_svarah.csv", index=False)
    print(f"\npart: {parts / 'english_svarah.csv'} ({len(df)} rows, {df.speaker.nunique()} speakers)")


if __name__ == "__main__":
    main()
