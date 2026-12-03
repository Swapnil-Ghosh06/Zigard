"""Fetch Lahaja (ai4bharat/Lahaja, CC BY 4.0, gated): Hindi from speakers of many native languages. Test only.

Streams the 4 parquet files row group by row group (HfFileSystem: no Hugging Face cache copy) and writes the
audio bytes unchanged to data/raw/lahaja/. Every Lahaja speaker goes to test.

Writes data/manifests/parts/hindi_lahaja.csv and data/manifests/speaker_split_lahaja.json. Resumable.

    uv run python scripts/fetch_lahaja.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from zigard.data.manifest import MANIFEST_COLUMNS
from zigard.data.sources import drop_unloadable, lahaja_row, write_atomic

ROOT = "datasets/ai4bharat/Lahaja/data"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    args = ap.parse_args()
    out_dir = args.data_dir / "raw/lahaja"
    out_dir.mkdir(parents=True, exist_ok=True)

    fs = HfFileSystem()
    rows = []
    for path in sorted(fs.glob(f"{ROOT}/*.parquet")):
        shard = path.rsplit("/", 1)[1].removesuffix(".parquet")
        with fs.open(path, block_size=2**20) as f:
            pf = pq.ParquetFile(f)
            for rg in range(pf.metadata.num_row_groups):
                stem = f"{shard}_rg{rg}"
                n = pf.metadata.row_group(rg).num_rows
                done = {p.stem: p for p in out_dir.glob(f"{stem}_*.*") if not p.name.endswith(".part")}
                cols = ["sp_id"] if len(done) == n else ["sp_id", "audio_filepath"]
                for r, rec in enumerate(pf.read_row_group(rg, columns=cols).to_pylist()):
                    name = f"{stem}_{r:05d}"
                    if name not in done:
                        audio = rec["audio_filepath"]
                        ext = Path(audio.get("path") or "x.wav").suffix or ".wav"
                        done[name] = out_dir / f"{name}{ext}"
                        write_atomic(done[name], audio["bytes"])
                    rows.append(lahaja_row(rec, str(done[name])))
                print(f"{shard} rg{rg}: {n} clips", flush=True)

    df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    df, dropped = drop_unloadable(df)
    if len(dropped):
        print(f"dropped {len(dropped)} unreadable / too-short clips")
    parts = args.data_dir / "manifests/parts"
    parts.mkdir(parents=True, exist_ok=True)
    df.to_csv(parts / "hindi_lahaja.csv", index=False)
    mapping = {spk: "test" for spk in sorted(df.speaker.unique())}
    (args.data_dir / "manifests/speaker_split_lahaja.json").write_text(json.dumps(mapping, indent=1))
    print(f"\npart: {parts / 'hindi_lahaja.csv'} ({len(df)} rows, {len(mapping)} speakers)")


if __name__ == "__main__":
    main()
