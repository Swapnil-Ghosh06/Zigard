"""Collect Hindi transcripts of the real clips, for TTS/clone jobs (F13): data/manifests/texts_hi.csv (path,split,source,text).

Reads only text columns: Kathbath via data/meta/kathbath_hindi_meta.parquet (shard, row_group, rg_offset by file
name), FLEURS `transcription` from its cached parquet, IndicVoices `text` from the row groups the fetch kept (file
names carry shard, row group and row). Splits: Kathbath/FLEURS from hindi_v2.csv (test_unseen copies ignored),
IndicVoices from speaker_split_indicvoices.json. Keeps texts of --min-chars..--max-chars characters, so a TTS
output lands roughly in 4-15 s.

    uv run python scripts/collect_texts.py
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download

from zigard.data.generate import strip_tags

KATH_ROOT = "datasets/ai4bharat/Kathbath/hindi"
IV_ROOT = "datasets/ai4bharat/IndicVoices/hindi"


def _read_texts(fs: HfFileSystem, shard: str, row_group: int, col: str = "text") -> list[str]:
    with fs.open(shard, block_size=2**20) as f:
        return pq.ParquetFile(f).read_row_group(int(row_group), columns=[col]).column(col).to_pylist()


def kathbath(fs: HfFileSystem, v2: pd.DataFrame, meta_path: Path) -> pd.DataFrame:
    k = v2[v2.source == "kathbath"].copy()
    k["fname"] = k.path.map(lambda p: Path(p).name)
    meta = pd.read_parquet(meta_path).drop_duplicates("fname").set_index("fname")
    k = k.join(meta[["shard", "row_group", "rg_offset"]], on="fname")
    texts = {}
    for (shard, rg), g in k.groupby(["shard", "row_group"]):
        col = _read_texts(fs, shard, rg)
        texts.update({p: col[int(o)] for p, o in zip(g.path, g.rg_offset)})
    return k.assign(text=k.path.map(texts))


def fleurs(v2: pd.DataFrame) -> pd.DataFrame:
    f = v2[v2.source == "fleurs"].copy()
    texts = {}
    for split in ("train", "validation", "test"):
        t = pq.read_table(hf_hub_download("google/fleurs", f"parquet-data/hi_in/{split}-00000-of-00001.parquet",
                                          repo_type="dataset"), columns=["transcription"]).column(0).to_pylist()
        texts.update({f"data/raw/fleurs/hi/{split}_{i:05d}.wav": s for i, s in enumerate(t)})
    return f.assign(text=f.path.map(texts))


def indicvoices(fs: HfFileSystem, part: pd.DataFrame, split_map: dict) -> pd.DataFrame:
    iv = part.copy()
    parsed = iv.path.map(lambda p: re.match(r"(.+)_rg(\d+)_(\d+)$", Path(p).stem).groups())
    iv["shard"], iv["rg"], iv["row"] = parsed.str[0] + ".parquet", parsed.str[1].astype(int), parsed.str[2].astype(int)
    texts = {}
    for (shard, rg), g in iv.groupby(["shard", "rg"]):
        col = _read_texts(fs, f"{IV_ROOT}/{shard}", rg)
        texts.update({p: col[r] for p, r in zip(g.path, g.row)})
    return iv.assign(text=iv.path.map(texts), split=iv.speaker.map(split_map))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--min-chars", type=int, default=25)
    ap.add_argument("--max-chars", type=int, default=160)
    args = ap.parse_args()
    d = args.data_dir
    fs = HfFileSystem()
    v2 = pd.read_csv(d / "manifests/hindi_v2.csv", keep_default_na=False)
    v2 = v2[(v2.label == 0) & (v2.split != "test_unseen")]
    iv_part = pd.read_csv(d / "manifests/parts/hindi_indicvoices.csv", keep_default_na=False)
    iv_map = json.loads((d / "manifests/speaker_split_indicvoices.json").read_text())

    frames = [kathbath(fs, v2, d / "meta/kathbath_hindi_meta.parquet"), fleurs(v2), indicvoices(fs, iv_part, iv_map)]
    out = pd.concat([f[["path", "split", "source", "text"]] for f in frames], ignore_index=True)
    out["text"] = out.text.fillna("").map(strip_tags)  # tags like <unintelligible> would be spoken
    n_all = len(out)
    out = out[out.text.str.len().between(args.min_chars, args.max_chars)]
    out.to_csv(d / "manifests/texts_hi.csv", index=False)
    print(f"texts_hi.csv: {len(out)} of {n_all} texts kept")
    print(out.groupby(["source", "split"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
