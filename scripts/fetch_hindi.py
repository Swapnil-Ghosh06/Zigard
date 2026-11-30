"""Download a balanced Hindi sample: cloned clips from IndicSynth + real clips from Kathbath.

Only the parquet row groups that hold the chosen clips are downloaded, not whole shards.
Kathbath is gated: run `hf auth login` and accept its terms on Hugging Face first.

    uv run python scripts/fetch_hindi.py --per-system 70            # quick: ~200 fakes
    uv run python scripts/fetch_hindi.py --per-system 1000          # full v1 sample
    uv run python scripts/fetch_hindi.py --per-system 70 --skip-real  # fakes only, no login needed
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from zigard.data.manifest import MANIFEST_COLUMNS, assign_splits, check_no_leaks
from zigard.data.sources import indicsynth_row, kathbath_row, select_balanced, speaker_key

SYNTH_REPO = "datasets/vdivyasharma/IndicSynth/Hindi"
KATH_REPO = "datasets/ai4bharat/Kathbath/hindi"
SYNTH_META_COLS = ["Generative Model", "Source Speaker_ID", "Target Speaker ID", "Gender",
                   "Source Reference Audio", "Target Reference Audio"]
KATH_META_COLS = ["fname", "speaker_id", "gender", "duration"]

fs = HfFileSystem()


def _retry(fn, *args, tries: int = 4):
    for attempt in range(tries):
        try:
            return fn(*args)
        except Exception as e:  # network hiccups / rate limits
            if attempt == tries - 1:
                raise
            print(f"  retry {attempt + 1} after: {e}", flush=True)
            time.sleep(5 * (attempt + 1))


def _read_meta(path: str, cols: list[str]) -> pd.DataFrame:
    with fs.open(path, block_size=2**20) as fh:
        pf = pq.ParquetFile(fh)
        t = pf.read(columns=cols).to_pandas()
        sizes = [pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups)]
    t["shard"] = path
    t["row"] = np.arange(len(t))
    t["row_group"] = np.repeat(np.arange(len(sizes)), sizes)
    t["rg_offset"] = t["row"] - np.repeat(np.cumsum([0, *sizes[:-1]]), sizes)
    return t


def scan_meta(pattern: str, cols: list[str], cache: Path) -> pd.DataFrame:
    """Metadata for every row of every shard (audio column skipped); cached to `cache`."""
    if cache.exists():
        return pd.read_parquet(cache)
    files = sorted(fs.glob(pattern))
    print(f"scanning metadata of {len(files)} shards ...", flush=True)
    with ThreadPoolExecutor(6) as ex:
        parts = list(ex.map(lambda f: _retry(_read_meta, f, cols), files))
    meta = pd.concat(parts, ignore_index=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(cache)
    return meta


def _fetch_group(shard: str, row_group: int, offsets: Iterable[int], audio_col: str) -> dict[int, bytes]:
    with fs.open(shard, block_size=2**22) as fh:
        col = pq.ParquetFile(fh).read_row_group(row_group, columns=[audio_col]).column(audio_col)
    return {o: col[o].as_py()["bytes"] for o in offsets}


def fetch_audio(sel: pd.DataFrame, out_dir: Path, audio_col: str, name_fn) -> list[str]:
    """Write each selected row's audio bytes to `out_dir`; return paths aligned with `sel`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / name_fn(r) for r in sel.itertuples()]
    todo = sel.assign(_path=paths)
    todo = todo[[not p.exists() for p in todo._path]]
    groups = list(todo.groupby(["shard", "row_group"]))
    print(f"downloading {len(todo)} clips from {len(groups)} row groups -> {out_dir}", flush=True)

    def work(item):
        (shard, rg), g = item
        blobs = _retry(_fetch_group, shard, int(rg), g.rg_offset.tolist(), audio_col)
        for off, p in zip(g.rg_offset, g._path):
            p.write_bytes(blobs[off])
        return len(g)

    done = 0
    with ThreadPoolExecutor(4) as ex:
        for n in ex.map(work, groups):
            done += n
            print(f"  {done}/{len(todo)}", flush=True)
    return [str(p) for p in paths]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-system", type=int, default=1000, help="cloned clips per generative model")
    ap.add_argument("--reals-per-speaker", type=int, default=0,
                    help="real clips per speaker (default: match the seen-system fakes per speaker)")
    ap.add_argument("--heldout", nargs="+", default=["freevc24"], help="systems kept for test_unseen only")
    ap.add_argument("--skip-real", action="store_true", help="fakes only (no Kathbath login needed)")
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    d = args.data_dir

    meta = scan_meta(f"{SYNTH_REPO}/*.parquet", SYNTH_META_COLS, d / "meta/indicsynth_hindi_meta.parquet")
    print(meta.groupby("Generative Model")["Target Speaker ID"].agg(["size", "nunique"]))
    fakes = select_balanced(meta, args.per_system, seed=args.seed)
    fake_paths = fetch_audio(fakes, d / "raw/indicsynth/hi", "audio",
                             lambda r: f"{Path(r.shard).stem}_{r.row:05d}.wav")
    rows = [indicsynth_row(rec, p) for rec, p in zip(fakes.to_dict("records"), fake_paths)]

    if args.skip_real:
        print(f"\n{len(rows)} cloned clips saved. Skipped real clips (--skip-real); no manifest written.")
        return

    kmeta = scan_meta(f"{KATH_REPO}/*.parquet", KATH_META_COLS, d / "meta/kathbath_hindi_meta.parquet")
    wanted = set(fakes["Target Speaker ID"].astype(int))
    kmeta = kmeta[kmeta.speaker_id.isin(wanted)]
    seen = fakes[~fakes["Generative Model"].isin(args.heldout)]
    per_spk = args.reals_per_speaker or max(1, round(len(seen) / max(1, seen["Target Speaker ID"].nunique())))
    reals = (kmeta.sample(frac=1.0, random_state=args.seed).groupby("speaker_id").head(per_spk).reset_index(drop=True))
    missing = wanted - set(reals.speaker_id)
    if missing:
        print(f"warning: no Kathbath clips found for {len(missing)} target speakers: {sorted(missing)[:10]}")
    real_paths = fetch_audio(reals, d / "raw/kathbath/hi", "audio_filepath", lambda r: Path(r.fname).name)
    rows += [kathbath_row(rec, p) for rec, p in zip(reals.to_dict("records"), real_paths)]

    df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    df = df[df.speaker.isin({speaker_key(s) for s in reals.speaker_id})]  # speakers with both real and fake
    df = assign_splits(df, heldout_systems=args.heldout, seed=args.seed)
    check_no_leaks(df, args.heldout)
    out = d / "manifests/hindi_v1.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.groupby(["split", "system"]).size().unstack(fill_value=0))
    print(f"\nmanifest: {out} ({len(df)} rows, {df.speaker.nunique()} speakers)")


if __name__ == "__main__":
    main()
