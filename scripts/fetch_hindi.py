"""Download a balanced Hindi sample: cloned clips from IndicSynth + real clips from Kathbath.

Speakers are split into train/val/test *before* clips are chosen, so the held-out cloner
(freevc24 by default) is sampled only from test speakers. freevc24 is voice conversion: it
re-voices a real clip of a *source* speaker as a *target* speaker (in Hindi every speaker is
both), so held-out fakes are taken only where source AND target are test speakers.

Only the parquet row groups that hold the chosen clips are downloaded, not whole shards.
Kathbath is gated: run `hf auth login` and get access on its Hugging Face page first.

Writes an *unsplit* part, data/manifests/parts/hindi_indicsynth_kathbath.csv, and the speaker
split, data/manifests/speaker_split_hi.json. scripts/build_manifest.py merges parts into the manifest.

    uv run python scripts/fetch_hindi.py --per-system 70              # quick sample
    uv run python scripts/fetch_hindi.py --per-system 1000            # full v1 sample
    uv run python scripts/fetch_hindi.py --per-system 70 --skip-real  # fakes only, no Kathbath access needed
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfFileSystem

from zigard.data.manifest import MANIFEST_COLUMNS, split_speakers
from zigard.data.sources import (
    drop_unloadable,
    heldout_eligible,
    indicsynth_row,
    kathbath_row,
    pick_rowgroups,
    select_balanced,
    speaker_key,
    write_atomic,
)

SYNTH_REPO = "datasets/vdivyasharma/IndicSynth/Hindi"
KATH_REPO = "datasets/ai4bharat/Kathbath/hindi"
SYNTH_META_COLS = ["Generative Model", "Source Speaker_ID", "Target Speaker ID", "Gender",
                   "Source Reference Audio", "Target Reference Audio"]
KATH_META_COLS = ["fname", "speaker_id", "gender", "duration"]
THREADS = 4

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
    print(f"scanning metadata of {len(files)} shards (~10 s each, {THREADS} at a time) ...", flush=True)
    parts, t0 = [], time.time()
    with ThreadPoolExecutor(THREADS) as ex:
        futures = [ex.submit(_retry, _read_meta, f, cols) for f in files]
        for i, fut in enumerate(as_completed(futures), 1):
            parts.append(fut.result())
            print(f"  {i}/{len(files)} shards, {time.time() - t0:.0f}s", flush=True)
    meta = pd.concat(parts, ignore_index=True).sort_values(["shard", "row"], ignore_index=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(cache)
    return meta


def _fetch_group(shard: str, row_group: int, offsets: list[int], audio_col: str) -> dict[int, bytes]:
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
            write_atomic(p, blobs[off])
        return len(g)

    done = 0
    with ThreadPoolExecutor(THREADS) as ex:
        for fut in as_completed([ex.submit(work, item) for item in groups]):
            done += fut.result()
            print(f"  {done}/{len(todo)}", flush=True)
    return [str(p) for p in paths]


def audit(df: pd.DataFrame) -> None:
    """Print native sample rate / format / duration per source, so real-vs-fake artefacts are visible."""
    info = [sf.info(p) for p in df.path]
    a = df.assign(sr=[i.samplerate for i in info], fmt=[i.subtype for i in info], dur=[i.duration for i in info])
    print("\naudit (native files, before preprocessing):")
    print(a.groupby(["source", "label"]).agg(n=("path", "size"), sr=("sr", lambda s: sorted(set(s))),
                                            fmt=("fmt", lambda s: sorted(set(s))), dur_mean=("dur", "mean"),
                                            dur_min=("dur", "min")).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-system", type=int, default=1000, help="cloned clips per generative model")
    ap.add_argument("--reals-per-speaker", type=int, default=0,
                    help="real clips per speaker (default: match the seen-system fakes per speaker)")
    ap.add_argument("--heldout", nargs="+", default=["freevc24"], help="systems kept for test_unseen only")
    ap.add_argument("--skip-real", action="store_true", help="fakes only (no Kathbath access needed)")
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    d = args.data_dir

    meta = scan_meta(f"{SYNTH_REPO}/*.parquet", SYNTH_META_COLS, d / "meta/indicsynth_hindi_meta.parquet")
    print(meta.groupby("Generative Model")["Target Speaker ID"].agg(["size", "nunique"]))
    unknown = set(args.heldout) - set(meta["Generative Model"])
    if unknown:
        raise SystemExit(f"--heldout {sorted(unknown)} not in IndicSynth; known: {sorted(set(meta['Generative Model']))}")
    is_heldout = meta["Generative Model"].isin(args.heldout)

    kmeta = None
    speakers = {speaker_key(s) for s in meta["Target Speaker ID"]}  # in Hindi, VC sources are also targets
    if not args.skip_real:
        try:
            fs.open(sorted(fs.glob(f"{KATH_REPO}/*.parquet"))[0]).read(4)
        except Exception as e:
            raise SystemExit(f"No access to Kathbath yet ({e}).\nRequest it at https://huggingface.co/datasets/ai4bharat/Kathbath, "
                             "or rerun with --skip-real to fetch only the cloned clips.")
        kmeta = scan_meta(f"{KATH_REPO}/*.parquet", KATH_META_COLS, d / "meta/kathbath_hindi_meta.parquet")
        kmeta = kmeta[kmeta.duration >= 1.5]  # leave room for silence trimming before the 1 s minimum
        speakers &= {speaker_key(s) for s in kmeta.speaker_id}  # only speakers with real clips
    mapping = split_speakers(sorted(speakers), seed=args.seed)
    test_speakers = {s for s, sp in mapping.items() if sp == "test"}
    print(f"{len(speakers)} speakers -> " + ", ".join(f"{k}: {v}" for k, v in
          pd.Series(mapping).value_counts().items()))

    in_pool = meta["Target Speaker ID"].map(speaker_key).isin(speakers)
    pool = meta[in_pool]
    seen = pd.concat([pick_rowgroups(g, args.per_system, "Target Speaker ID", seed=args.seed)
                      for _, g in pool[~pool["Generative Model"].isin(args.heldout)].groupby("Generative Model")])
    eligible = heldout_eligible(pool, args.heldout, test_speakers)
    # held-out VC set is small: pick per clip across source recordings (row-group picking kept only
    # ~73 distinct source utterances out of 1000 clips); costs ~95 extra row groups
    held = select_balanced(eligible, args.per_system, seed=args.seed, balance_col="Source Reference Audio")
    fakes = pd.concat([seen, held], ignore_index=True)
    fake_paths = fetch_audio(fakes, d / "raw/indicsynth/hi", "audio", lambda r: f"{Path(r.shard).stem}_{r.row:05d}.wav")
    rows = [indicsynth_row(rec, p) for rec, p in zip(fakes.to_dict("records"), fake_paths)]

    if args.skip_real:
        audit(pd.DataFrame(rows))
        print(f"\n{len(rows)} cloned clips saved ({len(held)} held-out). --skip-real: no part written.")
        return

    wanted = set(fakes["Target Speaker ID"].astype(int)) | set(held["Source Speaker_ID"].dropna().astype(int))
    per_spk = args.reals_per_speaker or max(1, round(len(seen) / max(1, seen["Target Speaker ID"].nunique())))
    reals = pick_rowgroups(kmeta[kmeta.speaker_id.isin(wanted)], per_spk * len(wanted), "speaker_id", seed=args.seed)
    real_paths = fetch_audio(reals, d / "raw/kathbath/hi", "audio_filepath", lambda r: Path(r.fname).name)
    rows += [kathbath_row(rec, p) for rec, p in zip(reals.to_dict("records"), real_paths)]

    df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    df, dropped = drop_unloadable(df)
    if len(dropped):
        print(f"dropped {len(dropped)} unreadable / too-short clips")
    audit(df)
    bad_src = set(held["Source Speaker_ID"].dropna().map(speaker_key)) - test_speakers
    if bad_src:
        raise SystemExit(f"held-out fakes with non-test source speakers: {sorted(bad_src)[:5]}")
    parts = d / "manifests/parts"
    parts.mkdir(parents=True, exist_ok=True)
    df.to_csv(parts / "hindi_indicsynth_kathbath.csv", index=False)
    (d / "manifests/speaker_split_hi.json").write_text(json.dumps(mapping, indent=1, sort_keys=True))
    print(df.groupby(["source", "system"]).size().to_string())
    print(f"\npart: {parts / 'hindi_indicsynth_kathbath.csv'} ({len(df)} rows, {df.speaker.nunique()} speakers)")


if __name__ == "__main__":
    main()
