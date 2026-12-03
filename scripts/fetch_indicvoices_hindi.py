"""Fetch a speaker-diverse slice of IndicVoices Hindi (ai4bharat/IndicVoices, CC BY 4.0, gated) as real clips.

Full Hindi is ~50 GB, so this reads by parquet row group (~100 MB, ~1,100 clips, ~160 speakers each):
1. scan: read only speaker_id / scenario / duration of every shard -> data/meta/indicvoices_hindi_meta.parquet
   (cached; a few MB of range requests);
2. pick row groups greedily by how many new keepable clips they add (<= --per-speaker per speaker,
   duration in [--min-s, --max-s], Extempore/Conversation preferred over Read) until --target clips;
3. stream only those row groups (HfFileSystem: no Hugging Face cache copy) and write the kept clips' audio
   bytes unchanged to data/raw/indicvoices/hi/.

Writes the unsplit part data/manifests/parts/hindi_indicvoices.csv and data/manifests/speaker_split_indicvoices.json
(split_speakers, val 0.15 / test 0.15). Resumable: existing audio files are skipped.

    uv run python scripts/fetch_indicvoices_hindi.py [--scan-only]
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from zigard.data.manifest import MANIFEST_COLUMNS, split_speakers
from zigard.data.sources import drop_unloadable, indicvoices_row, write_atomic

ROOT = "datasets/ai4bharat/IndicVoices/hindi"
META_COLS = ["speaker_id", "scenario", "duration"]
PRIORITY = {"Extempore": 0, "Conversation": 0, "Read": 1}


def scan(fs: HfFileSystem, out: Path) -> pd.DataFrame:
    if out.exists():
        return pd.read_parquet(out)
    frames = []
    for path in sorted(fs.glob(f"{ROOT}/*.parquet")):
        with fs.open(path, block_size=2**20) as f:
            pf = pq.ParquetFile(f)
            for rg in range(pf.metadata.num_row_groups):
                t = pf.read_row_group(rg, columns=META_COLS).to_pandas()
                t["shard"], t["row_group"], t["row"] = path.rsplit("/", 1)[1], rg, range(len(t))
                frames.append(t)
        print(f"scanned {path.rsplit('/', 1)[1]}", flush=True)
    meta = pd.concat(frames, ignore_index=True)
    meta["speaker_id"] = meta.speaker_id.astype(str)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(out)
    return meta


def choose(meta: pd.DataFrame, target: int, per_speaker: int, min_s: float, max_s: float,
           max_groups: int) -> pd.DataFrame:
    """Greedy row-group choice; returns the kept rows (<= per_speaker per speaker, preferred scenarios first)."""
    ok = meta[meta.duration.between(min_s, max_s)].copy()
    ok["prio"] = ok.scenario.map(PRIORITY).fillna(1)
    groups = {k: g.sort_values("prio", kind="stable") for k, g in ok.groupby(["shard", "row_group"])}
    counts: dict[str, int] = {}
    kept = []
    while sum(len(k) for k in kept) < target and len(kept) < max_groups and groups:
        def take(g):
            room = g.speaker_id.map(lambda s: per_speaker - counts.get(s, 0))
            return g[g.groupby("speaker_id").cumcount() < room]
        best = max(groups, key=lambda k: len(take(groups[k])))
        rows = take(groups.pop(best))
        if rows.empty:
            break
        for s in rows.speaker_id:
            counts[s] = counts.get(s, 0) + 1
        kept.append(rows)
    return pd.concat(kept).sort_values(["shard", "row_group", "row"]) if kept else ok.iloc[:0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--target", type=int, default=6000)
    ap.add_argument("--per-speaker", type=int, default=4)
    ap.add_argument("--min-s", type=float, default=4.0)
    ap.add_argument("--max-s", type=float, default=15.0)
    ap.add_argument("--max-groups", type=int, default=14)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--scan-only", action="store_true")
    args = ap.parse_args()

    fs = HfFileSystem()
    meta = scan(fs, args.data_dir / "meta/indicvoices_hindi_meta.parquet")
    print(f"meta: {len(meta)} clips, {meta.speaker_id.nunique()} speakers, "
          f"{meta.groupby(['shard', 'row_group']).ngroups} row groups; scenarios {meta.scenario.value_counts().to_dict()}")
    pick = choose(meta, args.target, args.per_speaker, args.min_s, args.max_s, args.max_groups)
    n_groups = pick.groupby(["shard", "row_group"]).ngroups
    print(f"plan: {len(pick)} clips, {pick.speaker_id.nunique()} speakers from {n_groups} row groups; "
          f"scenarios {pick.scenario.value_counts().to_dict()}", flush=True)
    if args.scan_only:
        return

    out_dir = args.data_dir / "raw/indicvoices/hi"
    out_dir.mkdir(parents=True, exist_ok=True)
    def fetch(shard: str, rg: int, g: pd.DataFrame) -> None:
        stem = f"{shard.removesuffix('.parquet')}_rg{rg}"
        paths = {r: out_dir / f"{stem}_{r:05d}" for r in g.row}
        if all(any(out_dir.glob(p.name + ".*")) for p in paths.values()):
            return
        with HfFileSystem(skip_instance_cache=True).open(f"{ROOT}/{shard}", block_size=2**22) as f:
            table = pq.ParquetFile(f).read_row_group(int(rg), columns=["audio_filepath"]).to_pylist()
        for r, p in paths.items():
            audio = table[r]["audio_filepath"]
            ext = Path(audio.get("path") or "x.wav").suffix or ".wav"
            if not p.with_suffix(ext).exists():
                write_atomic(p.with_suffix(ext), audio["bytes"])

    groups = list(pick.groupby(["shard", "row_group"], sort=True))
    with ThreadPoolExecutor(args.threads) as ex:  # parallel connections: one stream is slower than the line
        futures = {ex.submit(fetch, s, rg, g): (s, rg, len(g)) for (s, rg), g in groups}
        for i, fut in enumerate(as_completed(futures), 1):
            fut.result()
            s, rg, n = futures[fut]
            print(f"[{i}/{n_groups}] {s} rg{rg}: {n} clips", flush=True)
    rows = []
    for (shard, rg), g in groups:
        stem = f"{shard.removesuffix('.parquet')}_rg{rg}"
        for r, sid in zip(g.row, g.speaker_id):
            path = next(p for p in out_dir.glob(f"{stem}_{r:05d}.*") if not p.name.endswith(".part"))
            rows.append(indicvoices_row({"speaker_id": sid}, str(path)))

    df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    df, dropped = drop_unloadable(df)
    if len(dropped):
        print(f"dropped {len(dropped)} unreadable / too-short clips")
    parts = args.data_dir / "manifests/parts"
    parts.mkdir(parents=True, exist_ok=True)
    df.to_csv(parts / "hindi_indicvoices.csv", index=False)
    mapping = split_speakers(sorted(df.speaker.unique()), val_frac=0.15, test_frac=0.15, seed=0)
    (args.data_dir / "manifests/speaker_split_indicvoices.json").write_text(json.dumps(mapping, indent=1))
    print(f"\npart: {parts / 'hindi_indicvoices.csv'} ({len(df)} rows, {len(mapping)} speakers)")


if __name__ == "__main__":
    main()
