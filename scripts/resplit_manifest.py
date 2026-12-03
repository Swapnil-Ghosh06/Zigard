"""Re-split an existing manifest for a new held-out list, without re-reading audio (F21).

    uv run python scripts/resplit_manifest.py --manifest data/manifests/hindi_v3.csv \\
        --heldout freevc24 mlaad/IndicF5 mlaad/VoxCPM2 mlaad/OmniVoice \\
                  mlaad/tts_models_multilingual_multi-dataset_bark indicf5_own \\
        --out data/manifests/hindi_v4.csv

Checks before writing: rebuilding with the old held-out list reproduces the old manifest exactly; only rows of systems
whose held-out status changed move; no row is added or lost; the leak check passes. Prints per-split/per-system
counts old vs new.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from zigard.data.build import resplit
from zigard.data.manifest import check_no_leaks, read_manifest, split_changes

HELDOUT_V4 = ["freevc24", "mlaad/IndicF5", "mlaad/VoxCPM2", "mlaad/OmniVoice",
              "mlaad/tts_models_multilingual_multi-dataset_bark", "indicf5_own"]  # F21: Voxtral in, OmniVoice out


def counts(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(["system", "split"]).size().unstack(fill_value=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--heldout", nargs="+", default=HELDOUT_V4)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    old = read_manifest(args.manifest)
    old_heldout = sorted(set(old[(old.split == "test_unseen") & (old.label == 1)].system))
    same = split_changes(old, resplit(old, old_heldout, seed=args.seed))
    if (same.old_split != same.new_split).any():
        raise SystemExit(f"rebuilding with the old held-out list does not reproduce {args.manifest}:\n"
                         f"{same[same.old_split != same.new_split].head()}")
    new = resplit(old, args.heldout, seed=args.seed)
    check_no_leaks(new, args.heldout)
    ch = split_changes(old, new)
    if ch.old_split.isna().any() or ch.new_split.isna().any():
        raise SystemExit("rows were added or lost")
    swapped = set(old_heldout) ^ set(args.heldout)
    moved = ch[ch.old_split != ch.new_split]
    stray = sorted(set(moved.system) - swapped)
    if stray:
        raise SystemExit(f"rows of systems outside the swap changed split: {stray}")

    print(f"held out, old: {old_heldout}\nheld out, new: {sorted(args.heldout)}\nswapped: {sorted(swapped)}\n")
    table = counts(old).add_suffix("_old").join(counts(new).add_suffix("_new"), how="outer").fillna(0).astype(int)
    cols = [f"{s}_{v}" for s in ("train", "val", "test", "test_unseen") for v in ("old", "new")]
    print(table[[c for c in cols if c in table.columns]].to_string())
    print("\nsplit totals old -> new:")
    print(pd.DataFrame({"old": old.split.value_counts(), "new": new.split.value_counts()}).to_string())
    print("\nrows that changed split:")
    print(moved.groupby(["system", "old_split", "new_split"]).size().to_string())
    print(f"\nunchanged rows: {(ch.old_split == ch.new_split).sum()} of {len(ch)} paths; "
          f"speakers per split new: {new.groupby('split').speaker.nunique().to_dict()}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(args.out, index=False)
    print(f"\nmanifest: {args.out} ({len(new)} rows); leak check passed")


if __name__ == "__main__":
    main()
