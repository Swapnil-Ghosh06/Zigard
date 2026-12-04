"""Fixed, stratified clip sample for the external benchmark: N real + N fake from one split.

Fakes are spread evenly over cloning systems (as far as each system has clips); reals are a random
draw. Same seed -> same sample.

    uv run python scripts/make_benchmark_sample.py --manifest data/manifests/hindi_v4.csv \
        --out data/manifests/benchmark_hindi_v4.csv --per-class 1000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from zigard.data.manifest import read_manifest


def stratified_sample(manifest: pd.DataFrame, split: str, per_class: int, seed: int = 0) -> pd.DataFrame:
    df = manifest[manifest.split == split]
    reals = df[df.label == 0]
    reals = reals.sample(min(per_class, len(reals)), random_state=seed)
    fakes = df[df.label == 1]
    systems = fakes.groupby("system")
    # Equal share per system; a system with too few clips gives all it has and the rest is redistributed.
    quota, left, sizes = {}, per_class, systems.size().sort_values()
    for i, (system, n) in enumerate(sizes.items()):
        take = min(n, left // (len(sizes) - i))
        quota[system], left = take, left - take
    picked = [g.sample(quota[s], random_state=seed) for s, g in systems]
    return pd.concat([reals, *picked]).sort_values("path").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--split", default="test_unseen")
    ap.add_argument("--per-class", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sample = stratified_sample(read_manifest(args.manifest), args.split, args.per_class, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(args.out, index=False)
    print(sample.groupby(["label", "system"]).size().to_string())
    print(f"{len(sample)} clips -> {args.out}")


if __name__ == "__main__":
    main()
