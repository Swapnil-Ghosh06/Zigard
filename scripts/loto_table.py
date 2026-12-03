"""Leave-one-family-out table (F13): each held-out head on its left-out family's test fakes vs all test reals.

    uv run python scripts/loto_table.py --runs runs/<date>-xlsr-head-v2-loto-* --out runs/<date>-v2-loto
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from zigard.eval.loto import loto_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    tables = []
    for run in args.runs:
        family = json.loads((run / "config.json").read_text())["exclude_family"]
        if not family:
            raise SystemExit(f"{run} is not a leave-one-family-out run (exclude_family is empty)")
        tables.append(loto_rows(pd.read_csv(run / "scores.csv"), family).assign(run=run.name))
    table = pd.concat(tables, ignore_index=True)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "loto.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
