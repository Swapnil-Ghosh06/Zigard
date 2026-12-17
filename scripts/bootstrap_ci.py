"""95 % speaker-cluster bootstrap intervals for EER, per model, plus paired differences against the first model.

    uv run python scripts/bootstrap_ci.py --manifest data/manifests/hindi_v4.csv \\
        --runs runs/2026-12-03-v2-v4-on-v4 runs/2026-12-03-v2c-v4-on-v4 --labels v2 v2c \\
        --exclude-unseen mlaad/OmniVoice --out runs/<date>-bootstrap-ci

Reads each run's scores.csv (written by scripts/evaluate.py); all runs must score the same clips.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from zigard.eval.metrics import bootstrap_eer, compute_eer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", default=["test", "test_unseen"])
    ap.add_argument("--exclude-unseen", nargs="*", default=[], help="fake systems dropped from test_unseen")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if len(a.runs) != len(a.labels):
        raise SystemExit("--runs and --labels need the same length")

    # real test clips are listed under both test and test_unseen, with the same speaker
    speaker = pd.read_csv(a.manifest, usecols=["path", "speaker"]).drop_duplicates("path").set_index("path")["speaker"]
    key = ["split", "preset", "path"]
    runs = [(f := pd.read_csv(Path(r) / "scores.csv"))[f["split"].isin(a.splits)].set_index(key) for r in a.runs]
    base = runs[0]
    for r, name in zip(runs[1:], a.runs[1:]):
        if not r.index.sort_values().equals(base.index.sort_values()):
            raise SystemExit(f"{name} scored different clips than {a.runs[0]}")
    df = base[["label", "system"]].copy()
    for lab, r in zip(a.labels, runs):
        df[lab] = r["score"].reindex(df.index)
    df = df.reset_index()
    df["speaker"] = df["path"].map(speaker)
    if df["speaker"].isna().any():
        raise SystemExit(f"{df['speaker'].isna().sum()} scored clips are missing from {a.manifest}")

    rows = []
    for (split, preset), g in df.groupby(["split", "preset"], sort=False):
        if split == "test_unseen" and a.exclude_unseen:
            g = g[~g["system"].isin(a.exclude_unseen)]
        y = g["label"].to_numpy()
        boots = bootstrap_eer([g[l].to_numpy() for l in a.labels], y, g["speaker"].to_numpy(), n=a.n, seed=a.seed)
        n_spk = g.groupby("label")["speaker"].nunique()
        for k, lab in enumerate(a.labels):
            lo, hi = np.percentile(boots[:, k], [2.5, 97.5])
            row = dict(split=split, preset=preset, model=lab, n_real=int((y == 0).sum()), n_fake=int((y == 1).sum()),
                       real_speakers=int(n_spk.get(0, 0)), fake_speakers=int(n_spk.get(1, 0)),
                       eer=compute_eer(g[lab].to_numpy(), y)[0], ci_low=lo, ci_high=hi)
            if k:  # paired: same resamples for both models
                d = boots[:, k] - boots[:, 0]
                row.update(diff_vs=a.labels[0], diff=row["eer"] - rows[-k]["eer"],
                           diff_low=np.percentile(d, 2.5), diff_high=np.percentile(d, 97.5))
            rows.append(row)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "bootstrap_ci.csv", index=False)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))
    pct = lambda v: f"{100 * v:.2f}"
    lines = ["| Split | Preset | Model | EER % [95 % CI] | Δ vs " + a.labels[0] + " (pp) [95 % CI] |", "|---|---|---|---|---|"]
    for r in res.itertuples():
        diff = f"{100 * r.diff:+.2f} [{100 * r.diff_low:+.2f}, {100 * r.diff_high:+.2f}]" if r.model != a.labels[0] else ""
        lines.append(f"| {r.split} | {r.preset} | {r.model} | {pct(r.eer)} [{pct(r.ci_low)}, {pct(r.ci_high)}] | {diff} |")
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
