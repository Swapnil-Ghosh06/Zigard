"""External benchmark report: Zigard 2 / Zigard 2 Open vs outside detectors on the same fixed sample.

Reads per-clip scores (scores.csv) of each run, keeps the sample's clips, and writes
metrics.csv (EER, FPR at 5% FNR per language x preset x model), table.md and eer.png.

    uv run python scripts/benchmark_report.py --out runs/2026-12-04-bench-external
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from zigard.eval.metrics import compute_eer, fpr_at_fnr

PRESETS = ["clean", "g711_mulaw", "opus_nb"]
MODELS = ["Zigard 2", "Zigard 2 Open", "AASIST", "Gustking XLS-R", "MelodyMachine w2v2"]
# Categorical slots 1-5 of the dataviz reference palette (light mode), fixed order.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
LANGS = {"hindi_v4": "Hindi (test_unseen)", "english_eval_v1": "Indian English (test_unseen)"}


def sources(lang: str) -> dict[str, list[Path]]:
    r = Path("runs")
    out = {"AASIST": [r / f"2026-12-04-bench-{lang}-aasist"],
           "Gustking XLS-R": [r / f"2026-12-04-bench-{lang}-gustking_xlsr"],
           "MelodyMachine w2v2": [r / f"2026-12-04-bench-{lang}-melody_w2v2"]}
    if lang == "hindi_v4":
        out["Zigard 2"] = [r / "2026-12-03-v2-v4-on-v4"]
        out["Zigard 2 Open"] = [r / "2026-12-03-v2c-v4-on-v4"]
    else:
        out["Zigard 2"] = [r / "2026-12-04-en-baseline-v2", r / f"2026-12-04-bench-{lang}-zigard-v2-opus"]
        out["Zigard 2 Open"] = [r / "2026-12-04-en-baseline-v2c", r / f"2026-12-04-bench-{lang}-zigard-v2c-opus"]
    return out


def collect() -> pd.DataFrame:
    rows = []
    for lang in LANGS:
        sample = set(pd.read_csv(f"data/manifests/benchmark_{lang}.csv").path)
        for model, dirs in sources(lang).items():
            found = [d / "scores.csv" for d in dirs if (d / "scores.csv").exists()]
            if not found:
                print(f"missing: {lang} {model} ({dirs[-1]})")
                continue
            s = pd.concat([pd.read_csv(f) for f in found])
            s = s[(s.split == "test_unseen") & s.path.isin(sample) & s.preset.isin(PRESETS)]
            s = s.drop_duplicates(["path", "preset"])
            for preset, g in s.groupby("preset"):
                y, x = g.label.to_numpy(), g.score.to_numpy()
                rows.append(dict(language=lang, preset=preset, model=model, n_real=int((y == 0).sum()),
                                 n_fake=int((y == 1).sum()), eer=compute_eer(x, y)[0], fpr_at_fnr5=fpr_at_fnr(x, y, 0.05)))
    return pd.DataFrame(rows)


def table_md(m: pd.DataFrame) -> str:
    lines = []
    for lang, title in LANGS.items():
        f = m[m.language == lang]
        lines += [f"**{title}**, EER % (FPR at 5 % FNR, %)", "",
                  "| Model | " + " | ".join(PRESETS) + " |", "|---|" + "---|" * len(PRESETS)]
        for model in MODELS:
            cells = []
            for p in PRESETS:
                r = f[(f.model == model) & (f.preset == p)]
                cells.append(f"{100 * r.eer.iloc[0]:.1f} ({100 * r.fpr_at_fnr5.iloc[0]:.0f})" if len(r) else "n/a")
            lines.append(f"| {model} | " + " | ".join(cells) + " |")
        if len(f):
            n = f.iloc[0]
            lines += ["", f"{n.n_real} real + {n.n_fake} fake clips, fixed sample (seed 0).", ""]
    return "\n".join(lines)


def plot(m: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    text, muted, grid = "#191919", "#666666", "#e6e6e6"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    width = 0.15
    x = np.arange(len(PRESETS))
    for ax, (lang, title) in zip(axes, LANGS.items()):
        f = m[m.language == lang]
        for i, (model, color) in enumerate(zip(MODELS, COLORS)):
            got = [f[(f.model == model) & (f.preset == p)].eer for p in PRESETS]
            vals = [100 * e.iloc[0] if len(e) else float("nan") for e in got]
            pos = x + (i - 2) * width
            ax.bar(pos, vals, width - 0.02, color=color, label=model, edgecolor="white", linewidth=0)
            for px, v in zip(pos, vals):
                if v != v:
                    continue
                ax.text(px, v + 0.8, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, color=text)
        ax.axhline(50, color=muted, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(x[0] - 0.42, 51, "chance", ha="left", va="bottom", fontsize=8, color=muted)
        ax.set_xticks(x, PRESETS, color=text)
        ax.set_title(title, color=text, fontsize=11, loc="left")
        ax.set_ylim(0, 75)
        ax.yaxis.grid(True, color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(muted)
        ax.tick_params(colors=muted, length=0)
    axes[0].set_ylabel("EER % (lower is better)", color=text)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=160, facecolor="white")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    m = collect()
    m.to_csv(args.out / "metrics.csv", index=False)
    (args.out / "table.md").write_text(table_md(m))
    plot(m, args.out / "eer.png")
    print(table_md(m))


if __name__ == "__main__":
    main()
