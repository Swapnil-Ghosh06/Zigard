"""Draw the README's results graphics (light and dark SVG) from the result files in runs/ (light CSV work, no audio).

    uv run python scripts/readme_charts.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from zigard.eval.metrics import compute_eer

RUNS, OUT = Path("runs"), Path(".github/readme")
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
THEMES = {"light": dict(bg="#F5F5F3", ink="#121212", soft="#4A4A48", grid="#E3E3DF", old="#8C8C88", new="#D4157C", card="#FFFFFF"),
          "dark": dict(bg="#0F1110", ink="#E8E8E3", soft="#A3A7A1", grid="#2C322F", old="#7D817C", new="#F0449A", card="#1C201E")}
PRESETS = {"clean": "Clean audio", "g711_mulaw": "Phone line (G.711)", "opus_nb": "Compressed (Opus narrowband)"}
TOOLS = {"moss": "MOSS-TTS", "zonos3": "ZONOS3-Mini", "indic_mio": "Indic-Mio", "maya2": "Maya 2 Native", "pocket_hindi": "Pocket TTS Hindi"}


def text(x, y, s, fill, size=15, weight=400, anchor="start") -> str:
    return f'<text x="{x:.1f}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{fill}">{s}</text>'


def line(x1, y1, x2, y2, stroke, width=1) -> str:
    return f'<line x1="{x1:.1f}" y1="{y1}" x2="{x2:.1f}" y2="{y2}" stroke="{stroke}" stroke-width="{width}" stroke-linecap="round"/>'


def dot(x, y, fill, ring) -> str:
    return f'<circle cx="{x:.1f}" cy="{y}" r="7" fill="{fill}" stroke="{ring}" stroke-width="2"/>'


def svg(h, label, body, c) -> str:
    return "\n".join([f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{h}" viewBox="0 0 1200 {h}" role="img" aria-label="{label}">',
                      f'<rect width="1200" height="{h}" rx="24" fill="{c["bg"]}"/>', *body, "</svg>\n"])


def unseen() -> pd.DataFrame:
    a = pd.read_csv(RUNS / "2026-12-25-bootstrap-ci-f46-test_unseen/bootstrap_ci.csv")
    b = pd.read_csv(RUNS / "2026-12-25-bootstrap-ci-f48-test_unseen/bootstrap_ci.csv")
    return pd.concat([a, b[b.model == "new"]]).set_index(["preset", "model"])[["eer", "ci_low", "ci_high"]] * 100


ROWS = [("v2c2", "2.2 Open"), ("large", "Large, first version"), ("new", "2.2 Open Large")]


def dots(d: pd.DataFrame, c: dict, title: str, sub: str, foot: str, ticks: tuple, what: str) -> str:
    """Three models x three phone conditions: dot = EER, line = 95 % CI; the retrained model in the accent colour."""
    u = 250 / ticks[-1]
    label = f"Research measurement. {what} " + " ".join(
        f"{name}: " + ", ".join(f"{t} {d.eer[p, m]:.2f}%" for m, t in ROWS) + "." for p, name in PRESETS.items())
    b = [text(60, 56, title, c["ink"], 22, 700), text(60, 84, sub, c["soft"], 14)]
    for k, (p, name) in enumerate(PRESETS.items()):
        x0 = 220 + 325 * k
        b.append(text(x0, 134, name, c["ink"], 16, 600))
        for v in ticks:
            b += [line(x0 + v * u, 152, x0 + v * u, 308, c["grid"]), text(x0 + v * u, 328, f"{v} %", c["soft"], 13, anchor="middle")]
        for i, (m, t) in enumerate(ROWS):
            y, r, new = 186 + 50 * i, d.loc[(p, m)], m == "new"
            if k == 0:
                b.append(text(60, y + 5, t, c["ink"], 15, 700 if new else 400))
            b += [line(x0 + r.ci_low * u, y, x0 + r.ci_high * u, y, c["new" if new else "old"], 2), dot(x0 + r.eer * u, y, c["new" if new else "old"], c["bg"]),
                  text(x0 + r.eer * u, y - 13, f"{r.eer:.2f}", c["ink"], 13, 700 if new else 400, "middle")]
    b.append(text(60, 362, foot, c["soft"], 13))
    return svg(384, label, b, c)


def progress(d: pd.DataFrame, c: dict) -> str:
    return dots(d, c, "A bigger model, then another round to fix its misses",
                "Research measurement · cloning tools none of them trained on · equal error rate, lower is better · line = 95 % confidence interval",
                "The retrained model is released as Zigard 2.2 Open Large (v0.4.0). These test sets were used in many rounds, so the fresh exams matter more.",
                (0, 2, 4, 6), "Equal error rate on cloning tools no model trained on.")


def exam2_table() -> pd.DataFrame:
    a = pd.read_csv(RUNS / "2026-12-26-bootstrap-ci-f49-exam/bootstrap_ci.csv")
    return a.set_index(["preset", "model"])[["eer", "ci_low", "ci_high"]] * 100


def exam2(d: pd.DataFrame, c: dict) -> str:
    return dots(d, c, "Second exam: four more new tools, scored once",
                "Research measurement · VoXtream3, Supertonic 3, Kitten TTS 2, svara · 789 cloned and 6,395 real clips · line = 95 % confidence interval",
                "Rule written before any clip existed: the retrained model replaces Large only if it is lower in two of three conditions. It was lower in all three.",
                (0, 1, 2, 3, 4), "Equal error rate on four new cloning tools, scored once.")


# Zigard 2 Open, 2.1 Open and 2.2 Open on test_unseen over G.711 (the README's full table, docs/TASKS.md F21/F33/F38).
RELEASES = [("Zigard 2 Open", "v0.1.0", 6.74), ("Zigard 2.1 Open", "v0.2.0", 4.53), ("Zigard 2.2 Open", "v0.3.0", 3.91)]


def journey(d: pd.DataFrame, c: dict) -> str:
    """One measurement, every Open model in order: test_unseen over a G.711 phone line."""
    bars = RELEASES + [("Large, first version", "not released", d.eer["g711_mulaw", "large"]), ("2.2 Open Large", "v0.4.0", d.eer["g711_mulaw", "new"])]
    u, x0 = 100, 330
    label = "Research measurement. Equal error rate over a G.711 phone line on cloning tools no model trained on: " + ", ".join(
        f"{n} {v:.2f}%" for n, _, v in bars) + f". {100 * (1 - bars[-1][2] / bars[0][2]):.0f}% fewer errors than the first Open release."
    b = [text(60, 56, "Every Open model, the same hard test", c["ink"], 22, 700),
         text(60, 84, "Research measurement · cloning tools none of them trained on · phone line (G.711) · equal error rate, lower is better", c["soft"], 14)]
    for v in (0, 2, 4, 6):
        b += [line(x0 + v * u, 112, x0 + v * u, 392, c["grid"]), text(x0 + v * u, 414, f"{v} %", c["soft"], 13, anchor="middle")]
    for i, (n, tag, v) in enumerate(bars):
        y, last = 122 + 54 * i, i == len(bars) - 1
        b += [text(60, y + 20, n, c["ink"], 15, 700 if last else 400), text(60, y + 38, tag, c["soft"], 12),
              f'<rect x="{x0}" y="{y + 6}" width="{v * u:.1f}" height="30" rx="4" fill="{c["new" if last else "old"]}"/>',
              text(x0 + v * u + 10, y + 26, f"{v:.2f} %", c["ink"], 14, 700 if last else 400)]
    drop = 100 * (1 - bars[-1][2] / bars[0][2])
    b += [f'<rect x="900" y="286" width="240" height="96" rx="16" fill="{c["card"]}" stroke="{c["new"]}" stroke-width="2"/>',
          text(1020, 332, f"{drop:.0f} % fewer", c["new"], 26, 700, "middle"), text(1020, 358, "errors than the first", c["soft"], 13, anchor="middle"),
          text(1020, 374, "Open release", c["soft"], 13, anchor="middle")]
    return svg(436, label, b, c)


def exam_table() -> pd.DataFrame:
    out = {}
    for col, run in [("old", "2026-12-25-f45-v2c2-exam-ens3"), ("new", "2026-12-25-f45-large-exam-avg9")]:
        s = pd.read_csv(RUNS / run / "scores.csv").query("preset == 'g711_mulaw'")
        out[col] = {t: 100 * eer(s[(s.label == 0) | (s.system == t)]) for t in TOOLS} | {"all": 100 * eer(s)}
    return pd.DataFrame(out)


def eer(s: pd.DataFrame) -> float:
    r = compute_eer(s.score.to_numpy(), s.label.to_numpy())
    return r[0] if isinstance(r, tuple) else r


def exam(d: pd.DataFrame, c: dict) -> str:
    names = {"all": "All five together", **TOOLS}
    label = "Research measurement. Equal error rate over a G.711 phone line on five new cloning tools, scored once. " + " ".join(
        f"{t}: 2.2 Open {d.old[k]:.2f}%, Large, first version {d.new[k]:.2f}%." for k, t in names.items())
    x = lambda v: 260 + v * 52  # noqa: E731
    b = [text(60, 56, "Five new cloning tools, scored once", c["ink"], 22, 700),
         text(60, 84, "Research measurement over a phone line (G.711) · equal error rate, lower is better · about 200 clips per tool", c["soft"], 14),
         dot(850, 51, c["old"], c["bg"]), text(866, 56, "2.2 Open", c["ink"], 14), dot(1010, 51, c["new"], c["bg"]), text(1026, 56, "Large, first version", c["ink"], 14, 700)]
    for v in (0, 4, 8, 12, 16):
        b += [line(x(v), 112, x(v), 412, c["grid"]), text(x(v), 434, f"{v} %", c["soft"], 13, anchor="middle")]
    for i, (k, t) in enumerate(names.items()):
        y = 140 + 50 * i
        o, n = d.old[k], d.new[k]
        b += [text(60, y + 5, t, c["ink"], 15, 700 if k == "all" else 400), line(x(n), y, x(o), y, c["old"], 2), dot(x(o), y, c["old"], c["bg"]), dot(x(n), y, c["new"], c["bg"]),
              text(x(o) + 14, y + 5, f"{o:.2f}", c["ink"], 13), text(x(n) - 14, y + 5, f"{n:.2f}", c["ink"], 13, 700, "end")]
    return svg(456, label, b, c)


def loop(c: dict) -> str:
    steps = [("1", "Test it", ["Score clips from many", "voice-cloning tools"]), ("2", "Find the misses", ["Which fakes were", "called real?"]),
             ("3", "Make similar clips", ["1,000 new ones from two", "other, open-licence tools"]), ("4", "Train again", ["Nine runs, averaged", "into one score"]),
             ("5", "Fresh exam", ["Tools it has never met,", "rule written first"])]
    b = [text(60, 56, "Learning from its own mistakes", c["ink"], 22, 700),
         text(60, 84, "One round of the loop. The clips it missed are never trained on: only new clips from other tools.", c["soft"], 14)]
    for i, (n, t, lines) in enumerate(steps):
        x, last = 60 + 220 * i, i == 4
        b += [f'<rect x="{x}" y="116" width="200" height="132" rx="16" fill="{c["card"]}" stroke="{c["new" if last else "grid"]}" stroke-width="{2 if last else 1}"/>',
              text(x + 18, 146, n, c["new"], 15, 700), text(x + 18, 176, t, c["ink"], 17, 700),
              *[text(x + 18, 202 + 20 * j, s, c["soft"], 14) for j, s in enumerate(lines)]]
        if not last:
            b.append(f'<path d="M{x + 206} 182 h8 m-4 -4 l4 4 l-4 4" fill="none" stroke="{c["old"]}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>')
    b += [f'<path d="M820 248 v22 a10 10 0 0 1 -10 10 h-640 a10 10 0 0 1 -10 -10 v-14 m-5 5 l5 -5 l5 5" fill="none" stroke="{c["old"]}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
          text(490, 302, "and round again", c["soft"], 13, anchor="middle")]
    return svg(324, "Learning from its own mistakes: test it, find the misses, make similar clips with other tools, train again, then a fresh exam on tools it has never met.", b, c)


def main() -> None:
    d, e, e2 = unseen(), exam_table(), exam2_table()
    for theme, c in THEMES.items():
        for name, s in [("larger", progress(d, c)), ("exam", exam(e, c)), ("exam2", exam2(e2, c)), ("journey", journey(d, c)), ("loop", loop(c))]:
            (OUT / f"{name}-{theme}.svg").write_text(s)
    print(d.round(2), e.round(2), e2.round(2), sep="\n")


if __name__ == "__main__":
    main()
