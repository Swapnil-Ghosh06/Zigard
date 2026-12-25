"""Draw the README's larger-model graphics (light and dark SVG) from the result files in runs/ (light CSV work, no audio).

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


def progress(d: pd.DataFrame, c: dict) -> str:
    rows = [("v2c2", "2.2 Open (public)"), ("large", "2.2 Open Large"), ("new", "Large, retrained")]
    label = "Research measurement. Equal error rate on cloning tools no model trained on. " + " ".join(
        f"{name}: " + ", ".join(f"{t} {d.eer[p, m]:.2f}%" for m, t in rows) + "." for p, name in PRESETS.items())
    b = [text(60, 56, "A bigger model, then another round to fix its misses", c["ink"], 22, 700),
         text(60, 84, "Research measurement · cloning tools none of them trained on · equal error rate, lower is better · line = 95 % confidence interval", c["soft"], 14)]
    for k, (p, name) in enumerate(PRESETS.items()):
        x0 = 220 + 325 * k
        b.append(text(x0, 134, name, c["ink"], 16, 600))
        for v in (0, 2, 4, 6):
            b += [line(x0 + v * 41.6, 152, x0 + v * 41.6, 308, c["grid"]), text(x0 + v * 41.6, 328, f"{v} %", c["soft"], 13, anchor="middle")]
        for i, (m, t) in enumerate(rows):
            y, r, new = 186 + 50 * i, d.loc[(p, m)], m == "new"
            if k == 0:
                b.append(text(60, y + 5, t, c["ink"], 15, 700 if new else 400))
            b += [line(x0 + r.ci_low * 41.6, y, x0 + r.ci_high * 41.6, y, c["new" if new else "old"], 2), dot(x0 + r.eer * 41.6, y, c["new" if new else "old"], c["bg"]),
                  text(x0 + r.eer * 41.6, y - 13, f"{r.eer:.2f}", c["ink"], 13, 700 if new else 400, "middle")]
    b.append(text(60, 362, "Neither larger model is released. These test sets have been used in many rounds; the retrained model still has a fresh exam to pass.", c["soft"], 13))
    return svg(384, label, b, c)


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
        f"{t}: 2.2 Open {d.old[k]:.2f}%, 2.2 Open Large {d.new[k]:.2f}%." for k, t in names.items())
    x = lambda v: 260 + v * 52  # noqa: E731
    b = [text(60, 56, "Five new cloning tools, scored once", c["ink"], 22, 700),
         text(60, 84, "Research measurement over a phone line (G.711) · equal error rate, lower is better · about 200 clips per tool", c["soft"], 14),
         dot(850, 51, c["old"], c["bg"]), text(866, 56, "2.2 Open (public)", c["ink"], 14), dot(1010, 51, c["new"], c["bg"]), text(1026, 56, "2.2 Open Large", c["ink"], 14, 700)]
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
    d, e = unseen(), exam_table()
    for theme, c in THEMES.items():
        for name, s in [("larger", progress(d, c)), ("exam", exam(e, c)), ("loop", loop(c))]:
            (OUT / f"{name}-{theme}.svg").write_text(s)
    print(d.round(2), e.round(2), sep="\n")


if __name__ == "__main__":
    main()
