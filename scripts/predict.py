"""Score recordings with Zigard: verdict, model score and per-window scores.

    uv run python scripts/predict.py call.wav [more.wav ...] [--run runs/2026-12-03-xlsr-head-v2-v4]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from zigard.data.audio import ClipTooShortError
from zigard.predict import DEFAULT_RUN, NoSpeechError, Predictor


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--run", type=Path, default=DEFAULT_RUN)
    args = ap.parse_args()
    predictor = Predictor.from_run(args.run)
    for path in args.paths:
        try:
            p = predictor(path)
        except (ClipTooShortError, NoSpeechError, RuntimeError, OSError) as e:
            print(f"{path}: cannot score ({e})")
            continue
        print(f"{path}: {p.verdict.upper()} (more fake-sounding than ~{p.percent:.0f}% of real recordings this long)")
        for start, end, score in p.windows:
            print(f"  {start:6.1f}-{end:6.1f}s  " + ("not speech" if score is None else f"{score:+.2f}"))


if __name__ == "__main__":
    main()
