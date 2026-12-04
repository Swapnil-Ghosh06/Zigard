"""Download MLAAD's Hindi fakes (fake/hi/<system>/) and write an unsplit manifest part.

MLAAD is gated (CC BY-NC 4.0): accept its terms at https://huggingface.co/datasets/mueller91/MLAAD first.

    uv run python scripts/fetch_mlaad_hindi.py                     # all 9 systems, ~3.6 GB
    uv run python scripts/fetch_mlaad_hindi.py --systems Veena --per-system 50

--lang en (English baseline, evaluation only): any fake/en/<system> folder by name; writes english_mlaad.csv.

    uv run python scripts/fetch_mlaad_hindi.py --lang en --per-system 200 --systems "ElevenLabs-v3" kokoro
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

import urllib.parse
import urllib.request

from huggingface_hub import get_token

from zigard.data.manifest import MANIFEST_COLUMNS
from zigard.data.sources import drop_unloadable, mlaad_row, write_atomic

REPO = "mueller91/MLAAD"
SYSTEMS = [
    "IndicF5", "Indri-TTS-0.1", "OmniVoice", "Ringg Squirrel TTS v1.0", "Veena", "VoxCPM2", "Voxtral",
    "tts_models_multilingual_multi-dataset_bark", "tts_models_multilingual_multi-dataset_xtts_v2",
]


THREADS = 16


def _get(path_in_repo: str, root: Path, tries: int = 4) -> str:
    """Plain HTTPS download (hf_hub_download managed ~0.25 small files/s here; this does ~5/s)."""
    dest = root / path_in_repo
    if dest.exists():
        return str(dest)
    url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{urllib.parse.quote(path_in_repo)}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {get_token()}"})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            break
        except Exception as e:
            if attempt == tries - 1:
                raise RuntimeError(f"download failed: {path_in_repo}: {e}") from e
            time.sleep(3 * (attempt + 1))
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(dest, data)
    return str(dest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", default="hi", choices=["hi", "en"])
    ap.add_argument("--systems", nargs="+", default=SYSTEMS, help=f"hi default: {SYSTEMS}; required for en")
    ap.add_argument("--per-system", type=int, default=1000)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    args = ap.parse_args()
    root = args.data_dir / "raw/mlaad"
    if args.lang == "hi" and not set(args.systems) <= set(SYSTEMS):
        ap.error(f"Hindi systems must be among {SYSTEMS}")
    if args.lang == "en" and args.systems == SYSTEMS:
        ap.error("--lang en needs --systems")

    rows = []
    for system in args.systems:
        folder = f"fake/{args.lang}/{system}"
        # per-file downloads: snapshot_download would first list all ~100k files in the repo
        meta = pd.read_csv(_get(f"{folder}/meta.csv", root), sep="|").head(args.per_system)
        names = [Path(p).name for p in meta.path]
        print(f"{system}: downloading {len(names)} clips", flush=True)
        t0 = time.time()
        with ThreadPoolExecutor(THREADS) as ex:
            list(ex.map(lambda n: _get(f"{folder}/{n}", root), names))
        print(f"  done in {time.time() - t0:.0f}s", flush=True)
        rows += [mlaad_row(rec, str(root / folder / n), system, lang=args.lang) for rec, n in zip(meta.to_dict("records"), names)]

    df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    df, dropped = drop_unloadable(df)
    if len(dropped):
        print(f"dropped {len(dropped)} unreadable / too-short clips")
    out = args.data_dir / f"manifests/parts/{ {'hi': 'hindi', 'en': 'english'}[args.lang]}_mlaad.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.groupby("system").size().to_string())
    print(f"\npart: {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
