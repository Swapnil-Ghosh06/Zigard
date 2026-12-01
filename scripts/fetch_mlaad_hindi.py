"""Download MLAAD's Hindi fakes (fake/hi/<system>/) and write an unsplit manifest part.

MLAAD is gated (CC BY-NC 4.0): accept its terms at https://huggingface.co/datasets/mueller91/MLAAD first.

    uv run python scripts/fetch_mlaad_hindi.py                     # all 9 systems, ~3.6 GB
    uv run python scripts/fetch_mlaad_hindi.py --systems Veena --per-system 50
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from huggingface_hub import hf_hub_download

from zigard.data.manifest import MANIFEST_COLUMNS
from zigard.data.sources import drop_unloadable, mlaad_row

REPO = "mueller91/MLAAD"
SYSTEMS = [
    "IndicF5", "Indri-TTS-0.1", "OmniVoice", "Ringg Squirrel TTS v1.0", "Veena", "VoxCPM2", "Voxtral",
    "tts_models_multilingual_multi-dataset_bark", "tts_models_multilingual_multi-dataset_xtts_v2",
]


def _get(path_in_repo: str, root: Path) -> str:
    if (root / path_in_repo).exists():
        return str(root / path_in_repo)
    return hf_hub_download(REPO, path_in_repo, repo_type="dataset", local_dir=root)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", nargs="+", default=SYSTEMS, choices=SYSTEMS)
    ap.add_argument("--per-system", type=int, default=1000)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    args = ap.parse_args()
    root = args.data_dir / "raw/mlaad"

    rows = []
    for system in args.systems:
        folder = f"fake/hi/{system}"
        # per-file downloads: snapshot_download would first list all ~100k files in the repo
        meta = pd.read_csv(_get(f"{folder}/meta.csv", root), sep="|").head(args.per_system)
        names = [Path(p).name for p in meta.path]
        print(f"{system}: downloading {len(names)} clips", flush=True)
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(lambda n: _get(f"{folder}/{n}", root), names))
        rows += [mlaad_row(rec, str(root / folder / n), system) for rec, n in zip(meta.to_dict("records"), names)]

    df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    df, dropped = drop_unloadable(df)
    if len(dropped):
        print(f"dropped {len(dropped)} unreadable / too-short clips")
    out = args.data_dir / "manifests/parts/hindi_mlaad.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.groupby("system").size().to_string())
    print(f"\npart: {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
