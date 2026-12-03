"""Pack what the Kaggle GPU run needs into data/kaggle/bundle/zigard_bundle.tar (F13), for a PRIVATE Kaggle dataset.

Contents, laid out as the repo (extract at a repo root):
  src/zigard/**.py, scripts/gen/<tool>/{pyproject.toml,uv.lock,run.py}   code + locked envs
  data/gen/<tool>/jobs.csv                                               job lists (job ids name the outputs)
  data/gen/indicf5_own/ref_texts.csv                                     transcripts of IndicF5 reference clips
  data/raw/...                                                           every reference clip the jobs use

Reference clips include gated IndicVoices audio: the Kaggle dataset must stay private (no redistribution).
Also writes data/gen/indicf5_own/ref_texts.csv locally. Transcripts come from texts_hi.csv, and the few refs whose
text was filtered out by length are read from Hugging Face (text column only).

    uv run python scripts/kaggle/build_bundle.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import tarfile
from pathlib import Path

import pandas as pd
from huggingface_hub import HfFileSystem

from zigard.data.generate import strip_tags

TOOLS = ["indic_parler", "chatterbox_mtl", "indicf5_own"]


def _collect_texts():
    spec = importlib.util.spec_from_file_location("collect_texts", Path(__file__).parents[1] / "collect_texts.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ref_texts(d: Path, refs: pd.Series) -> pd.DataFrame:
    """Transcript of every reference clip (ref_path, ref_text); raises if any is missing."""
    texts = pd.read_csv(d / "manifests/texts_hi.csv", keep_default_na=False)
    known = dict(zip(texts.path, texts.text))
    missing = sorted(set(refs) - set(known))
    if missing:
        ct, fs = _collect_texts(), HfFileSystem()
        v2 = pd.read_csv(d / "manifests/hindi_v2.csv", keep_default_na=False)
        kath = v2[v2.path.isin(missing) & (v2.source == "kathbath")].drop_duplicates("path")
        iv = pd.read_csv(d / "manifests/parts/hindi_indicvoices.csv", keep_default_na=False)
        iv = iv[iv.path.isin(missing)]
        for f in ([ct.kathbath(fs, kath, d / "meta/kathbath_hindi_meta.parquet")] if len(kath) else []) + \
                 ([ct.indicvoices(fs, iv, {})] if len(iv) else []):
            known.update(zip(f.path, f.text.fillna("").str.strip()))
    out = pd.DataFrame({"ref_path": sorted(set(refs))})
    out["ref_text"] = out.ref_path.map(known).fillna("").map(strip_tags)
    if (out.ref_text == "").any():
        raise SystemExit(f"no transcript for {(out.ref_text == '').sum()} refs, e.g. {out[out.ref_text == ''].ref_path.iloc[0]}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("data/kaggle/bundle"))
    args = ap.parse_args()
    d = args.data_dir

    jobs = {t: pd.read_csv(d / f"gen/{t}/jobs.csv", dtype=str, keep_default_na=False) for t in TOOLS}
    rt = ref_texts(d, jobs["indicf5_own"].ref_path)
    rt.to_csv(d / "gen/indicf5_own/ref_texts.csv", index=False)
    refs = sorted(set().union(*(set(j.ref_path) - {""} for j in jobs.values())))

    args.out.mkdir(parents=True, exist_ok=True)
    tar_path = args.out / "zigard_bundle.tar"
    with tarfile.open(tar_path, "w") as tar:
        for p in sorted(Path("src/zigard").rglob("*.py")):
            tar.add(p, arcname=str(p))
        for t in TOOLS:
            for name in ("pyproject.toml", "uv.lock", "run.py"):
                tar.add(f"scripts/gen/{t}/{name}", arcname=f"scripts/gen/{t}/{name}")
            tar.add(d / f"gen/{t}/jobs.csv", arcname=f"data/gen/{t}/jobs.csv")
        tar.add(d / "gen/indicf5_own/ref_texts.csv", arcname="data/gen/indicf5_own/ref_texts.csv")
        for r in refs:
            tar.add(r, arcname=r)
    (args.out / "dataset-metadata.json").write_text(json.dumps(
        {"title": "zigard-f13-bundle", "id": "KAGGLE_USER/zigard-f13-bundle", "licenses": [{"name": "other"}]}, indent=1))
    print(f"{tar_path}: {tar_path.stat().st_size / 2**20:.0f} MB; {len(refs)} reference clips; "
          + ", ".join(f"{t} {len(j)} jobs" for t, j in jobs.items()))


if __name__ == "__main__":
    main()
