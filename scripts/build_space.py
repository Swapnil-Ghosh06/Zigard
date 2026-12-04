"""Assemble the Hugging Face Space for Zigard 2 Open into build/hf-space/ (gitignored; it holds weights and audio).

    uv run python scripts/build_space.py                 # build
    cd build/hf-space && uv run python app.py            # test locally at http://127.0.0.1:7860

Copies web/hf-space/ (app.py, README.md, requirements.txt, packages.txt), the zigard package, the v2c-v4 head with
its calibration, LICENSE, and two sample clips: a FLEURS hi_in test clip (CC BY 4.0) and an Indic Parler-TTS test
clip (Apache-2.0). Never IndicVoices audio (no redistribution, docs/deployment-licences.md).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from zigard.predict import check_calibration, file_sha256

RUN = Path("runs/2026-12-03-xlsr-head-v2c-v4")  # Zigard 2 Open
MODEL_FILES = ["head.pt", "config.json", "calibration.json"]
# Fixed test-split clips (never trained on), the first of 10+ s in path order that Zigard 2 Open gets right.
SAMPLES = {
    "real_fleurs_hi.wav": Path("data/raw/fleurs/hi/test_00001.wav"),
    "ai_indic_parler.wav": Path("data/gen/indic_parler/indic_parler_test_00861.wav"),
}
ALLOWED_SAMPLE_ROOTS = ("data/raw/fleurs/", "data/gen/indic_parler/")


def build(out: Path, run: Path = RUN) -> None:
    for name, src in SAMPLES.items():
        if not str(src).startswith(ALLOWED_SAMPLE_ROOTS):
            raise ValueError(f"sample {src} is not FLEURS or Indic Parler-TTS audio")
    cfg = json.loads((run / "config.json").read_text())
    if not cfg.get("commercial_only"):
        raise ValueError(f"{run} is not a commercial-only (Zigard 2 Open) head")
    check_calibration(json.loads((run / "calibration.json").read_text()), file_sha256(run / "head.pt"))

    if out.exists():
        shutil.rmtree(out)
    shutil.copytree("web/hf-space", out, ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
    shutil.copytree("src/zigard", out / "zigard", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy("LICENSE", out / "LICENSE")
    (out / "model").mkdir()
    for f in MODEL_FILES:
        shutil.copy(run / f, out / "model" / f)
    (out / "samples").mkdir()
    for name, src in SAMPLES.items():
        shutil.copy(src, out / "samples" / name)
    (out / ".gitattributes").write_text("*.pt filter=lfs diff=lfs merge=lfs -text\n"
                                        "*.wav filter=lfs diff=lfs merge=lfs -text\n")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"built {out} ({size / 2**20:.1f} MB) from {run}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("build/hf-space"))
    build(ap.parse_args().out)


if __name__ == "__main__":
    main()
