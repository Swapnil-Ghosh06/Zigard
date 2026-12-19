"""Pack the small PRIVATE Kaggle dataset and the kernel folders for the F36 XLS-R fine-tune (scripts/kaggle/xlsr_finetune.py).

    uv run python scripts/kaggle/build_xlsr_ft_bundle.py --out build/kaggle-xlsr-ft --seeds 0

Writes:
  <out>/bundle/        zigard_src.tar, head_seed<S>.pt (warm start: the one-class Zigard 2 Open head of seed S),
                       config.json, dataset-metadata.json  -> kaggle datasets create -p <out>/bundle
  <out>/kernel-s<S>/   xlsr_finetune.py with SEED set, kernel-metadata.json (private, GPU, internet, all datasets)
                       -> kaggle kernels push -p <out>/kernel-s<S> --accelerator NvidiaTeslaT4
The big audio stays in the existing private zigard-aasist-* datasets.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
USER = "swapnilgh0sh"
HEADS = "runs/2026-12-18-xlsr-head-v2c-oc-v4-seed{}"
AUDIO = [f"{USER}/zigard-aasist-bundle"] + [f"{USER}/zigard-aasist-clips-{i:02d}" for i in range(4)]
BUNDLE = f"{USER}/zigard-xlsr-ft-bundle"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = ap.parse_args()
    b = args.out / "bundle"
    b.mkdir(parents=True, exist_ok=True)
    for s in args.seeds:
        run = REPO / HEADS.format(s)
        cfg = json.loads((run / "config.json").read_text())
        assert cfg["loss"] == "ocsoftmax" and cfg["commercial_only"], f"{run} is not a licence-clean one-class head"
        shutil.copy(run / "head.pt", b / f"head_seed{s}.pt")
    cfg.pop("provenance", None)  # the frozen-head run's; the fine-tune records the code it was built from instead
    cfg["code_sha"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    (b / "config.json").write_text(json.dumps(cfg, indent=2))
    with tarfile.open(b / "zigard_src.tar", "w") as t:
        t.add(REPO / "src/zigard", arcname="zigard", filter=lambda i: None if "__pycache__" in i.name else i)
    (b / "dataset-metadata.json").write_text(json.dumps(
        {"title": BUNDLE.split("/")[1], "id": BUNDLE, "licenses": [{"name": "other"}]}, indent=2))

    code = (REPO / "scripts/kaggle/xlsr_finetune.py").read_text()
    for s in args.seeds:
        k = args.out / f"kernel-s{s}"
        k.mkdir(exist_ok=True)
        seeded, n = re.subn(r'os\.environ\.get\("ZIGARD_SEED", 0\)', f'os.environ.get("ZIGARD_SEED", {s})', code)
        assert n == 1
        (k / "xlsr_finetune.py").write_text(seeded)
        name = f"zigard-xlsr-ft-s{s}"
        (k / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{USER}/{name}", "title": name, "code_file": "xlsr_finetune.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": AUDIO + [BUNDLE], "competition_sources": [], "kernel_sources": []}, indent=2))
    print(f"bundle -> {b}; kernels -> {[f'kernel-s{s}' for s in args.seeds]}")


if __name__ == "__main__":
    main()
