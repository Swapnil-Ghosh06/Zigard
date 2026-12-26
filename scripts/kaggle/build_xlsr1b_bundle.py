"""Pack the PRIVATE Kaggle dataset and kernel folders for F40 (frozen XLS-R 1B features, scripts/kaggle/xlsr1b_features.py).

    uv run python scripts/kaggle/build_xlsr1b_bundle.py --out build/kaggle-xlsr1b [--limit 64] [--encoder 300m]

--encoder 300m (F41) writes feature kernels zigard-xlsr300m-{fit,eval} (<out>/kernel-300m-<group>/) with the same code
and the Zigard 2.2 encoder, so the distillation student and its baseline use Kaggle's ffmpeg like the 1B teacher.

Writes:
  <out>/bundle/          kokoro_clips.flac + kokoro_rows.csv (the 679 Kokoro clips hindi_v5 adds to hindi_v4, cropped
                         exactly like build_aasist_bundle.py), zigard_src.tar, dataset-metadata.json
                         -> kaggle datasets create -p <out>/bundle        (later: kaggle datasets version -p ... -m ...)
  <out>/kernel-<group>/  xlsr1b_features.py with GROUP (and LIMIT) set, kernel-metadata.json (private, GPU, internet)
                         -> kaggle kernels push -p <out>/kernel-fit ; ... -p <out>/kernel-eval
  <out>/kernel-train/    xlsr1b_train.py: imports both outputs, trains 3 seeds, averages (push after fit and eval finish)
  <out>/kernel-speed/    speed_check.py (F41): CPU speed of fp32/int8 and 24/12 layers, int8 EER (needs v2c2_head.pt)
  <out>/kernel-seed-check/ distill_train.py with SEED_CHECK (F41): Mac heads on Kaggle features + seeds 3-8 plain/half
  <out>/kernel-f42/       the same with F42 = True: min-epochs / SWA arms, plain and half, 9 seeds each
  <out>/kernel-torch-check/ the same with PIN_TORCH = "2.15.0" (the Mac's torch): plain seeds 0-2
  <out>/kernel-distill/  distill_train.py (F41): 1B teacher scores, then 300M plain/distil/half arms (push after the 300M kernels)
  <out>/kernel-f44-features/ copies_features.py (F44, GPU): vocoder/codec copies of real clips + the practice exam (honours --limit)
  <out>/kernel-f44-train-<arm>/ copies_train.py (F44, CPU): one kernel per arm, 9 seeds, scored on the practice exam only
  <out>/kernel-f46-*/    the larger model (F46): train-{a,b,c}, practice (GPU), practice-score, speed
The bundle also carries hindi_v5.csv and train_head.py, import_kaggle_features.py, average_runs.py, score_cached.py,
build_ensemble.py, calibrate.py for the train and pack kernels.
The v4 audio stays in the existing private zigard-aasist-* datasets.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tarfile
from pathlib import Path

import pandas as pd
import soundfile as sf

from zigard.data.dataset import ClipDataset
from zigard.data.manifest import read_manifest
from zigard.features.encode import load_with_retry

REPO = Path(__file__).resolve().parents[2]
USER = "swapnilgh0sh"
N = 64000
BUNDLE = f"{USER}/zigard-xlsr1b-bundle"
ENCODERS = {"1b": ("facebook/wav2vec2-xls-r-1b", (49, 2560)), "300m": ("facebook/wav2vec2-xls-r-300m", (25, 2048))}
AUDIO = [f"{USER}/zigard-aasist-bundle"] + [f"{USER}/zigard-aasist-clips-{i:02d}" for i in range(4)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=Path("data/manifests/hindi_v5.csv"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="clips per split in the kernels (speed test); 0 = all")
    ap.add_argument("--encoder", choices=sorted(ENCODERS), default="1b")
    args = ap.parse_args()
    b = args.out / "bundle"
    b.mkdir(parents=True, exist_ok=True)

    manifest = read_manifest(args.manifest)
    kok = manifest[manifest.system == "kokoro"]
    rows, seen = [], {}
    with sf.SoundFile(b / "kokoro_clips.flac", "w", samplerate=16000, channels=1, subtype="PCM_16") as f:
        for split in ["train", "val", "test", "test_unseen"]:
            ds = ClipDataset(kok, split, channel="clean", clip_seconds=N / 16000, deterministic=True)
            for i in range(len(ds)):
                item, err = load_with_retry(ds, i)
                if err is not None:
                    raise SystemExit(f"{ds.df.path.iloc[i]}: {err}")  # 679 clips: fail loudly, never skip
                row = ds.df.iloc[i]
                if row.path not in seen:
                    seen[row.path] = len(seen)
                    f.write(item["wav"].numpy())
                rows.append({**row[["split", "path", "label", "system", "source", "speaker"]].to_dict(), "k": seen[row.path]})
    pd.DataFrame(rows).to_csv(b / "kokoro_rows.csv", index=False)
    with tarfile.open(b / "zigard_src.tar", "w") as t:
        t.add(REPO / "src/zigard", arcname="zigard", filter=lambda i: None if "__pycache__" in i.name else i)
    shutil.copy(args.manifest, b / "hindi_v5.csv")
    for name in ["train_head.py", "import_kaggle_features.py", "average_runs.py", "score_cached.py",
                 "build_ensemble.py", "calibrate.py"]:  # top level: the CLI skips subfolders
        shutil.copy(REPO / "scripts" / name, b / name)
    for name in ["xlsr1b_features.py", "distill_train.py"]:  # imported by the F44 kernels
        shutil.copy(REPO / "scripts/kaggle" / name, b / name)
    v2c2 = REPO / "runs/2026-12-20-xlsr-head-v2c2-oc-ens3"  # Zigard 2.2 Open, for speed_check.py (F41)
    shutil.copy(v2c2 / "head.pt", b / "v2c2_head.pt")
    shutil.copy(v2c2 / "config.json", b / "v2c2_config.json")
    for i in range(3):  # the Mac-trained members of Zigard 2.2, for zigard-seed-check (F41)
        shutil.copy(REPO / f"runs/2026-12-20-xlsr-head-v2c-oc-v5kokoro-seed{i}/head.pt", b / f"mac_seed{i}_head.pt")
    shutil.copy(REPO / "runs/2026-12-20-xlsr-head-v2c-oc-v5kokoro-seed0/config.json", b / "mac_seed_config.json")
    (b / "dataset-metadata.json").write_text(json.dumps(
        {"title": "zigard-xlsr1b-bundle", "id": BUNDLE, "licenses": [{"name": "other"}]}, indent=1))

    code = (REPO / "scripts/kaggle/xlsr1b_features.py").read_text()
    for group in ["fit", "eval"]:
        tag = args.encoder
        encoder, shape = ENCODERS[tag]
        k = args.out / (f"kernel-{group}" if tag == "1b" else f"kernel-{tag}-{group}")
        k.mkdir(parents=True, exist_ok=True)
        src = re.sub(r'GROUP = os.environ.get\("ZIGARD_GROUP", "fit"\)', f'GROUP = "{group}"', code)
        src = re.sub(r'LIMIT = int\(os.environ.get\("ZIGARD_LIMIT", 0\)\)', f"LIMIT = {args.limit}", src)
        src = src.replace('ENCODER = "facebook/wav2vec2-xls-r-1b"', f'ENCODER = "{encoder}"')
        src = src.replace("FEAT_SHAPE = (49, 2560)", f"FEAT_SHAPE = {shape}")
        assert f'GROUP = "{group}"' in src and f"LIMIT = {args.limit}" in src and f'ENCODER = "{encoder}"' in src \
            and f"FEAT_SHAPE = {shape}" in src, "kernel constants not found"
        (k / f"zigard-xlsr{tag}-{group}.py").write_text(src)
        (k / "kernel-metadata.json").write_text(json.dumps(
            {"id": f"{USER}/zigard-xlsr{tag}-{group}", "title": f"zigard-xlsr{tag}-{group}", "code_file": f"zigard-xlsr{tag}-{group}.py",
             "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
             "enable_internet": True, "dataset_sources": AUDIO + [BUNDLE], "kernel_sources": [], "competition_sources": [],
             "machine_shape": "NvidiaTeslaT4"}, indent=1))
    k = args.out / "kernel-train"
    k.mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / "scripts/kaggle/xlsr1b_train.py", k / "zigard-xlsr1b-train.py")
    (k / "kernel-metadata.json").write_text(json.dumps(
        {"id": f"{USER}/zigard-xlsr1b-train", "title": "zigard-xlsr1b-train", "code_file": "zigard-xlsr1b-train.py",
         "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
         "enable_internet": False, "dataset_sources": [BUNDLE], "competition_sources": [],
         "kernel_sources": [f"{USER}/zigard-xlsr1b-fit", f"{USER}/zigard-xlsr1b-eval"]}, indent=1))
    k = args.out / "kernel-distill"
    k.mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / "scripts/kaggle/distill_train.py", k / "zigard-distill.py")
    (k / "kernel-metadata.json").write_text(json.dumps(
        {"id": f"{USER}/zigard-distill", "title": "zigard-distill", "code_file": "zigard-distill.py",
         "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
         "enable_internet": False, "dataset_sources": [BUNDLE], "competition_sources": [],
         "kernel_sources": [f"{USER}/zigard-xlsr{t}" for t in ["1b-fit", "1b-train", "300m-fit", "300m-eval"]]}, indent=1))
    src = (REPO / "scripts/kaggle/distill_train.py").read_text()
    assert "SEED_CHECK = False" in src
    assert "PIN_TORCH = None" in src and "ROUND = None" in src
    for name, code, net in [("seed-check", src.replace("SEED_CHECK = False", "SEED_CHECK = True"), False),
                            ("torch-check", src.replace("SEED_CHECK = False", "SEED_CHECK = True")
                             .replace("PIN_TORCH = None", 'PIN_TORCH = "2.15.0"'), True),
                            *[(r, src.replace("ROUND = None", f'ROUND = "{r}"'), False) for r in ["f42", "f43"]]]:
        k = args.out / f"kernel-{name}"
        k.mkdir(parents=True, exist_ok=True)
        (k / f"zigard-{name}.py").write_text(code)
        (k / "kernel-metadata.json").write_text(json.dumps(
            {"id": f"{USER}/zigard-{name}", "title": f"zigard-{name}", "code_file": f"zigard-{name}.py",
             "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
             "enable_internet": net, "dataset_sources": [BUNDLE], "competition_sources": [],
             "kernel_sources": [f"{USER}/zigard-xlsr300m-fit", f"{USER}/zigard-xlsr300m-eval"]}, indent=1))
    feats = (REPO / "scripts/kaggle/copies_features.py").read_text()
    train = (REPO / "scripts/kaggle/copies_train.py").read_text()
    assert "\nLIMIT = 0\n" in feats and "\nONLY = None" in train
    for name, code, gpu, data, kernels in [
            ("f44-features", feats.replace("\nLIMIT = 0\n", f"\nLIMIT = {args.limit}\n"), True, AUDIO + [BUNDLE], []),
            *[(f"f44-train-{arm}", train.replace("\nONLY = None", f'\nONLY = "{arm}"'), False, [BUNDLE],
               [f"{USER}/zigard-xlsr300m-fit", f"{USER}/zigard-f44-features"]) for arm in ["base", "copies", "codecs", "vocoders"]]]:
        k = args.out / f"kernel-{name}"
        k.mkdir(parents=True, exist_ok=True)
        (k / f"zigard-{name}.py").write_text(code)
        (k / "kernel-metadata.json").write_text(json.dumps(
            {"id": f"{USER}/zigard-{name}", "title": f"zigard-{name}", "code_file": f"zigard-{name}.py",
             "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
             "enable_internet": gpu, "dataset_sources": data, "competition_sources": [], "kernel_sources": kernels,
             **({"machine_shape": "NvidiaTeslaT4"} if gpu else {})}, indent=1))
    large = (REPO / "scripts/kaggle/large_train.py").read_text()
    speed = (REPO / "scripts/kaggle/speed_check.py").read_text()
    enc_300m = 'ENCODER, FEAT_SHAPE = "facebook/wav2vec2-xls-r-300m", (25, 2048)'
    assert '\nPART = "a"\n' in large and "\nLARGE = False\n" in speed and "\nCOPIES = True" in feats and enc_300m in feats
    practice = feats.replace("\nCOPIES = True", "\nCOPIES = False").replace("\nLIMIT = 0\n", f"\nLIMIT = {args.limit}\n").replace(
        enc_300m, 'ENCODER, FEAT_SHAPE = "facebook/wav2vec2-xls-r-1b", (49, 2560)')
    for name, code, gpu, net, data, kernels in [
            *[(f"f46-train-{p}", large.replace('\nPART = "a"\n', f'\nPART = "{p}"\n'), False, False, [BUNDLE],
               ["xlsr1b-fit", "xlsr1b-eval"]) for p in "abc"],
            ("f46-practice", practice, True, True, AUDIO + [BUNDLE], []),
            ("f46-practice-score", large.replace('\nPART = "a"\n', '\nPART = "practice"\n'), False, False, [BUNDLE],
             ["f46-train-a", "f46-train-b", "f46-train-c", "f46-practice", "f44-features"]),
            ("f45-features", (REPO / "scripts/kaggle/exam_features.py").read_text(), True, True, [BUNDLE], ["f45-gen-a", "f45-gen-b"]),
            ("f45-score", large.replace('\nPART = "a"\n', '\nPART = "exam"\n'), False, False, [BUNDLE],
             ["f46-train-a", "f46-train-b", "f46-train-c", "f45-features", "xlsr1b-eval", "xlsr300m-eval"]),
            ("v2c2l-pack", large.replace('\nPART = "a"\n', '\nPART = "pack"\n'), False, False, [BUNDLE],
             ["f46-train-a", "f46-train-b", "f46-train-c", "xlsr1b-fit", "xlsr1b-eval"]),
            ("f48-features", (REPO / "scripts/kaggle/exam_features.py").read_text().replace("\nTRAIN = False\n", "\nTRAIN = True\n"),
             True, True, [BUNDLE], ["f48-gen"]),
            *[(f"f48-train-{p}", large.replace('\nPART = "a"\n', f'\nPART = "{p}"\n').replace("\nNEW = False\n", "\nNEW = True\n"),
               False, False, [BUNDLE], ["xlsr1b-fit", "f48-features", "f46-practice"]) for p in "abc"],
            ("f48-test", large.replace('\nPART = "a"\n', '\nPART = "f48-test"\n'), False, False, [BUNDLE],
             ["f48-train-a", "f48-train-b", "f48-train-c", "xlsr1b-eval"]),
            ("f49-features", (REPO / "scripts/kaggle/exam_features.py").read_text(), True, True, [BUNDLE], ["f49-gen-cpu", "f49-gen-kitten", "f49-gen-gpu"]),
            ("f49-score", large.replace('\nPART = "a"\n', '\nPART = "exam2"\n'), False, False, [BUNDLE],
             ["f46-train-a", "f46-train-b", "f46-train-c", "f48-train-a", "f48-train-b", "f48-train-c", "f49-features", "xlsr1b-eval", "xlsr300m-eval"]),
            ("f48-pack", large.replace('\nPART = "a"\n', '\nPART = "pack"\n').replace("\nNEW = False\n", "\nNEW = True\n"), False, False,
             [BUNDLE], ["f48-train-a", "f48-train-b", "f48-train-c", "xlsr1b-fit", "xlsr1b-eval"]),
            ("f48-check", (REPO / "scripts/kaggle/release_check.py").read_text(), False, True, AUDIO + [BUNDLE], ["f48-pack"]),
            ("v2c2l-check", (REPO / "scripts/kaggle/release_check.py").read_text(), False, True, AUDIO + [BUNDLE], ["v2c2l-pack"]),
            ("f46-speed", speed.replace("\nLARGE = False\n", "\nLARGE = True\n"), False, True, AUDIO + [BUNDLE], ["xlsr1b-train"])]:
        k = args.out / f"kernel-{name}"
        k.mkdir(parents=True, exist_ok=True)
        (k / f"zigard-{name}.py").write_text(code)
        (k / "kernel-metadata.json").write_text(json.dumps(
            {"id": f"{USER}/zigard-{name}", "title": f"zigard-{name}", "code_file": f"zigard-{name}.py",
             "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
             "enable_internet": net, "dataset_sources": data, "competition_sources": [],
             "kernel_sources": [f"{USER}/zigard-{s}" for s in kernels],
             **({"machine_shape": "NvidiaTeslaT4"} if gpu else {})}, indent=1))
    k = args.out / "kernel-speed"
    k.mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / "scripts/kaggle/speed_check.py", k / "zigard-speed.py")
    (k / "kernel-metadata.json").write_text(json.dumps(
        {"id": f"{USER}/zigard-speed", "title": "zigard-speed", "code_file": "zigard-speed.py",
         "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
         "enable_internet": True, "dataset_sources": AUDIO + [BUNDLE], "competition_sources": [], "kernel_sources": []},
        indent=1))
    print(f"{len(seen)} Kokoro clips, {len(rows)} rows -> {b}; kernels fit/eval (limit {args.limit})")


if __name__ == "__main__":
    main()
