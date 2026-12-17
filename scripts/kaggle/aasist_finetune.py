"""Zigard F31: fine-tune the published AASIST on Zigard 2's hindi_v4 training data on a Kaggle GPU. Script kernel.

Needs the private datasets built from scripts/kaggle/build_aasist_bundle.py (the bundle + one per clip part) and accelerator "GPU T4 x2".
Same data, crops and phone presets as Zigard 2: the bundle holds the 4 s clean crops; this script passes them through
G.711 mu-law and Opus with zigard.channel.simulator (ffmpeg). Each epoch shows every train clip once through one
preset picked at random (as the LFCC-LCNN baseline); the epoch with the lowest validation EER (mean over presets) is
kept. Recipe from AASIST (Jung et al. 2022): Adam, lr 1e-4, weight decay 1e-4, weighted cross-entropy; the start is
the published ASVspoof 2019 LA weights. Training stops at MAX_EPOCHS or when the next epoch would pass BUDGET_H.

Outputs in /kaggle/working: scores.csv (split, preset, path, label, system, source, score; higher = more likely fake),
history.csv (written after every epoch), aasist_ft.pt (best weights), run_info.json.
Local check: ZIGARD_BUNDLE=<bundle dir> ZIGARD_OUT=<dir> ZIGARD_EPOCHS=1 python aasist_finetune.py
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

BUDGET_H = float(os.environ.get("ZIGARD_BUDGET_H", 6.5))  # training wall clock (Kaggle stops a GPU session at 12 h)
MAX_EPOCHS = int(os.environ.get("ZIGARD_EPOCHS", 30))
BATCH = int(os.environ.get("ZIGARD_BATCH", 32))
SEED = 0
PRESETS = ["clean", "g711_mulaw", "opus_nb"]
N = 64000
OUT = Path(os.environ.get("ZIGARD_OUT", "/kaggle/working"))


def find_bundle() -> Path:
    if os.environ.get("ZIGARD_BUNDLE"):
        return Path(os.environ["ZIGARD_BUNDLE"])
    hits = glob.glob("/kaggle/input/**/aasist_rows.csv", recursive=True)
    if not hits:
        sys.exit("bundle not found under /kaggle/input: attach the private zigard-aasist-bundle dataset")
    return Path(hits[0]).parent


def find_src(root: Path) -> Path:
    """Directory holding the zigard package: shipped as zigard_src.tar, or a folder if Kaggle unpacked it."""
    tars = list(root.glob("zigard_src.tar"))
    if tars:
        dest = Path("/tmp/zigard_src") if Path("/kaggle").exists() else OUT / "_src"
        with tarfile.open(tars[0]) as t:
            t.extractall(dest)
        return dest
    hits = glob.glob(str(root / "**/zigard/channel/simulator.py"), recursive=True)
    if not hits:
        sys.exit("zigard package not found in the bundle")
    return Path(hits[0]).parents[2]


ROOT = find_bundle()
sys.path.insert(0, str(find_src(ROOT)))
from zigard.channel import simulator  # noqa: E402
from zigard.eval.metrics import compute_eer  # noqa: E402
from zigard.models._aasist_vendored import Model  # noqa: E402


def ensure_ffmpeg() -> str:
    """Path of an ffmpeg with the encoders the presets need; falls back to imageio-ffmpeg's static build."""
    def ok(exe):
        try:
            enc = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
        except OSError:
            return False
        return "libopus" in enc and "pcm_mulaw" in enc
    exe = shutil.which("ffmpeg")
    if not (exe and ok(exe)):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "imageio-ffmpeg"], check=True)
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if not ok(exe):
            sys.exit("no ffmpeg with libopus and pcm_mulaw")
    simulator.FFMPEG = exe
    return subprocess.run([exe, "-version"], capture_output=True, text=True).stdout.splitlines()[0]


CLIPS = None  # int16 [U, N], set before the pool forks


def _channel(args):
    k, preset = args
    x = simulator.apply_channel(CLIPS[k].astype(np.float32) / 32768, preset)
    return k, np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16)


def main() -> None:
    global CLIPS
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    info = {"ffmpeg": ensure_ffmpeg(), "torch": torch.__version__,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    print(info, flush=True)
    rows = pd.read_csv(ROOT / "aasist_rows.csv")
    # on Kaggle each part is its own private dataset (a failed upload only costs one part)
    parts = sorted((Path("/kaggle/input") if Path("/kaggle/input").exists() else ROOT).rglob("aasist_clips_*.flac"),
                   key=lambda p: p.name)
    print("parts:", [p.name for p in parts], flush=True)
    CLIPS = np.concatenate([sf.read(p, dtype="int16")[0] for p in parts]).reshape(-1, N)
    print(f"{len(CLIPS)} clips loaded in {time.time() - t0:.0f} s", flush=True)
    if len(CLIPS) != rows.k.max() + 1:
        sys.exit(f"{len(CLIPS)} clips in the parts, but aasist_rows.csv needs {rows.k.max() + 1}: attach every part")

    audio = {"clean": CLIPS}
    for preset in PRESETS[1:]:
        t = time.time()
        arr = np.empty_like(CLIPS)
        with get_context("fork").Pool(os.cpu_count()) as pool:  # workers share CLIPS
            for k, x in pool.imap_unordered(_channel, [(k, preset) for k in range(len(CLIPS))], chunksize=64):
                arr[k] = x
        audio[preset] = arr
        print(f"{preset}: {time.time() - t:.0f} s", flush=True)
    info["codec_s"] = round(time.time() - t0)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = Model(json.loads((ROOT / "aasist_config.json").read_text()))
    net.load_state_dict(torch.load(ROOT / "AASIST.pth", map_location="cpu", weights_only=True))
    net = net.to(dev)
    model = torch.nn.DataParallel(net) if torch.cuda.device_count() > 1 else net
    opt = torch.optim.Adam(net.parameters(), lr=1e-4, weight_decay=1e-4)

    def batch(preset_idx, ks):
        x = np.stack([audio[PRESETS[p]][k] for p, k in zip(preset_idx, ks)])
        return torch.from_numpy(x.astype(np.float32) / 32768).to(dev)

    def fake_scores(preset, ks):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(ks), 128):
                b = ks[i:i + 128]
                o = model(batch([PRESETS.index(preset)] * len(b), b))[1]
                out.append((o[:, 0] - o[:, 1]).float().cpu())  # AASIST class 1 = bona fide
        return torch.cat(out).numpy()

    tr = rows[rows.split == "train"]
    va = rows[rows.split == "val"]
    ktr, ytr = tr.k.to_numpy(), tr.label.to_numpy()
    target = torch.from_numpy(1 - ytr)  # AASIST: 1 = bona fide, Zigard: 1 = fake
    n_fake, n_real = int(ytr.sum()), int((ytr == 0).sum())
    weight = torch.tensor([len(ytr) / (2 * n_fake), len(ytr) / (2 * n_real)], dtype=torch.float32, device=dev)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)

    history, best, t_train = [], (np.inf, None, -1), time.time()
    for epoch in range(MAX_EPOCHS):
        te = time.time()
        model.train()
        order, presets, losses = rng.permutation(len(ktr)), rng.integers(0, len(PRESETS), len(ktr)), []
        for i in range(0, len(order) - BATCH + 1, BATCH):  # drop the short last batch (batch norm)
            b = order[i:i + BATCH]
            loss = loss_fn(model(batch(presets[b], ktr[b]))[1], target[b].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        val = [compute_eer(fake_scores(p, va.k.to_numpy()), va.label.to_numpy())[0] for p in PRESETS]
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_eer": float(np.mean(val)),
                        **{f"val_eer_{p}": v for p, v in zip(PRESETS, val)}, "epoch_s": round(time.time() - te)})
        print(history[-1], flush=True)
        pd.DataFrame(history).to_csv(OUT / "history.csv", index=False)
        if np.mean(val) < best[0]:
            best = (float(np.mean(val)), {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, epoch)
            torch.save(best[1], OUT / "aasist_ft.pt")
        spent = time.time() - t_train
        if spent + spent / (epoch + 1) > BUDGET_H * 3600:
            print(f"stopping: the next epoch would pass the {BUDGET_H} h budget", flush=True)
            break
    net.load_state_dict(best[1])

    frames = []
    for split in ("test", "test_unseen"):
        sub = rows[rows.split == split].reset_index(drop=True)
        frames += [sub.assign(preset=p, score=fake_scores(p, sub.k.to_numpy())) for p in PRESETS]
    scores = pd.concat(frames, ignore_index=True)
    scores[["split", "preset", "path", "label", "system", "source", "score"]].to_csv(OUT / "scores.csv", index=False)
    for (split, preset), g in scores.groupby(["split", "preset"], sort=False):
        print(split, preset, f"EER {100 * compute_eer(g.score.to_numpy(), g.label.to_numpy())[0]:.2f} %", flush=True)
    info.update(best_epoch=best[2], best_val_eer=best[0], epochs_run=len(history), batch=BATCH, lr=1e-4,
                weight_decay=1e-4, seed=SEED, total_s=round(time.time() - t0))
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2))
    print("done", info, flush=True)


if __name__ == "__main__":
    main()
