"""Zigard F36: fine-tune XLS-R 300m end to end with the one-class head, licence-clean data, on a Kaggle GPU. Script kernel.

Attach (all PRIVATE, they hold gated IndicVoices audio): the AASIST bundle + clip parts from
scripts/kaggle/build_aasist_bundle.py (same 4 s clean crops as Zigard's feature cache) and the small bundle from
scripts/kaggle/build_xlsr_ft_bundle.py (zigard_src.tar + the warm-start heads). Accelerator "GPU T4 x2", internet on
(downloads facebook/wav2vec2-xls-r-300m).

Recipe: start from Zigard 2.1 Open's member head of seed SEED (OC-softmax, trained on frozen features), unfreeze the
XLS-R transformer (CNN feature encoder stays frozen), train on commercially licensable train clips only (as Zigard 2
Open), one phone preset picked at random per clip and epoch. Validation (commercial val, clean + G.711) runs before
training too; the fine-tuned epoch with the lowest val EER is kept, ties broken by val loss (EER saturates at 0). The warm start
is logged but is no candidate: it was picked on this val set already. The ship gate on test_unseen is the guard.

Outputs in /kaggle/working: scores.csv (split, preset, path, label, system, source, score; higher = more likely fake;
same clips as the F31 AASIST run, so scripts/bootstrap_ci.py compares them directly), history.csv,
run/{encoder/, head.pt, config.json} (a Zigard run folder: load_head reads it, SSLEncoder(run/encoder) the encoder),
run_info.json.
Local smoke test: ZIGARD_BUNDLE=<aasist bundle> ZIGARD_FT_BUNDLE=<ft bundle> ZIGARD_OUT=<dir> ZIGARD_MAX_STEPS=2 python xlsr_finetune.py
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
from torch import nn

SEED = int(os.environ.get("ZIGARD_SEED", 0))  # build_xlsr_ft_bundle.py writes one kernel per seed
# a frozen-encoder run shipped in the ft bundle as <name>_head.pt + <name>_config.json: score it on this kernel's audio,
# no training (the fair baseline for the fine-tuned runs: same ffmpeg build, same crops)
SCORE_ONLY = os.environ.get("ZIGARD_SCORE_ONLY", "")
BUDGET_H = float(os.environ.get("ZIGARD_BUDGET_H", 7.0))  # training wall clock; Kaggle stops a session at 12 h
MAX_EPOCHS = int(os.environ.get("ZIGARD_EPOCHS", 10))
MAX_STEPS = int(os.environ.get("ZIGARD_MAX_STEPS", 0))  # >0: smoke test (steps per epoch, 1 epoch, few eval clips)
BATCH = 16
LR_ENC, LR_HEAD, WD, WARMUP = 5e-6, 1e-4, 1e-4, 300
PRESETS = ["clean", "g711_mulaw", "opus_nb"]
VAL_PRESETS = ["clean", "g711_mulaw"]  # as the frozen-feature head's training
N = 64000
ENCODER = "facebook/wav2vec2-xls-r-300m"
OUT = Path(os.environ.get("ZIGARD_OUT", "/kaggle/working"))
IN = Path("/kaggle/input")


def find(env: str, name: str) -> Path:
    if os.environ.get(env):
        return Path(os.environ[env])
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not hits:
        sys.exit(f"{name} not found under /kaggle/input: attach the private Zigard datasets")
    return Path(hits[0]).parent


ROOT = find("ZIGARD_BUNDLE", "aasist_rows.csv")
FT = find("ZIGARD_FT_BUNDLE", f"{SCORE_ONLY}_head.pt" if SCORE_ONLY else f"head_seed{SEED}.pt")
if (FT / "zigard_src.tar").exists():
    SRC = Path("/tmp/zigard_src") if IN.exists() else OUT / "_src"
    with tarfile.open(FT / "zigard_src.tar") as t:
        t.extractall(SRC)
else:  # Kaggle unpacks .tar files in datasets
    hits = glob.glob(f"{FT}/**/zigard/models/head.py", recursive=True)
    if not hits:
        sys.exit("zigard package not found in the ft bundle")
    SRC = Path(hits[0]).parents[2]
sys.path.insert(0, str(SRC))
from zigard.channel import simulator  # noqa: E402
from zigard.data.sources import COMMERCIAL_SOURCES  # noqa: E402
from zigard.eval.metrics import compute_eer  # noqa: E402
from zigard.models.head import OCHead, OCSoftmaxLoss, load_head  # noqa: E402


# shortcut: ensure_ffmpeg/_channel copied from aasist_finetune.py (a Kaggle script kernel is one file)
def ensure_ffmpeg() -> str:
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


class Net(nn.Module):
    """Raw 16 kHz audio [B, T] -> score [B]; the same features as zigard.models.ssl.SSLEncoder.encode, with grad."""

    def __init__(self, enc: nn.Module, head: OCHead) -> None:
        super().__init__()
        self.enc, self.head = enc, head

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        x = (wav - wav.mean(1, keepdim=True)) / torch.sqrt(wav.var(1, keepdim=True) + 1e-7)
        with torch.autocast(wav.device.type, dtype=torch.float16, enabled=wav.is_cuda):
            hs = self.enc(x, output_hidden_states=True).hidden_states
        assert len(hs) == 25, f"{len(hs)} hidden states, XLS-R 300m has 25"
        h = torch.stack(hs, 1).float()
        feats = torch.cat([h.mean(2), h.std(2)], -1).half().float()  # rounded like the feature cache
        return self.head(feats)


def _scores(model, audio, dev, preset, ks):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(ks), 64):
            b = ks[i:i + 64]
            x = np.stack([audio[preset][k] for k in b])
            out.append(model(torch.from_numpy(x.astype(np.float32) / 32768).to(dev)).float().cpu())
    return torch.cat(out).numpy()


def write_scores(frames) -> None:
    out = pd.concat(frames, ignore_index=True)
    out[["split", "preset", "path", "label", "system", "source", "score"]].to_csv(OUT / "scores.csv", index=False)
    for (split, preset), g in out.groupby(["split", "preset"], sort=False):
        print(split, preset, f"EER {100 * compute_eer(g.score.to_numpy(), g.label.to_numpy())[0]:.2f} %", flush=True)


def main() -> None:
    global CLIPS
    from transformers import Wav2Vec2Model

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    smoke = MAX_STEPS > 0
    info = {"seed": SEED, "torch": torch.__version__, "ffmpeg": ensure_ffmpeg(),
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    print(info, flush=True)

    rows = pd.read_csv(ROOT / "aasist_rows.csv")
    parts = sorted((IN if IN.exists() else ROOT).rglob("aasist_clips_*.flac"), key=lambda p: p.name)
    CLIPS = np.concatenate([sf.read(p, dtype="int16")[0] for p in parts]).reshape(-1, N)
    if len(CLIPS) != rows.k.max() + 1:
        sys.exit(f"{len(CLIPS)} clips in the parts, but aasist_rows.csv needs {rows.k.max() + 1}: attach every part")
    unknown = set(rows.source) - set(COMMERCIAL_SOURCES) - {"indicsynth", "mlaad"}
    assert not unknown, f"sources with no licence entry: {unknown}"
    commercial = rows.source.isin(COMMERCIAL_SOURCES)
    tr = rows[(rows.split == "train") & commercial]
    va = rows[(rows.split == "val") & commercial]
    tests = {s: rows[rows.split == s].reset_index(drop=True) for s in ("test", "test_unseen")}
    if SCORE_ONLY:
        tr, va = tr.iloc[:0], va.iloc[:0]
    if smoke:  # a few clips of each label
        tr = tr.groupby("label").head(MAX_STEPS * BATCH)
        va = va.groupby("label").head(8)
        tests = {s: d.groupby("label").head(8).reset_index(drop=True) for s, d in tests.items()}
    need = np.unique(np.concatenate([tr.k, va.k] + [d.k for d in tests.values()]))
    print(f"{len(CLIPS)} clips loaded, {len(need)} used; train {len(tr)}, val {len(va)}", flush=True)

    audio = {"clean": CLIPS}
    for preset in PRESETS[1:]:
        t = time.time()
        arr = np.zeros_like(CLIPS)
        with get_context("fork").Pool(os.cpu_count()) as pool:
            for k, x in pool.imap_unordered(_channel, [(k, preset) for k in need], chunksize=64):
                arr[k] = x
        audio[preset] = arr
        print(f"{preset}: {time.time() - t:.0f} s", flush=True)
    info["codec_s"] = round(time.time() - t0)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    enc = Wav2Vec2Model.from_pretrained(ENCODER, layerdrop=0.0)
    if SCORE_ONLY:
        run = OUT / SCORE_ONLY
        run.mkdir(parents=True, exist_ok=True)
        shutil.copy(FT / f"{SCORE_ONLY}_head.pt", run / "head.pt")
        shutil.copy(FT / f"{SCORE_ONLY}_config.json", run / "config.json")
        model = Net(enc.eval(), load_head(run)).to(dev)
        frames = [sub.assign(split=split, preset=p, score=_scores(model, audio, dev, p, sub.k.to_numpy()))
                  for split, sub in tests.items() for p in PRESETS]
        write_scores(frames)
        info.update(score_only=SCORE_ONLY, total_s=round(time.time() - t0))
        (OUT / "run_info.json").write_text(json.dumps(info, indent=2))
        print("done", info, flush=True)
        return
    enc.freeze_feature_encoder()
    enc.gradient_checkpointing_enable()
    head = OCHead()
    head.load_state_dict(torch.load(FT / f"head_seed{SEED}.pt", map_location="cpu"))
    net = Net(enc, head).to(dev)
    # one GPU: transformers 5 collects hidden states in shared state, so DataParallel threads mixed them (49 vs 25)
    model = net
    opt = torch.optim.AdamW([{"params": [p for p in enc.parameters() if p.requires_grad], "lr": LR_ENC},
                             {"params": head.parameters(), "lr": LR_HEAD}], weight_decay=WD)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / WARMUP))
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    loss_fn = OCSoftmaxLoss()

    def batch(preset_idx, ks):
        x = np.stack([audio[PRESETS[p]][k] for p, k in zip(preset_idx, ks)])
        return torch.from_numpy(x.astype(np.float32) / 32768).to(dev)

    def scores(preset, ks):
        return _scores(model, audio, dev, preset, ks)

    yva = va.label.to_numpy()

    def validate():
        """EER per val preset and the mean val loss (picks the best state: val EER saturates at 0, as in train_head)."""
        s = [scores(p, va.k.to_numpy()) for p in VAL_PRESETS]
        loss = np.mean([loss_fn(torch.from_numpy(x), torch.from_numpy(yva).float()).item() for x in s])
        return [compute_eer(x, yva)[0] for x in s], float(loss)

    def snapshot():
        return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    val, vloss = validate()
    history = [{"epoch": -1, "train_loss": None, "val_loss": vloss, "val_eer": float(np.mean(val)),
                **{f"val_eer_{p}": v for p, v in zip(VAL_PRESETS, val)}, "epoch_s": 0}]
    print("warm start", history[-1], flush=True)
    # the warm-start head was itself picked by this val loss on this val set, so it is no candidate (it would win
    # by selection bias; F36 seed 1 kept it). Best fine-tuned epoch: lowest val EER, ties (EER saturates at 0) by loss.
    best = None
    ktr, ytr = tr.k.to_numpy(), torch.from_numpy(tr.label.to_numpy()).float()
    t_train = time.time()
    for epoch in range(1 if smoke else MAX_EPOCHS):
        te = time.time()
        model.train()
        order, presets, losses = rng.permutation(len(ktr)), rng.integers(0, len(PRESETS), len(ktr)), []
        for step, i in enumerate(range(0, len(order) - BATCH + 1, BATCH)):
            if smoke and step >= MAX_STEPS:
                break
            b = order[i:i + BATCH]
            loss = loss_fn(model(batch(presets[b], ktr[b])), ytr[b].to(dev))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        val, vloss = validate()
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": vloss, "val_eer": float(np.mean(val)),
                        **{f"val_eer_{p}": v for p, v in zip(VAL_PRESETS, val)}, "epoch_s": round(time.time() - te)})
        print(history[-1], flush=True)
        pd.DataFrame(history).to_csv(OUT / "history.csv", index=False)
        if best is None or (float(np.mean(val)), vloss) < best[0]:
            best = ((float(np.mean(val)), vloss), snapshot(), epoch)
        spent = time.time() - t_train
        if spent + spent / (epoch + 1) > BUDGET_H * 3600:
            print(f"stopping: the next epoch would pass the {BUDGET_H} h budget", flush=True)
            break
    net.load_state_dict(best[1])
    best_eer, best_loss = best[0]
    print(f"best epoch {best[2]} (val EER {100 * best_eer:.2f} %, val loss {best_loss:.4f})", flush=True)

    frames = []
    for split, sub in tests.items():
        frames += [sub.assign(split=split, preset=p, score=scores(p, sub.k.to_numpy())) for p in PRESETS]
    write_scores(frames)

    run = OUT / "run"
    enc.save_pretrained(run / "encoder")
    torch.save(head.state_dict(), run / "head.pt")
    cfg = json.loads((FT / "config.json").read_text())
    cfg.update(model="xlsr-ft", encoder="encoder", base_encoder=ENCODER, seed=SEED, warm_start=f"head_seed{SEED}.pt",
               lr_encoder=LR_ENC, lr_head=LR_HEAD, batch_size=BATCH, best_epoch=best[2], best_val_loss=best_loss, best_val_eer=best_eer)
    (run / "config.json").write_text(json.dumps(cfg, indent=2))
    info.update(best_epoch=best[2], best_val_loss=best_loss, best_val_eer=best_eer, warm_val_eer=history[0]["val_eer"],
                epochs_run=len(history) - 1, total_s=round(time.time() - t0))
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2))
    print("done", info, flush=True)


if __name__ == "__main__":
    main()
