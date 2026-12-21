"""Zigard F40: frozen XLS-R 1B features on a Kaggle GPU (T4 x2), for the same head recipe as Zigard 2.2 Open.

Kaggle script kernel. Inputs (all PRIVATE datasets; they hold gated IndicVoices audio):
  zigard-aasist-bundle + zigard-aasist-clips-00..03   hindi_v4's fixed 4 s clean crops (scripts/kaggle/build_aasist_bundle.py)
  zigard-xlsr1b-bundle                                the 679 Kokoro crops hindi_v5 adds + zigard_src.tar
                                                      (scripts/kaggle/build_xlsr1b_bundle.py)
Applies the phone presets with zigard.channel.simulator, encodes each (clip, preset) ONCE with
zigard.models.ssl.SSLEncoder("facebook/wav2vec2-xls-r-1b") (the same mean ++ std pooling as the 300M cache),
one encoder per GPU. Train/val use only commercially licensed sources: F40 is about the Open model.

Output (/kaggle/working): feats_<preset>.npy float16 [n, 49, 2560], k_<preset>.npy (clip index of each row),
rows.csv (split, path, label, system, source, speaker, k), timing.json.
On the Mac: scripts/import_kaggle_features.py turns it into a FeatureStore for hindi_v5.

GROUP: "fit" (train + val) or "eval" (test + test_unseen); one kernel each, because all four together come to
~19.3 GB, too close to the 20 GB output limit. build_xlsr1b_bundle.py writes GROUP into each kernel's copy.
ZIGARD_LIMIT=N (env) or LIMIT below: only N clips per split, for a speed test.
"""

import json
import os
import queue
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

LIMIT = int(os.environ.get("ZIGARD_LIMIT", 0))
GROUP = os.environ.get("ZIGARD_GROUP", "fit")
GROUPS = {"fit": ["train", "val"], "eval": ["test", "test_unseen"]}
ENCODER = "facebook/wav2vec2-xls-r-1b"
N = 64000  # 4 s at 16 kHz, Zigard's crop
PRESETS = ["clean", "g711_mulaw", "opus_nb"]
SPEC = {"train": PRESETS, "val": ["clean", "g711_mulaw"], "test": PRESETS, "test_unseen": PRESETS}  # = the 300M cache
FEAT_SHAPE = (49, 2560)  # 48 layers + CNN output; mean ++ std of 1280-d hidden states
MAX_OUT_BYTES = 19e9  # Kaggle keeps at most 20 GB of /kaggle/working
CHUNK, BATCH = 512, 8
IN, OUT = Path("/kaggle/input"), Path("/kaggle/working")


def find(name: str) -> Path:
    hits = sorted(IN.rglob(name))
    if not hits:
        sys.exit(f"{name} not found under {IN}: attach the zigard-aasist-* and zigard-xlsr1b-bundle datasets")
    return hits[0]


def src_root() -> Path:
    """This bundle's zigard package (not the older copy in zigard-aasist-bundle); Kaggle may have unpacked the tar."""
    tars = [p for p in IN.rglob("zigard_src.tar") if "xlsr1b" in str(p)]
    if tars:
        with tarfile.open(tars[0]) as t:
            t.extractall("/tmp/zigard_src")
        return Path("/tmp/zigard_src")
    hits = [p for p in IN.rglob("zigard/channel/simulator.py") if "xlsr1b" in str(p)]
    if not hits:
        sys.exit("zigard code not found in the zigard-xlsr1b-bundle dataset")
    return hits[0].parents[2]


sys.path.insert(0, str(src_root()))
from zigard.channel import simulator  # noqa: E402
from zigard.data.sources import COMMERCIAL_SOURCES  # noqa: E402


# shortcut: ensure_ffmpeg/_channel copied from xlsr_finetune.py (a Kaggle script kernel is one file)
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


def load_rows() -> pd.DataFrame:
    """hindi_v4's rows + the Kokoro rows, with Kokoro's k shifted past the v4 clips; sets CLIPS."""
    global CLIPS
    rows = pd.read_csv(find("aasist_rows.csv"))
    parts = sorted(IN.rglob("aasist_clips_*.flac"), key=lambda p: p.name)
    v4 = np.concatenate([sf.read(p, dtype="int16")[0] for p in parts]).reshape(-1, N)
    if len(v4) != rows.k.max() + 1:
        sys.exit(f"{len(v4)} clips in the parts, but aasist_rows.csv needs {rows.k.max() + 1}: attach every part")
    kok = pd.read_csv(find("kokoro_rows.csv"))
    kclips = sf.read(find("kokoro_clips.flac"), dtype="int16")[0].reshape(-1, N)
    assert len(kclips) == kok.k.max() + 1, "kokoro clips and rows disagree"
    CLIPS = np.concatenate([v4, kclips])
    return pd.concat([rows, kok.assign(k=kok.k + len(v4))], ignore_index=True)


def select(rows: pd.DataFrame) -> pd.DataFrame:
    keep = rows.split.isin(["test", "test_unseen"]) | rows.source.isin(COMMERCIAL_SOURCES)
    sel = rows[keep & rows.split.isin(GROUPS[GROUP])]
    if LIMIT:
        sel = sel.groupby(["split", "label"], group_keys=False).head(LIMIT // 2)
    return sel.reset_index(drop=True)


def encode_all(audio: dict, ks: dict, gpus: int) -> dict:
    """Each GPU runs its own SSLEncoder on chunks taken from one queue; rows land in per-preset .npy memmaps."""
    import torch

    from zigard.models.ssl import SSLEncoder

    outs = {p: np.lib.format.open_memmap(OUT / f"feats_{p}.npy", mode="w+", dtype=np.float16,
                                         shape=(len(ks[p]), *FEAT_SHAPE)) for p in ks}
    jobs = queue.Queue()
    for p in ks:
        for a in range(0, len(ks[p]), CHUNK):
            jobs.put((p, a, min(a + CHUNK, len(ks[p]))))
    errors, done, lock = [], [0], threading.Lock()

    def worker(g):
        try:
            enc = SSLEncoder(ENCODER, device=f"cuda:{g}")
            while True:
                try:
                    p, a, b = jobs.get_nowait()
                except queue.Empty:
                    return
                for i in range(a, b, BATCH):
                    j = min(i + BATCH, b)
                    x = torch.from_numpy(audio[p][i:j].astype(np.float32) / 32768)
                    f = enc.encode(x).numpy()
                    assert f.shape[1:] == FEAT_SHAPE, f.shape
                    outs[p][i:j] = f.astype(np.float16)
                with lock:
                    done[0] += b - a
                    print(time.strftime("%H:%M"), f"encoded {done[0]}/{sum(map(len, ks.values()))}", flush=True)
        except Exception as e:  # noqa: BLE001 - re-raised in the main thread
            errors.append(e)

    t = time.time()
    threads = [threading.Thread(target=worker, args=(g,)) for g in range(gpus)]
    [th.start() for th in threads]
    [th.join() for th in threads]
    if errors:
        raise errors[0]
    for m in outs.values():
        m.flush()
    n = sum(map(len, ks.values()))
    return {"encode_s": round(time.time() - t), "encoded": n, "clips_per_s": round(n / (time.time() - t), 2)}


def main() -> None:
    import torch

    t0 = time.time()
    torch.set_num_threads(2)
    info = {"group": GROUP, "limit": LIMIT, "ffmpeg": ensure_ffmpeg(), "torch": torch.__version__,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    print(info, flush=True)
    sel = select(load_rows())
    sel.to_csv(OUT / "rows.csv", index=False)
    ks = {p: np.unique(sel[sel.split.isin([s for s, ps in SPEC.items() if p in ps])].k) for p in PRESETS}
    ks = {p: k for p, k in ks.items() if len(k)}
    need = sum(map(len, ks.values())) * np.prod(FEAT_SHAPE) * 2
    print({p: len(k) for p, k in ks.items()}, f"-> {need / 1e9:.1f} GB of features", flush=True)
    if need > MAX_OUT_BYTES:
        sys.exit(f"{need / 1e9:.1f} GB exceeds Kaggle's output limit: split the run")

    audio = {}
    for p in ks:
        t = time.time()
        np.save(OUT / f"k_{p}.npy", ks[p])
        if p == "clean":
            audio[p] = CLIPS[ks[p]]
        else:
            pos = {k: i for i, k in enumerate(ks[p])}
            audio[p] = np.zeros((len(ks[p]), N), dtype=np.int16)
            with get_context("fork").Pool(os.cpu_count()) as pool:
                for k, x in pool.imap_unordered(_channel, [(k, p) for k in ks[p]], chunksize=64):
                    audio[p][pos[k]] = x
        info[f"codec_s_{p}"] = round(time.time() - t)
        print(p, info[f"codec_s_{p}"], "s", flush=True)

    info.update(encode_all(audio, ks, max(torch.cuda.device_count(), 1)))
    info["total_s"] = round(time.time() - t0)
    (OUT / "timing.json").write_text(json.dumps(info, indent=1))
    print("TIMING", info, flush=True)


if __name__ == "__main__":
    main()
