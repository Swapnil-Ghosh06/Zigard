"""Zigard F44: "machine-touched" copies of real voices + the practice exam, as frozen XLS-R 300M features (Kaggle, T4 x2).

Most cloning tools end in a neural vocoder or codec decoder. Passing REAL training clips through such models gives
clips whose only machine part is that last step (label 1), so the head can learn its traces without a new TTS tool.
  copies/snac, copies/mimi       neural codecs (MIT; CC BY 4.0, Kyutai)
  copies/bigvgan, copies/hifigan mel-spectrogram vocoders (MIT, NVIDIA; MIT, Microsoft SpeechT5)
  copies/sham                    the same clip through the same resampling, padding and band-limit but NO model
                                 (label 0): without it, "processed twice" would be a free cue for "fake"
Vocos is left out on purpose: F5-TTS-style tools (IndicF5, in test_unseen) end in it, so it would leak the test.

Practice exam (split "practice"): fakes of the 5 non-commercial tools the Open models never train on (hindi_v5 train and
val rows of XTTS v2, Voxtral, Indri, Veena, Ringg) against the val reals. Used for model selection only, never training.

Output: feats_<preset>.npy, k_<preset>.npy, rows.csv (as xlsr1b_features.py), qc.csv (copy vs source), timing.json.
Needs xlsr1b_features.py in the zigard-xlsr1b-bundle dataset. LIMIT=N: N sources and N practice clips per tool.
"""

import json
import os
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

LIMIT = 0
COPIES = True  # False (F46): the practice exam only
ENCODER, FEAT_SHAPE = "facebook/wav2vec2-xls-r-300m", (25, 2048)
PER_SOURCE = 400  # real train clips per corpus (Kathbath, FLEURS, IndicVoices)
PAD = 4000  # 0.25 s of mirrored audio on each side while a model runs, cut off again: no edge transients in the copy
SEED, BATCH = 44, 8
REV = {"hubertsiuzdak/snac_24khz": "d73ad176a12188fcf4f360ba3bf2c2fbbe8f58ec",
       "kyutai/mimi": "89091b3e466eb6a9d11e537bf26b144f194978f7",
       "nvidia/bigvgan_v2_24khz_100band_256x": "c329ede9e9bbc100ddf5c91e2330a61921262370",
       "microsoft/speecht5_hifigan": "bb6f429406e86a9992357a972c0698b22043307d"}
OUT = Path("/kaggle/working")


def pick_sources(rows: pd.DataFrame, per_source: int, seed: int = SEED) -> pd.DataFrame:
    """Real train clips, `per_source` per corpus, spread over as many speakers as possible."""
    real = rows[(rows.split == "train") & (rows.label == 0)].sample(frac=1.0, random_state=seed)
    real = real.assign(rank=real.groupby("speaker").cumcount()).sort_values("rank", kind="stable")
    return real.groupby("source", group_keys=False).head(per_source).drop(columns="rank").reset_index(drop=True)


def practice_rows(rows: pd.DataFrame, commercial: frozenset) -> pd.DataFrame:
    fit = rows[rows.split.isin(["train", "val"])]
    fakes = fit[(fit.label == 1) & ~fit.source.isin(commercial)]
    reals = fit[(fit.split == "val") & (fit.label == 0)]
    return pd.concat([fakes, reals]).assign(split="practice").reset_index(drop=True)


def envelope_corr(a: np.ndarray, b: np.ndarray, frame: int = 320) -> float:
    """Correlation of the 20 ms loudness curves: near 1 if the copy still says the same thing at the same time."""
    ra, rb = (np.sqrt((x[: len(x) // frame * frame].reshape(-1, frame).astype(np.float64) ** 2).mean(1)) for x in (a, b))
    return float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else 0.0


def make_copies(x: np.ndarray, model, sr: int, finish, device: str = "cuda") -> np.ndarray:
    """int16 [n, N] at 16 kHz -> int16 [n, N]: pad, resample to `sr`, model, resample back, cut, `finish`."""
    import torch
    import torchaudio.functional as AF

    n, out = x.shape[1], []
    for i in range(0, len(x), BATCH):
        w = torch.from_numpy(x[i:i + BATCH].astype(np.float32) / 32768).to(device)
        w = torch.nn.functional.pad(w[:, None], (PAD, PAD), mode="reflect")[:, 0]
        up = AF.resample(w, 16000, sr) if sr != 16000 else w
        with torch.inference_mode():
            y = model(up.clamp(-1, 1))
        y = AF.resample(y, sr, 16000) if sr != 16000 else y
        y = torch.nn.functional.pad(y, (0, max(0, n + 2 * PAD - y.shape[1])))[:, PAD:PAD + n]
        for c in y.float().cpu().numpy():
            out.append(np.clip(np.round(finish(c) * 32767), -32768, 32767).astype(np.int16))
    return np.stack(out)


def load_models(device: str = "cuda") -> dict:
    """name -> (function [B, T] -> [B, T'], its sample rate). Loaded one by one by the caller."""
    import torch
    from huggingface_hub import snapshot_download

    def snac():
        from snac import SNAC
        r = "hubertsiuzdak/snac_24khz"
        m = SNAC.from_pretrained(r, revision=REV[r]).eval().to(device)
        return (lambda w: m(w[:, None])[0][:, 0]), 24000

    def mimi():
        from transformers import MimiModel
        r = "kyutai/mimi"
        m = MimiModel.from_pretrained(r, revision=REV[r]).eval().to(device)
        return (lambda w: m.decode(m.encode(w[:, None], num_quantizers=8).audio_codes).audio_values[:, 0]), 24000

    def bigvgan():
        r = "nvidia/bigvgan_v2_24khz_100band_256x"
        d = snapshot_download(r, revision=REV[r], allow_patterns=["*.py", "config.json", "bigvgan_generator.pt"])
        sys.path.insert(0, d)
        from bigvgan import BigVGAN, load_hparams_from_json
        from meldataset import get_mel_spectrogram
        h = load_hparams_from_json(f"{d}/config.json")
        m = BigVGAN(h, use_cuda_kernel=False)
        m.load_state_dict(torch.load(f"{d}/bigvgan_generator.pt", map_location="cpu", weights_only=True)["generator"])
        m.remove_weight_norm()
        m = m.eval().to(device)
        return (lambda w: m(get_mel_spectrogram(w, h))[:, 0]), 24000

    def hifigan():
        from transformers import SpeechT5FeatureExtractor, SpeechT5HifiGan
        r = "microsoft/speecht5_hifigan"
        m = SpeechT5HifiGan.from_pretrained(r, revision=REV[r]).eval().to(device)
        fe = SpeechT5FeatureExtractor()  # its defaults are the 16 kHz, 80-bin log-mel this vocoder was trained on

        def f(w):
            mel = fe(audio_target=[c for c in w.cpu().numpy()], sampling_rate=16000, return_tensors="pt").input_values
            return m(mel.to(device).float())
        return f, 16000

    return {"snac": snac, "mimi": mimi, "bigvgan": bigvgan, "hifigan": hifigan, "sham": lambda: ((lambda w: w), 24000)}


def main() -> None:
    if COPIES:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "snac==1.2.1"], check=True)
    bundle = next(p for p in Path("/kaggle/input").rglob("xlsr1b_features.py") if "xlsr1b" in str(p.parent))
    sys.path.insert(0, str(bundle.parent))
    import torch
    import xlsr1b_features as xf  # also puts this bundle's zigard package on sys.path

    from zigard.data.audio import band_limit, normalize
    from zigard.data.sources import COMMERCIAL_SOURCES

    t0 = time.time()
    torch.set_num_threads(2)
    xf.ENCODER, xf.FEAT_SHAPE = ENCODER, FEAT_SHAPE
    info = {"limit": LIMIT, "encoder": ENCODER, "copies": COPIES, "ffmpeg": xf.ensure_ffmpeg(), "torch": torch.__version__, "revisions": REV,
            "gpus": torch.cuda.device_count()}
    print(info, flush=True)
    rows = xf.load_rows()
    src = pick_sources(rows[rows.source.isin(COMMERCIAL_SOURCES)], LIMIT or PER_SOURCE)
    if LIMIT:
        src = src.head(LIMIT)
    prac = practice_rows(rows, COMMERCIAL_SOURCES)
    if LIMIT:
        prac = prac.groupby("system", group_keys=False).head(LIMIT).reset_index(drop=True)
    print("sources:", src.source.value_counts().to_dict(), "| practice:", prac.system.value_counts().to_dict(), flush=True)

    x, new_clips, new_rows, qc, base = xf.CLIPS[src.k.to_numpy()], [], [], [], len(xf.CLIPS)
    for name, load in (load_models() if COPIES else {}).items():
        t = time.time()
        fn, sr = load()
        y = make_copies(x, fn, sr, lambda c: normalize(band_limit(c)))
        corr = [envelope_corr(a, b) for a, b in zip(x, y)]
        qc.append(pd.DataFrame({"copy": name, "path": src.path, "envelope_corr": corr}))
        info[f"copy_{name}"] = {"s": round(time.time() - t), "median_envelope_corr": round(float(np.median(corr)), 3)}
        print(name, info[f"copy_{name}"], flush=True)
        if np.median(corr) < 0.8:
            sys.exit(f"{name}: copies do not match their sources, something is wrong")
        k = base + sum(map(len, new_clips)) + np.arange(len(y))
        fake = name != "sham"
        new_rows.append(src.assign(path=[f"copies/{name}/{i}" for i in src.k], k=k, label=int(fake),
                                   system=f"copy/{name}" if fake else "bonafide",
                                   source="zigard_gen" if fake else src.source))
        new_clips.append(y)
        del fn
        torch.cuda.empty_cache()
    if qc:
        pd.concat(qc).to_csv(OUT / "qc.csv", index=False)
    xf.CLIPS = np.concatenate([xf.CLIPS, *new_clips])
    sel = pd.concat([*new_rows, prac], ignore_index=True)
    sel.to_csv(OUT / "rows.csv", index=False)

    ks, audio = np.unique(sel.k), {}
    pos = {k: i for i, k in enumerate(ks)}
    for p in xf.PRESETS:
        t = time.time()
        np.save(OUT / f"k_{p}.npy", ks)
        if p == "clean":
            audio[p] = xf.CLIPS[ks]
            continue
        audio[p] = np.zeros((len(ks), xf.N), dtype=np.int16)
        with get_context("fork").Pool(os.cpu_count()) as pool:
            for k, c in pool.imap_unordered(xf._channel, [(k, p) for k in ks], chunksize=64):
                audio[p][pos[k]] = c
        info[f"codec_s_{p}"] = round(time.time() - t)
        print(p, info[f"codec_s_{p}"], "s", flush=True)
    info.update(xf.encode_all(audio, {p: ks for p in xf.PRESETS}, max(torch.cuda.device_count(), 1)))
    info["total_s"] = round(time.time() - t0)
    (OUT / "timing.json").write_text(json.dumps(info, indent=1))
    print("TIMING", info, flush=True)


if __name__ == "__main__":
    main()
