"""Zigard F45 on Kaggle (T4 x2): check the final-exam clips, then encode them with both frozen encoders.

Inputs: outputs of zigard-f45-gen-a and -b (clips + jobs.csv) and the zigard-xlsr1b-bundle dataset.
Checks, made before any score exists: a clip needs 4 s after trimming and must not be silent; a tool is dropped if the median
character error rate of Whisper's transcripts against the texts is 0.5 or more (MAX_CER), i.e. it did not speak the Hindi text.
Clips go through zigard.data.dataset.ClipDataset (same trimming, band-limit and 4 s crop as every other test clip).
TRAIN = True (F48): the same for the training clips of zigard-f48-gen: split train, source zigard_gen, 1B features only.
Output: qc.csv, tools.json, and per encoder <300m|1b>/feats_<preset>.npy, k_<preset>.npy, rows.csv.
"""

import json
import os
import re
import sys
import unicodedata
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

IN, OUT = Path("/kaggle/input"), Path("/kaggle/working")
MAX_CER = 0.5
TRAIN = False
SPLIT, SOURCE, PREFIX = ("train", "zigard_gen", "f48") if TRAIN else ("exam", "exam", "exam")
PRESET_VOICES = {"libra": 8, "supertonic": 10, "kitten": 4, "svara": 2}
ASR, ASR_REV = "openai/whisper-large-v3-turbo", "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
ENCODERS = {"300m": ("facebook/wav2vec2-xls-r-300m", (25, 2048)), "1b": ("facebook/wav2vec2-xls-r-1b", (49, 2560))}
if TRAIN:
    del ENCODERS["300m"]


def plain(text: str) -> str:
    """Letters, vowel signs and digits only, so punctuation and spacing do not count as errors."""
    return "".join(c for c in unicodedata.normalize("NFC", text).lower() if unicodedata.category(c)[0] in "LMN")


def cer(ref: str, hyp: str) -> float:
    a, b = plain(ref), plain(hyp)
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1] / max(len(a), 1)


def exam_rows() -> pd.DataFrame:
    """One row per clip; tools in PRESET_VOICES speak with that many voices in turn, the others clone the job's speaker."""
    rows = []
    for jobs in sorted(IN.rglob("jobs.csv")):
        j = pd.read_csv(jobs, dtype={"speaker": str})
        for wav in sorted(jobs.parent.glob("exam/*/*.wav")):
            r = j.iloc[int(wav.stem)]
            rows.append(dict(path=f"{PREFIX}/{wav.parent.name}/{wav.name}", file=str(wav), label=1,
                             speaker=f"{wav.parent.name}/{int(wav.stem) % PRESET_VOICES[wav.parent.name]}" if wav.parent.name in PRESET_VOICES else r.speaker, language="hi",
                             system=wav.parent.name, split=SPLIT, source=SOURCE, text=r.text))
    df = pd.DataFrame(rows)
    assert df.path.is_unique, "a tool appears in two outputs"
    return df


def main() -> None:
    bundle = next(p for p in IN.rglob("xlsr1b_features.py") if "xlsr1b" in str(p.parent))
    sys.path.insert(0, str(bundle.parent))
    import soundfile as sf
    import torch
    import xlsr1b_features as xf
    from transformers import pipeline

    from zigard.data.audio import load_clip
    from zigard.data.dataset import ClipDataset

    print("ffmpeg", xf.ensure_ffmpeg(), flush=True)
    df = exam_rows()
    print(df.system.value_counts().to_dict(), flush=True)
    full = []
    for f in df.file:
        try:
            full.append(load_clip(f, max_seconds=30.0) if sf.info(f).frames else np.zeros(0, np.float32))
        except ValueError:  # ClipTooShortError
            full.append(np.zeros(0, np.float32))
    df["seconds"] = [len(x) / 16000 for x in full]
    df["silent"] = [not x.any() for x in full]
    df["kept"] = (df.seconds >= 4.0) & ~df.silent
    asr = pipeline("automatic-speech-recognition", model=ASR, revision=ASR_REV, device="cuda:0", torch_dtype=torch.float16)
    hyps = asr([{"raw": x, "sampling_rate": 16000} for x in np.array(full, dtype=object)[df.kept.to_numpy()]], batch_size=8,
               generate_kwargs={"language": "hindi", "task": "transcribe"})
    df.loc[df.kept, "whisper"] = [h["text"] for h in hyps]
    df.loc[df.kept, "cer"] = [cer(t, h) for t, h in zip(df.text[df.kept], df.whisper[df.kept])]
    del asr
    torch.cuda.empty_cache()
    df.drop(columns="file").to_csv(OUT / "qc.csv", index=False)
    med = df[df.kept].groupby("system").cer.median()
    tools = {t: {"made": int((df.system == t).sum()), "kept": int((df.kept & (df.system == t)).sum()),
                 "median_cer": round(float(med.get(t, 1.0)), 3), "in_exam": bool(med.get(t, 1.0) < MAX_CER)} for t in df.system.unique()}
    (OUT / "tools.json").write_text(json.dumps(tools, indent=1))
    print("TOOLS", tools, flush=True)

    good = df[df.kept & df.system.isin([t for t, v in tools.items() if v["in_exam"]])].reset_index(drop=True)
    ds = ClipDataset(good.assign(path=good.file), SPLIT, channel="clean", clip_seconds=4.0)
    xf.CLIPS = np.stack([np.clip(np.round(ds[i]["wav"].numpy() * 32767), -32768, 32767).astype(np.int16) for i in range(len(ds))])
    ks, audio = np.arange(len(good)), {"clean": xf.CLIPS}
    for p in xf.PRESETS[1:]:
        audio[p] = np.zeros_like(xf.CLIPS)
        with get_context("fork").Pool(os.cpu_count()) as pool:
            for k, c in pool.imap_unordered(xf._channel, [(k, p) for k in ks], chunksize=16):
                audio[p][k] = c
    rows = good.drop(columns=["file", "text", "whisper", "cer", "seconds", "silent", "kept"]).assign(k=ks)
    for tag, (name, shape) in ENCODERS.items():
        xf.ENCODER, xf.FEAT_SHAPE, xf.OUT = name, shape, OUT / tag
        xf.OUT.mkdir()
        rows.to_csv(xf.OUT / "rows.csv", index=False)
        for p in xf.PRESETS:
            np.save(xf.OUT / f"k_{p}.npy", ks)
        print(tag, xf.encode_all(audio, {p: ks for p in xf.PRESETS}, max(torch.cuda.device_count(), 1)), flush=True)


if __name__ == "__main__":
    main()
