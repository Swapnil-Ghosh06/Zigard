"""Zigard F41 on Kaggle (CPU): how fast is the 300M model on a plain CPU, and what do 8-bit weights and a half-size
encoder (first 12 of 24 transformer layers) buy?

Inputs: the PRIVATE zigard-xlsr1b-bundle (zigard code, the Zigard 2.2 Open head as v2c2_head.pt + v2c2_config.json)
and the zigard-aasist-* datasets (test_unseen audio). Internet on (XLS-R 300M from Hugging Face).
1. Speed: seconds per 4 s window, batch 1, all CPU cores: fp32 / int8, 24 / 12 layers (encoder + head).
2. Accuracy of int8: N_EACH real + N_EACH fake test_unseen clips (clean): EER of Zigard 2.2 with fp32 vs int8
   encoder weights, and the rank correlation of their scores. (The half-size head needs training: distill_train.py.)
LARGE = True (kernel zigard-f46-speed): the same for XLS-R 1B with the three F40 seed heads (output of zigard-xlsr1b-train),
without the half-size variants and on fewer clips.
Output: /kaggle/working/speed.json
"""

import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

IN, OUT = Path("/kaggle/input"), Path("/kaggle/working")
N = 64000
LARGE = False
N_EACH = 250 if LARGE else 600
REPS = 20


def find(name: str) -> Path:
    hits = sorted(IN.rglob(name))
    if not hits:
        sys.exit(f"{name} not found: attach the bundle and the zigard-aasist-* datasets")
    return hits[0]


def src_root() -> Path:
    hits = [p for p in IN.rglob("zigard_src.tar") if "xlsr1b" in str(p)]
    if hits:
        import tarfile
        with tarfile.open(hits[0]) as t:
            t.extractall("/tmp/src")
        return Path("/tmp/src")
    return next(p for p in IN.rglob("zigard/channel/simulator.py") if "xlsr1b" in str(p)).parents[2]


def main() -> None:
    sys.path.insert(0, str(src_root()))
    import torch
    from torch import nn

    from zigard.eval.metrics import compute_eer
    from zigard.models.head import EnsembleHead, OCHead, load_head
    from zigard.models.ssl import SSLEncoder

    torch.set_num_threads(os.cpu_count())
    engines = torch.backends.quantized.supported_engines
    torch.backends.quantized.engine = "fbgemm" if "fbgemm" in engines else "qnnpack"  # x86 / ARM int8 kernels
    if LARGE:
        dirs = sorted({p.parent for p in IN.rglob("head.pt") if "xlsr1b-head-v2c-oc-v5-seed" in p.parent.name})
        assert len(dirs) == 3, dirs
        head = EnsembleHead([load_head(d) for d in dirs]).eval()
    else:
        head_dir = Path("/tmp/v2c2")
        head_dir.mkdir(exist_ok=True)
        (head_dir / "head.pt").write_bytes(find("v2c2_head.pt").read_bytes())
        (head_dir / "config.json").write_text(find("v2c2_config.json").read_text())
        head = load_head(head_dir)

    fp32 = SSLEncoder("facebook/wav2vec2-xls-r-1b" if LARGE else "facebook/wav2vec2-xls-r-300m", device="cpu")
    int8 = SSLEncoder(fp32.name, device="cpu", model=torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(fp32.model), {nn.Linear}, dtype=torch.qint8))

    def half(enc):
        m = copy.deepcopy(enc.model)
        m.encoder.layers = m.encoder.layers[:12]
        m.config.num_hidden_layers = 12
        m.encoder.layer_norm = nn.Identity()  # full model: final LN only on state 24, so state 12 is pre-LN as in the cache
        return SSLEncoder(enc.name, device="cpu", model=m)

    names = ["fp32-48", "int8-48"] if LARGE else ["fp32-24", "int8-24"]
    variants = dict(zip(names, [fp32, int8]))
    if not LARGE:
        variants.update({"fp32-12": half(fp32), "int8-12": half(int8)})
    wav = torch.randn(1, N) * 0.1
    speed = {}
    # timing only: an untrained 3-member head of the half-size shape costs the same as a trained one
    half_head = EnsembleHead([OCHead(13, 2048) for _ in range(3)]).eval()
    for name, enc in variants.items():
        h = half_head if name.endswith("-12") else head
        with torch.no_grad():
            for _ in range(3):
                h(enc.encode(wav))  # warm-up
            t = time.perf_counter()
            for _ in range(REPS):
                h(enc.encode(wav))
        speed[name] = (time.perf_counter() - t) / REPS
        print(f"{name}: {speed[name]:.3f} s per 4 s window", flush=True)

    rows = pd.read_csv(find("aasist_rows.csv"))
    sel = rows[rows.split == "test_unseen"].groupby("label", group_keys=False).apply(
        lambda g: g.sample(min(N_EACH, len(g)), random_state=0))
    parts = sorted(IN.rglob("aasist_clips_*.flac"), key=lambda p: p.name)
    clips = np.concatenate([sf.read(p, dtype="int16")[0] for p in parts]).reshape(-1, N)
    x = torch.from_numpy(clips[sel.k.to_numpy()].astype(np.float32) / 32768)
    scores = {}
    for name in names:
        with torch.no_grad():
            # .half().float(): the fp16 rounding of the training cache, as XLSRDetector does
            scores[name] = torch.cat([head(variants[name].encode(x[i:i + 8]).half().float())
                                      for i in range(0, len(x), 8)]).numpy()
    y = sel.label.to_numpy()
    eer = {n: float(compute_eer(s, y)[0]) for n, s in scores.items()}
    rho = float(pd.Series(scores[names[0]]).rank().corr(pd.Series(scores[names[1]]).rank()))
    out = {"cpu_count": os.cpu_count(), "torch": torch.__version__, "int8_engine": torch.backends.quantized.engine, "seconds_per_4s_window": speed,
           "test_unseen_clean": {"n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()), "eer": eer,
                                 "spearman_fp32_int8": rho}}
    (OUT / "speed.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
