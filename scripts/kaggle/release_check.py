"""Zigard 2.2 Open Large on Kaggle (CPU): does the packed run work from audio, as a user would run it?

Inputs: the output of zigard-v2c2l-pack, the zigard-xlsr1b-bundle code and the zigard-aasist-* clips. Internet on (XLS-R 1B).
Writes 40 clean test_unseen crops (20 real, 20 fake) as WAV files, runs zigard.predict.Predictor on each and compares its
score with the packed run's own scores.csv (made from cached features). Output: release_check.csv.
"""

import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

IN, OUT, N = Path("/kaggle/input"), Path("/kaggle/working"), 64000


def main() -> None:
    tars = [p for p in IN.rglob("zigard_src.tar") if "xlsr1b" in str(p)]
    if tars:
        with tarfile.open(tars[0]) as t:
            t.extractall("/tmp/src")
        sys.path.insert(0, "/tmp/src")
    else:
        sys.path.insert(0, str(next(p for p in IN.rglob("zigard/channel/simulator.py") if "xlsr1b" in str(p)).parents[2]))
    from zigard.predict import Predictor

    run = next(p.parent for p in IN.rglob("calibration.json") if "v2c2l" in p.parent.name)
    rows = pd.read_csv(next(IN.rglob("aasist_rows.csv")))
    sel = pd.concat([rows[(rows.split == "test_unseen") & (rows.label == y)].sample(20, random_state=0) for y in (0, 1)])
    parts = sorted(IN.rglob("aasist_clips_*.flac"), key=lambda p: p.name)
    clips = np.concatenate([sf.read(p, dtype="int16")[0] for p in parts]).reshape(-1, N)
    s = pd.read_csv(run / "scores.csv")
    cached = s[(s.split == "test_unseen") & (s.preset == "clean")].set_index("path").score
    predictor, out = Predictor.from_run(run, device="cpu"), []
    for r in sel.itertuples():
        sf.write("/tmp/clip.wav", clips[r.k], 16000, subtype="PCM_16")
        t = time.perf_counter()
        p = predictor("/tmp/clip.wav")
        out.append(dict(label=r.label, system=r.system, live=p.score, cached=cached[r.path], verdict=p.verdict,
                        seconds=round(time.perf_counter() - t, 2)))
    d = pd.DataFrame(out)
    d.to_csv(OUT / "release_check.csv", index=False)
    print(d.to_string(), "\nlargest score difference:", (d.live - d.cached).abs().max())


if __name__ == "__main__":
    main()
