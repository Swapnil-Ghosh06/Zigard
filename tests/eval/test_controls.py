import numpy as np
import pandas as pd
import soundfile as sf

from zigard.data.manifest import MANIFEST_COLUMNS
from zigard.eval.controls import duration_only_eer


def _manifest(tmp_path, real_s, fake_s):
    rows = []
    for i, (label, sec) in enumerate([(0, s) for s in real_s] + [(1, s) for s in fake_s]):
        p = tmp_path / f"c{i}.wav"
        t = np.arange(int(sec * 16000)) / 16000
        sf.write(p, (0.3 * np.sin(2 * np.pi * 300 * t)).astype("float32"), 16000)
        rows.append(dict(path=str(p), label=label, speaker=f"s{i}", language="hi",
                         system="bonafide" if label == 0 else "sysA", split="test", source="t"))
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def test_duration_separates_when_lengths_differ(tmp_path):
    res = duration_only_eer(_manifest(tmp_path, [4, 4.5, 5], [7, 8, 9]), splits=("test",))
    assert res.loc[res.split == "test", "eer"].item() == 0.0


def test_duration_is_chance_when_lengths_match(tmp_path):
    res = duration_only_eer(_manifest(tmp_path, [5, 6, 7, 8], [5.1, 6.1, 6.9, 7.9]), splits=("test",))
    assert res.loc[res.split == "test", "eer"].item() >= 0.25
