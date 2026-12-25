"""Pack several trained heads (e.g. 3 seeds) into one run: head.pt holds an EnsembleHead.

Each member's score is z-scored with a mean/std fixed from its scores on the cached validation features (no test
data, no labels), then the members are averaged. Then scores test/test_unseen from the cache like train_head.py.

    uv run python scripts/build_ensemble.py --manifest data/manifests/hindi_v4.csv --commercial-only \\
        --runs runs/2026-12-18-xlsr-head-v2c-oc-v4-seed{0,1,2} --run-name xlsr-head-v2c1-oc-ens3
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from zigard.data.manifest import read_manifest
from zigard.data.sources import commercial_mask
from zigard.eval.harness import save_run, summarize, summarize_by_system
from zigard.features.cache import FeatureStore
from zigard.models.head import EnsembleHead, load_head
from zigard.models.ssl import DEFAULT_ENCODER
from zigard.provenance import run_provenance
from zigard.train.train_head import load_split, score_features


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--features", type=Path, default=Path("data/features/xlsr300m_v5"))  # v4 deleted 2026-12-20 (F38)
    ap.add_argument("--encoder", default=DEFAULT_ENCODER, help="the encoder the features and heads were made with")
    ap.add_argument("--val-presets", nargs="+", default=["clean", "g711_mulaw"])
    ap.add_argument("--commercial-only", action="store_true", help="z-score stats only from commercially licensed val")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    a = ap.parse_args()

    provenance = run_provenance()
    cfgs = [json.loads((r / "config.json").read_text()) for r in a.runs]
    if {c.get("encoder", DEFAULT_ENCODER) for c in cfgs} != {a.encoder}:
        raise SystemExit(f"member runs were not all trained on {a.encoder}")
    if len({(c.get("loss"), c.get("hidden"), c.get("dropout"), c.get("commercial_only")) for c in cfgs}) != 1:
        raise SystemExit("member runs differ in loss/hidden/dropout/commercial_only")
    heads = [load_head(r) for r in a.runs]
    manifest = read_manifest(a.manifest)
    store = FeatureStore.open(a.features, a.encoder, a.manifest, clip_seconds=4.0)
    mask = commercial_mask(manifest) if a.commercial_only else None
    val_x, _, _ = load_split(store, manifest, "val", a.val_presets, mask=mask)
    flat = val_x.reshape(-1, *val_x.shape[2:])
    with torch.no_grad():
        val = [torch.cat([h(torch.from_numpy(flat[i:i + 512].astype(np.float32))) for i in range(0, len(flat), 512)])
               for h in heads]
    mean = torch.stack([v.mean() for v in val])
    std = torch.stack([v.std() for v in val])
    ens = EnsembleHead(heads, mean, std).eval()

    frame = score_features(ens, store, manifest, cfgs[0]["presets"])
    run_dir = a.runs_dir / f"{date.today().isoformat()}-{a.run_name}"
    config = {**{k: v for k, v in cfgs[0].items() if k not in ("provenance", "seed")},
              "ensemble": len(heads), "members": [str(r) for r in a.runs],
              "score_mean": mean.tolist(), "score_std": std.tolist(),
              "znorm_from": f"val {a.val_presets}, commercial_only={a.commercial_only}, {len(flat)} rows"}
    save_run(run_dir, summarize(frame), config, store_meta=store.meta, provenance=provenance)
    summarize_by_system(frame).to_csv(run_dir / "metrics_by_system.csv", index=False)
    frame[["split", "preset", "path", "label", "system", "score"]].to_csv(run_dir / "scores.csv", index=False)
    torch.save(ens.state_dict(), run_dir / "head.pt")
    assert torch.allclose(load_head(run_dir)(torch.from_numpy(flat[:8].astype(np.float32))),
                          ens(torch.from_numpy(flat[:8].astype(np.float32))), atol=1e-5), "reload mismatch"
    print(pd.DataFrame({"run": [r.name for r in a.runs], "val_mean": mean.numpy(), "val_std": std.numpy()}))
    print(f"saved to {run_dir}")


if __name__ == "__main__":
    main()
