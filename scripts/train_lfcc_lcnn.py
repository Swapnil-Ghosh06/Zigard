"""Train the LFCC-LCNN baseline (ASVspoof 2021) on the same data, crops and phone presets as Zigard, then score it.

    uv run python scripts/train_lfcc_lcnn.py --manifest data/manifests/hindi_v4.csv --run-name lfcc-lcnn-v4

LFCC features are cached once in --features (one .npz per split x preset: static LFCC float16 + manifest
positions). Each epoch shows every train clip once, through one of the presets picked at random; the epoch with
the lowest validation EER (mean over presets) is kept. Writes the same run files as train_head.py.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from zigard.data.dataset import ClipDataset
from zigard.data.manifest import read_manifest
from zigard.eval.harness import save_run, summarize, summarize_by_system
from zigard.eval.metrics import compute_eer
from zigard.features.encode import load_with_retry
from zigard.models.lcnn import LCNN, lfcc_extractor, with_deltas
from zigard.provenance import run_provenance

PRESETS = ["clean", "g711_mulaw", "opus_nb"]  # Zigard 2's training presets
SPLITS = ["train", "val", "test", "test_unseen"]


class _Safe:
    """ClipDataset item or None (a clip that fails twice is skipped, not fatal)."""

    def __init__(self, ds: ClipDataset) -> None:
        self.ds = ds

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int):
        return load_with_retry(self.ds, i)[0]


def _collate(items):
    items = [it for it in items if it is not None]
    return (torch.stack([it["wav"] for it in items]), torch.tensor([it["idx"] for it in items])) if items else None


def cache_lfcc(root: Path, manifest: pd.DataFrame, workers: int) -> None:
    root.mkdir(parents=True, exist_ok=True)
    lfcc = lfcc_extractor()
    for split in SPLITS:
        for preset in PRESETS:
            out = root / f"{split}_{preset}.npz"
            if out.exists():
                continue
            ds = ClipDataset(manifest, split, channel=preset, clip_seconds=4.0, deterministic=True)
            feats, idx = [], []
            for batch in DataLoader(_Safe(ds), batch_size=64, num_workers=workers, collate_fn=_collate):
                if batch is None:
                    continue
                with torch.no_grad():
                    feats.append(lfcc(batch[0]).numpy().astype(np.float16))
                idx.append(batch[1].numpy())
            idx = np.concatenate(idx)
            print(f"cached {split}/{preset}: {len(idx)} of {len(ds)} clips", flush=True)
            np.savez(out, feats=np.concatenate(feats), idx=idx)


def load(root: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    """-> feats [P, N', 20, T] float16 for clips cached in every preset, and their positions in the split."""
    parts = [np.load(root / f"{split}_{p}.npz") for p in PRESETS]
    keep = parts[0]["idx"]
    for z in parts[1:]:
        keep = np.intersect1d(keep, z["idx"])
    stacks = []
    for z in parts:
        pos = {int(j): k for k, j in enumerate(z["idx"])}
        stacks.append(z["feats"][[pos[int(j)] for j in keep]])
    return np.stack(stacks), keep


def _prep(x: np.ndarray, mean: torch.Tensor, std: torch.Tensor, dev: str) -> torch.Tensor:
    return (with_deltas(torch.from_numpy(x.astype(np.float32))).to(dev) - mean) / std


def score(net: LCNN, x: np.ndarray, mean, std, dev: str, bs: int = 256) -> np.ndarray:
    net.eval()
    with torch.no_grad():
        return torch.cat([net(_prep(x[i:i + bs], mean, std, dev)).cpu() for i in range(0, len(x), bs)]).numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--features", type=Path, default=Path("data/features/lfcc_v4"))
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    provenance = run_provenance()
    manifest = read_manifest(args.manifest)
    cache_lfcc(args.features, manifest, args.workers)
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    xtr, ktr = load(args.features, "train")
    ytr = manifest[manifest.split == "train"].label.to_numpy()[ktr].astype(np.float32)
    xva, kva = load(args.features, "val")
    yva = manifest[manifest.split == "val"].label.to_numpy()[kva]
    sample = with_deltas(torch.from_numpy(xtr[:, rng.choice(len(ktr), min(2000, len(ktr)), replace=False)].reshape(-1, *xtr.shape[2:]).astype(np.float32)))
    mean = sample.mean(dim=(0, 2), keepdim=True)[0].to(dev)
    std = sample.std(dim=(0, 2), keepdim=True)[0].to(dev) + 1e-5

    net = LCNN().to(dev)
    opt = torch.optim.Adam(net.parameters(), args.lr)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((ytr == 0).sum() / (ytr == 1).sum()), device=dev))
    history, best = [], (np.inf, None, -1)
    for epoch in range(args.epochs):
        net.train()
        order, presets, losses = rng.permutation(len(ktr)), rng.integers(0, len(PRESETS), len(ktr)), []
        for i in range(0, len(order), args.batch_size):
            b = order[i:i + args.batch_size]
            x = _prep(xtr[presets[b], b], mean, std, dev)
            loss = loss_fn(net(x), torch.from_numpy(ytr[b]).to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        val = [compute_eer(score(net, xva[p], mean, std, dev), yva)[0] for p in range(len(PRESETS))]
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_eer": float(np.mean(val)),
                        **{f"val_eer_{p}": v for p, v in zip(PRESETS, val)}})
        print(history[-1], flush=True)
        if np.mean(val) < best[0]:
            best = (float(np.mean(val)), {k: v.detach().clone() for k, v in net.state_dict().items()}, epoch)
    net.load_state_dict(best[1])

    frames = []
    for split in ("test", "test_unseen"):
        x, keep = load(args.features, split)
        sub = manifest[manifest.split == split].reset_index(drop=True).iloc[keep].reset_index(drop=True)
        frames += [sub.assign(preset=p, score=score(net, x[k], mean, std, dev)) for k, p in enumerate(PRESETS)]
    frame = pd.concat(frames, ignore_index=True)

    run_dir = args.runs_dir / f"{date.today().isoformat()}-{args.run_name}"
    results = summarize(frame)
    save_run(run_dir, results, {"model": "lfcc-lcnn", "manifest": str(args.manifest), "presets": PRESETS,
                                "epochs": args.epochs, "best_epoch": best[2], "lr": args.lr,
                                "batch_size": args.batch_size, "seed": args.seed}, provenance=provenance)
    summarize_by_system(frame).to_csv(run_dir / "metrics_by_system.csv", index=False)
    frame[["split", "preset", "path", "label", "system", "source", "score"]].to_csv(run_dir / "scores.csv", index=False)
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    torch.save({"state": net.state_dict(), "mean": mean.cpu(), "std": std.cpu()}, run_dir / "lcnn.pt")
    print(results[results.language == "all"].to_string(index=False))
    print(f"\nsaved to {run_dir}")


if __name__ == "__main__":
    main()
