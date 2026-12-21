"""Train LayerWeightedHead on cached features, sampling a random channel preset per clip each epoch."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch import nn

from zigard.channel.simulator import PRESETS
from zigard.eval.metrics import compute_eer
from zigard.features.cache import FeatureStore
from zigard.models.head import LayerWeightedHead, OCHead, OCSoftmaxLoss


@dataclass
class HeadConfig:
    epochs: int = 30
    lr: float = 1e-3
    batch_size: int = 64
    weight_decay: float = 1e-4
    patience: int = 5
    seed: int = 0
    hidden: int = 256
    dropout: float = 0.2
    presets: list[str] = field(default_factory=lambda: sorted(PRESETS))
    val_presets: list[str] = field(default_factory=lambda: ["clean", "g711_mulaw"])
    loss: str = "bce"  # or "ocsoftmax" (one-class head)
    layers: int | None = None  # F41: use hidden states 0..layers only (a half-size encoder); None = all
    distill_weight: float = 0.0  # F41: weight of the MSE pull towards a teacher's z-scored train scores
    min_epochs: int = 1  # F42: the best epoch is picked (and early stopping counted) only from this many epochs on
    swa_from: int | None = None  # F42: no early stopping; the head = mean weights of epochs swa_from..epochs-1


def load_split(store: FeatureStore, manifest: pd.DataFrame, split: str,
               presets: list[str], mask: pd.Series | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> feats [P, N', L, F] float16, labels [N'], keep [N'].

    `keep` = sorted positions (into the split-filtered manifest) cached in *every* preset; clips that
    failed to cache in any preset are left out (and counted), so features and labels stay aligned.
    """
    sub = manifest[manifest.split == split].reset_index(drop=True)
    cached = []
    for preset in presets:
        feats, idx = store.read(split, preset)
        if len(np.unique(idx)) != len(idx) or (len(idx) and (idx.min() < 0 or idx.max() >= len(sub))):
            raise ValueError(f"{split}/{preset}: cache idx has duplicates or rows outside the split ({len(sub)} clips)")
        cached.append((feats, idx))
    keep = np.arange(len(sub))
    if mask is not None:
        keep = np.flatnonzero(mask[manifest.split == split].to_numpy())
    wanted = len(keep)
    for _, idx in cached:
        keep = np.intersect1d(keep, idx)
    if len(keep) < wanted:
        print(f"{split}: {wanted - len(keep)} of {wanted} clips missing from the cache", flush=True)
    stacks = []
    for feats, idx in cached:
        pos = np.empty(len(sub), dtype=np.int64)
        pos[idx] = np.arange(len(idx))
        stacks.append(feats[pos[keep]])
    return np.stack(stacks), sub.label.to_numpy()[keep], keep


def _feature_stats(x: np.ndarray, chunk: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean/std per (layer, dim) over all presets and clips, accumulated in float64 chunk by chunk."""
    total = np.zeros(x.shape[2:], np.float64)
    sq = np.zeros(x.shape[2:], np.float64)
    count = 0
    for p in range(x.shape[0]):
        for i in range(0, x.shape[1], chunk):
            c = x[p, i:i + chunk].astype(np.float64)
            total += c.sum(0)
            sq += (c ** 2).sum(0)
            count += len(c)
    mean = total / count
    std = np.sqrt(np.maximum(sq / count - mean ** 2, 0))
    return torch.from_numpy(mean).float(), torch.from_numpy(std).float()


def _val_scores(head: LayerWeightedHead, feats: np.ndarray) -> list[torch.Tensor]:
    head.eval()
    with torch.no_grad():
        return [torch.cat([head(torch.from_numpy(feats[p, i:i + 512].astype(np.float32)))
                           for i in range(0, feats.shape[1], 512)]) for p in range(feats.shape[0])]


def _val_eer(scores: list[torch.Tensor], labels: np.ndarray) -> float:
    """Mean EER over val presets; NaN when val has only one class (logged, never used for stopping)."""
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(np.mean([compute_eer(s.numpy(), labels)[0] for s in scores]))


def _val_loss(scores: list[torch.Tensor], labels: np.ndarray, loss_fn: nn.Module) -> float:
    y = torch.from_numpy(labels.astype(np.float32))
    with torch.no_grad():
        return float(np.mean([loss_fn(s, y).item() for s in scores]))


def _teacher_targets(teacher: pd.DataFrame, manifest: pd.DataFrame, keep: np.ndarray,
                     presets: list[str]) -> np.ndarray:
    """-> [P, N] teacher scores for the kept train clips, z-scored per preset; every clip needs a score."""
    paths = manifest[manifest.split == "train"].path.to_numpy()[keep]
    out = []
    for preset in presets:
        t = teacher[(teacher.split == "train") & (teacher.preset == preset)].set_index("path").score
        t = t.reindex(paths).to_numpy(dtype=np.float64)
        if np.isnan(t).any():
            raise ValueError(f"teacher has no score for {int(np.isnan(t).sum())} train clips in {preset}")
        out.append((t - t.mean()) / t.std())
    return np.stack(out).astype(np.float32)


def train_head(store: FeatureStore, manifest: pd.DataFrame, cfg: HeadConfig,
               train_mask: pd.Series | None = None,
               teacher: pd.DataFrame | None = None) -> tuple[LayerWeightedHead, pd.DataFrame]:
    """`train_mask` (bool per manifest row) leaves False rows out of train and val.
    `teacher` (split, preset, path, score) is needed when `cfg.distill_weight` > 0."""
    torch.manual_seed(cfg.seed)
    train_x, train_y, keep = load_split(store, manifest, "train", cfg.presets, mask=train_mask)
    val_x, val_y, _ = load_split(store, manifest, "val", cfg.val_presets, mask=train_mask)
    if cfg.layers is not None:
        train_x, val_x = train_x[:, :, :cfg.layers + 1], val_x[:, :, :cfg.layers + 1]
    target = None
    if cfg.distill_weight > 0:
        if teacher is None:
            raise ValueError("distill_weight > 0 needs teacher scores")
        target = torch.from_numpy(_teacher_targets(teacher, manifest, keep, cfg.presets))
    n_presets, n, n_layers, feat_dim = train_x.shape
    if cfg.loss not in ("bce", "ocsoftmax"):
        raise ValueError(f"unknown loss {cfg.loss!r}")
    head = (OCHead if cfg.loss == "ocsoftmax" else LayerWeightedHead)(n_layers, feat_dim, cfg.hidden, cfg.dropout)
    head.set_normalization(*_feature_stats(train_x))
    # the student's score scale differs from the teacher's z-scores: a learned affine (not saved) maps one to the other
    affine = nn.Parameter(torch.tensor([1.0, 0.0]))
    opt = torch.optim.AdamW([{"params": head.parameters()}, {"params": [affine], "weight_decay": 0.0}],
                            lr=cfg.lr, weight_decay=cfg.weight_decay)
    pos_weight = torch.tensor((train_y == 0).sum() / max(1, (train_y == 1).sum()), dtype=torch.float32)
    loss_fn = OCSoftmaxLoss() if cfg.loss == "ocsoftmax" else nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    if cfg.swa_from is not None and not 0 <= cfg.swa_from < cfg.epochs:
        raise ValueError(f"swa_from {cfg.swa_from} must be in [0, epochs={cfg.epochs})")
    history, best, best_loss, stale = [], None, float("inf"), 0
    swa_sum, n_swa = None, 0
    for epoch in range(cfg.epochs):
        rng = np.random.default_rng([cfg.seed, epoch])
        preset_of = rng.integers(0, n_presets, size=n)
        perm = rng.permutation(n)
        head.train()
        losses = []
        for i in range(0, n, cfg.batch_size):
            b = perm[i:i + cfg.batch_size]
            x = torch.from_numpy(train_x[preset_of[b], b].astype(np.float32))
            y = torch.from_numpy(train_y[b].astype(np.float32))
            s = head(x)
            loss = loss_fn(s, y)
            if target is not None:
                t = target[preset_of[b], b]
                loss = loss + cfg.distill_weight * nn.functional.mse_loss(affine[0] * s + affine[1], t)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        scores = _val_scores(head, val_x)
        val_loss = _val_loss(scores, val_y, loss_fn)
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), val_loss=val_loss,
                            val_eer=_val_eer(scores, val_y)))
        if cfg.swa_from is not None:
            if epoch >= cfg.swa_from:
                sd = head.state_dict()
                swa_sum = {k: v.clone() for k, v in sd.items()} if swa_sum is None else {k: swa_sum[k] + sd[k] for k in sd}
                n_swa += 1
            continue
        if epoch + 1 < cfg.min_epochs:
            continue
        # stop on val loss: on a saturated val set EER ties at 0 while the loss still improves
        if best is None or val_loss < best_loss - 1e-4:
            best, best_loss, stale = copy.deepcopy(head.state_dict()), val_loss, 0
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    if swa_sum is not None:
        best = {k: v / n_swa for k, v in swa_sum.items()}
    head.load_state_dict(best)
    return head.eval(), pd.DataFrame(history, columns=["epoch", "train_loss", "val_loss", "val_eer"])


def score_features(head: LayerWeightedHead, store: FeatureStore, manifest: pd.DataFrame, presets: list[str],
                   splits: tuple[str, ...] = ("test", "test_unseen")) -> pd.DataFrame:
    """Scored clips frame (like harness.score_clips) computed from cached features."""
    frames = []
    for split in splits:
        keep = store.read_idx(split, presets[0])
        for preset in presets[1:]:
            keep = np.intersect1d(keep, store.read_idx(split, preset))  # clips cached in every preset, as load_split
        sub = manifest[manifest.split == split].reset_index(drop=True).iloc[keep].reset_index(drop=True)
        for preset in presets:  # one preset in memory at a time (F40: 3 presets of 1B features ran a 30 GB machine out)
            x, _, k = load_split(store, manifest, split, [preset])
            x = x[0][np.isin(k, keep)]
            with torch.no_grad():
                scores = torch.cat([head(torch.from_numpy(x[i:i + 512].astype(np.float32)))
                                    for i in range(0, len(x), 512)]).numpy()
            frames.append(sub.assign(preset=preset, score=scores))
    return pd.concat(frames, ignore_index=True)
