"""What produced a run: git commit, preprocessing version and phone presets (plus the feature cache's meta)."""

from __future__ import annotations

import dataclasses
import subprocess
from pathlib import Path


def _git(repo: Path, *args: str) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return r.stdout


def run_provenance(store_meta: dict | None = None, repo: Path = Path(".")) -> dict:
    from zigard.channel.simulator import PRESETS, presets_fingerprint
    from zigard.data import audio

    sha = _git(repo, "rev-parse", "HEAD")
    status = _git(repo, "status", "--porcelain")
    return {
        "git_sha": sha.strip() if sha else None,
        "git_dirty": True if status is None else bool(status.strip()),
        "preprocess_version": audio.PREPROCESS_VERSION,
        "presets": {k: dataclasses.asdict(v) for k, v in PRESETS.items()},
        "presets_fingerprint": presets_fingerprint(),
        "feature_store": store_meta,
    }
