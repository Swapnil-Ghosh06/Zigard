"""Download published model weights into data/weights/ (gitignored).

    uv run python scripts/download_weights.py aasist
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request

from zigard.data.sources import write_atomic
from zigard.models.aasist import WEIGHTS_PATH, WEIGHTS_URL

WEIGHTS = {"aasist": (WEIGHTS_URL, WEIGHTS_PATH)}


def main() -> None:
    names = sys.argv[1:] or list(WEIGHTS)
    for name in names:
        url, path = WEIGHTS[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url) as r:
            data = r.read()
        write_atomic(path, data)
        print(f"{name}: {path} ({len(data) / 1e6:.2f} MB) sha256={hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
