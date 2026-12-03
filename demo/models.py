"""Model registry and safe fallback loader for the Zigard Gradio demo."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from zigard.predict import Predictor

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_NAME = "v2 (current)"


@dataclass(frozen=True)
class ModelEntry:
    name: str
    run_dir: Path | None
    available: bool


def _checkpoint_exists(run_dir: Path | None) -> bool:
    if run_dir is None:
        return False
    return (run_dir / "head.pt").is_file() and (run_dir / "calibration.json").is_file()


def _resolve(path: Path | None) -> Path | None:
    if path is None:
        return None
    return path if path.is_absolute() else REPO_ROOT / path


_V2_RUN_DIR = _resolve(Path("runs/2026-12-03-xlsr-head-v2-v4"))
_V2C_RUN_DIR = _resolve(Path("runs/2026-12-03-xlsr-head-v2c"))
_V1_RUN_DIR = _resolve(Path("runs/2026-12-02-xlsr-head-v1"))
_V2_F13_RUN_DIR = _resolve(Path("runs/2026-12-03-xlsr-head-v2"))

MODEL_REGISTRY: dict[str, ModelEntry] = {
    "v2 (current)": ModelEntry(
        name="v2 (current)",
        run_dir=_V2_RUN_DIR,
        available=_checkpoint_exists(_V2_RUN_DIR),
    ),
    "v2c (commercial only)": ModelEntry(
        name="v2c (commercial only)",
        run_dir=_V2C_RUN_DIR,
        available=_checkpoint_exists(_V2C_RUN_DIR),
    ),
    "v1": ModelEntry(
        name="v1",
        run_dir=_V1_RUN_DIR,
        available=_checkpoint_exists(_V1_RUN_DIR),
    ),
    "v2 (F13)": ModelEntry(
        name="v2 (F13)",
        run_dir=_V2_F13_RUN_DIR,
        available=_checkpoint_exists(_V2_F13_RUN_DIR),
    ),
}


def available_model_names(registry: dict[str, ModelEntry] = MODEL_REGISTRY) -> list[str]:
    """Return names of models currently available on disk."""
    return [name for name, entry in registry.items() if entry.available]


class ModelStore:
    """Lazy-loading predictor cache with automatic fallback to the default model on error."""

    def __init__(self, registry: dict[str, ModelEntry] = MODEL_REGISTRY) -> None:
        self.registry = registry
        self._cache: dict[str, Predictor] = {}
        default_entry = self.registry[DEFAULT_MODEL_NAME]
        self._cache[DEFAULT_MODEL_NAME] = Predictor.from_run(default_entry.run_dir)

    def get(self, model_name: str) -> tuple[Predictor, str, str | None]:
        """Return `(predictor, active_model_name, warning_or_none)`.

        Falls back cleanly to `DEFAULT_MODEL_NAME` if `model_name` fails to load.
        """
        if model_name in self._cache:
            return self._cache[model_name], model_name, None

        entry = self.registry.get(model_name)
        if entry is None or not entry.available or entry.run_dir is None:
            msg = f"Model '{model_name}' is not available on disk; falling back to {DEFAULT_MODEL_NAME}."
            return self._cache[DEFAULT_MODEL_NAME], DEFAULT_MODEL_NAME, msg

        try:
            pred = Predictor.from_run(entry.run_dir)
        except Exception as exc:
            msg = (
                f"Failed to load '{model_name}' ({type(exc).__name__}: {exc}); "
                f"falling back to {DEFAULT_MODEL_NAME}."
            )
            return self._cache[DEFAULT_MODEL_NAME], DEFAULT_MODEL_NAME, msg

        self._cache[model_name] = pred
        return pred, model_name, None
