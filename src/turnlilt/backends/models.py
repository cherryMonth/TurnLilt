"""Resolve and verify assets in one user-selected, offline model directory."""

import hashlib
import os
from pathlib import Path

from .manifest import MODELS


class ModelAssetsError(RuntimeError):
    """A required file is missing, unsafe, or differs from the pinned model."""


def models_root() -> Path:
    configured = os.environ.get("TURNLILT_MODELS")
    root = Path(configured).expanduser() if configured else Path.home() / ".turnlilt" / "models"
    if not root.is_absolute():
        raise ModelAssetsError("TURNLILT_MODELS must be an absolute directory")
    return root.resolve()


def asset_target(root: Path, relative: str) -> Path:
    target = root / relative
    if not target.resolve().is_relative_to(root):
        raise ModelAssetsError(f"Model file points outside TURNLILT_MODELS: {relative}")
    return target


def check_digest(path: Path, expected: str, *, label: str) -> None:
    try:
        if not path.is_file():
            raise ModelAssetsError(f"Missing model file in TURNLILT_MODELS: {label}")
        with path.open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
    except OSError as exc:
        raise ModelAssetsError(f"Cannot read model file: {label}") from exc
    if actual != expected:
        raise ModelAssetsError(f"SHA-256 mismatch for model file: {label}")


def model_path(name: str) -> Path:
    """Verify every file in the model group and return its local path."""
    try:
        entries = MODELS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown model: {name}") from exc
    root = models_root()
    for relative, digest in entries.items():
        target = asset_target(root, relative)
        check_digest(target, digest, label=relative)
    return root / name if len(entries) > 1 else target
