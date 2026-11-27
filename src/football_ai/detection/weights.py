"""Locate a model file without downloading or embedding weights."""

from __future__ import annotations

from pathlib import Path

from football_ai.errors import DetectionError


def resolve_model_reference(model: str, weights_dir: str | Path) -> str:
    """Return the string Ultralytics should open.

    An existing file (the path as given, or ``weights_dir`` / filename) is
    used as-is. Otherwise the original name is returned so Ultralytics can
    resolve a standard checkpoint such as ``yolo11s.pt``. This function never
    downloads a file.
    """

    text = model.strip()
    if not text:
        raise DetectionError(
            "detection.model is empty. Set it to a model name such as yolo11s.pt "
            "or to a local weight file. Do not commit the weight file."
        )
    direct = Path(text).expanduser()
    if direct.is_file():
        return str(direct)
    local = Path(weights_dir).expanduser() / direct.name
    if local.is_file():
        return str(local)
    return text
