"""Lazy imports for the optional ML extra.

Importing :mod:`football_ai` does not import these packages. Detection loads
them on first use and tells the caller how to install them.
"""

from __future__ import annotations

from typing import Any

from football_ai.errors import MissingDependencyError

ML_INSTALL_HINT = (
    'Install the optional ML extra with: pip install -e ".[ml]" '
    "(packages: ultralytics, torch, opencv-python-headless). "
    "The base install leaves these out so unit tests run without a GPU or a weight download. "
    "Set stages.detect to false to prepare a run directory without detection."
)


def import_torch() -> Any:
    """Return the torch module, or raise with install instructions."""

    try:
        import torch
    except ImportError as exc:
        raise MissingDependencyError(
            "PyTorch is not installed, so detection cannot choose a CUDA or CPU device. "
            + ML_INSTALL_HINT
        ) from exc
    return torch


def import_cv2() -> Any:
    """Return the cv2 module, or raise with install instructions."""

    try:
        import cv2
    except ImportError as exc:
        raise MissingDependencyError(
            "OpenCV is not installed, so detection cannot read frames with cv2.VideoCapture. "
            + ML_INSTALL_HINT
        ) from exc
    return cv2


def import_yolo() -> Any:
    """Return the Ultralytics ``YOLO`` class, or raise with install instructions."""

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise MissingDependencyError(
            "Ultralytics is not installed, so the player and ball detector cannot load. "
            + ML_INSTALL_HINT
        ) from exc
    return YOLO
