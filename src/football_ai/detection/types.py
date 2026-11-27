"""Detector interface and the frames it consumes.

Backends implement :class:`Detector`. Tests substitute a fake. Nothing in
this module imports torch, ultralytics, or cv2.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class VideoFrame:
    """One decoded frame. ``image`` is whatever the reader produced.

    For the OpenCV reader that is a BGR array. A test double may use any
    object the matching detector understands. ``index`` is the source-video
    frame index and ``timestamp_sec`` is ``index / fps``.
    """

    index: int
    timestamp_sec: float
    image: Any


@dataclass(frozen=True)
class MappedDetection:
    """One box after ``class_map`` has been applied.

    Coordinates are image pixels. ``class_id`` is the model's class index.
    """

    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str


class Detector(Protocol):
    """Swappable player and ball detector.

    ``detect_batch`` receives only the current batch and returns one detection
    list per frame, in the same order. Implementations must not retain the
    images after they return.
    """

    model_name: str
    device_used: str
    fp16_used: bool

    def detect_batch(self, frames: Sequence[VideoFrame]) -> Sequence[Sequence[MappedDetection]]:
        """Run inference on ``frames``."""


def iter_batches(frames: Iterable[VideoFrame], batch_size: int) -> Iterator[list[VideoFrame]]:
    """Yield lists of at most ``batch_size`` frames, without storing the stream."""

    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}.")
    batch: list[VideoFrame] = []
    for frame in frames:
        batch.append(frame)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch
