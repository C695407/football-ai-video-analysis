"""Player torso crops ranked for jersey OCR.

The crop is the upper torso of a ``player`` or ``goalkeeper`` box. Ball and
referee tracks are ignored. A crop that falls outside the frame, or that is
smaller than the configured minimum, is skipped. At most
``max_crops_per_track`` crops are kept per ``track_id``, highest quality
first. Quality is crop area times Laplacian variance times detection
confidence, so a larger, sharper, more confident torso is preferred.

Sharpness is measured on the original crop. The array handed to OCR is
upscaled when it is shorter than ``upscale_min_height``. Upscaling does not
change the rank.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from football_ai.tracking.shot_cut import as_bgr_image

JERSEY_CLASSES = frozenset({"player", "goalkeeper"})


@dataclass(frozen=True)
class CropSettings:
    """Torso window and the filters applied before OCR."""

    torso_y_start: float = 0.12
    torso_y_end: float = 0.58
    torso_x_margin: float = 0.12
    min_crop_width: int = 14
    min_crop_height: int = 20
    min_track_confidence: float = 0.35
    max_crops_per_track: int = 12
    upscale_min_height: int = 64


@dataclass(frozen=True)
class CropRequest:
    """One tracked person on one frame. Coordinates are image pixels."""

    frame_idx: int
    track_id: int
    entity_id: int
    class_name: str
    team_id: int | None
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float


@dataclass(frozen=True)
class TorsoCrop:
    """A torso image ready for OCR, plus the rank that selected it."""

    frame_idx: int
    track_id: int
    entity_id: int
    team_id: int | None
    confidence: float
    quality: float
    image: np.ndarray
    bbox_xyxy: tuple[float, float, float, float]


def crop_quality(area: float, sharpness: float, confidence: float) -> float:
    """Rank a torso. Larger area, higher sharpness, and higher confidence win."""

    return float(area) * float(sharpness) * float(confidence)


def laplacian_variance(image: np.ndarray) -> float:
    """Variance of a 4-neighbour Laplacian. A flat crop scores 0."""

    gray = image.astype(np.float32, copy=False)
    if gray.ndim == 3:
        gray = gray.mean(axis=2)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    center = gray[1:-1, 1:-1]
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * center
    )
    return float(lap.var())


def upscale_to_min_height(image: np.ndarray, min_height: int) -> np.ndarray:
    """Nearest-neighbour resize so the crop is at least ``min_height`` pixels tall.

    Width scales by the same factor. An already-tall crop is returned unchanged.
    """

    height, width = image.shape[:2]
    if height <= 0 or width <= 0 or height >= min_height:
        return image
    new_height = int(min_height)
    new_width = max(1, int(round(width * (min_height / float(height)))))
    row_idx = np.linspace(0, height - 1, new_height)
    col_idx = np.linspace(0, width - 1, new_width)
    rows = np.clip(np.rint(row_idx).astype(np.int32), 0, height - 1)
    cols = np.clip(np.rint(col_idx).astype(np.int32), 0, width - 1)
    return np.ascontiguousarray(image[rows][:, cols])


def torso_rectangle(
    bbox_xyxy: Sequence[float],
    *,
    frame_width: int,
    frame_height: int,
    y_start: float,
    y_end: float,
    x_margin: float,
    min_width: int,
    min_height: int,
) -> tuple[int, int, int, int] | None:
    """Return the inclusive-exclusive torso slice, or ``None`` when it cannot be used.

    The window is inset from the full body box. A torso that crosses the frame
    border is out of bounds and is not clipped into a partial shirt. A window
    smaller than ``min_width`` by ``min_height`` is too small to read.
    """

    if len(bbox_xyxy) != 4:
        return None
    x1, y1, x2, y2 = (float(value) for value in bbox_xyxy)
    if not all(np.isfinite(value) for value in (x1, y1, x2, y2)):
        return None
    width = x2 - x1
    height = y2 - y1
    if width <= 0.0 or height <= 0.0:
        return None
    left_f = x1 + x_margin * width
    right_f = x2 - x_margin * width
    top_f = y1 + y_start * height
    bottom_f = y1 + y_end * height
    if right_f <= left_f or bottom_f <= top_f:
        return None
    if left_f < 0.0 or top_f < 0.0 or right_f > frame_width or bottom_f > frame_height:
        return None
    left = int(np.floor(left_f))
    top = int(np.floor(top_f))
    right = int(np.ceil(right_f))
    bottom = int(np.ceil(bottom_f))
    left = max(0, left)
    top = max(0, top)
    right = min(frame_width, right)
    bottom = min(frame_height, bottom)
    if right - left < min_width or bottom - top < min_height:
        return None
    return left, top, right, bottom


def _as_image(image: Any) -> np.ndarray | None:
    if image is None or isinstance(image, (str, bytes)):
        return None
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.stack((array, array, array), axis=-1)
    return as_bgr_image(array)


def select_crops(
    requests: Sequence[CropRequest],
    images: Mapping[int, Any],
    settings: CropSettings,
) -> list[TorsoCrop]:
    """Keep the best torso crops for each player or goalkeeper track.

    Requests for any other class, including ``ball``, are ignored. A missing
    frame, an out-of-bounds torso, or a track below ``min_track_confidence``
    contributes nothing. The result is ordered by ``track_id``, and within a
    track by descending quality.
    """

    buckets: dict[int, list[TorsoCrop]] = defaultdict(list)
    for request in requests:
        if request.class_name not in JERSEY_CLASSES:
            continue
        if request.confidence < settings.min_track_confidence:
            continue
        array = _as_image(images.get(request.frame_idx))
        if array is None:
            continue
        frame_height, frame_width = int(array.shape[0]), int(array.shape[1])
        bounds = torso_rectangle(
            request.bbox_xyxy,
            frame_width=frame_width,
            frame_height=frame_height,
            y_start=settings.torso_y_start,
            y_end=settings.torso_y_end,
            x_margin=settings.torso_x_margin,
            min_width=settings.min_crop_width,
            min_height=settings.min_crop_height,
        )
        if bounds is None:
            continue
        left, top, right, bottom = bounds
        crop = np.ascontiguousarray(array[top:bottom, left:right])
        area = float(crop.shape[0] * crop.shape[1])
        sharpness = laplacian_variance(crop)
        quality = crop_quality(area, sharpness, request.confidence)
        prepared = upscale_to_min_height(crop, settings.upscale_min_height)
        buckets[request.track_id].append(
            TorsoCrop(
                frame_idx=request.frame_idx,
                track_id=request.track_id,
                entity_id=request.entity_id,
                team_id=request.team_id,
                confidence=float(request.confidence),
                quality=quality,
                image=prepared,
                bbox_xyxy=tuple(float(value) for value in request.bbox_xyxy),
            )
        )
    chosen: list[TorsoCrop] = []
    for track_id in sorted(buckets):
        ranked = sorted(buckets[track_id], key=lambda crop: (-crop.quality, crop.frame_idx))
        chosen.extend(ranked[: settings.max_crops_per_track])
    return chosen
