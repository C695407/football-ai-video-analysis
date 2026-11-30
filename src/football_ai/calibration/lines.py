"""White pitch lines on a grass background.

Detection runs on a downsized frame. Coordinates are scaled back to the
original pixels so a homography lines up with ``bbox_xyxy``. OpenCV's
probabilistic Hough transform is used when ``cv2`` is installed. Otherwise a
NumPy accumulator does the same job, which is what the unit tests exercise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from football_ai.config import CalibrationConfig


@dataclass(frozen=True)
class Line:
    """One straight marking in original image pixels."""

    rho: float
    theta: float
    length: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class LineEvidence:
    """Lines plus a deterministic subsample of white pixels."""

    lines: tuple[Line, ...]
    white_xy: np.ndarray
    white_count: int


def _optional_cv2() -> Any | None:
    try:
        import cv2
    except ImportError:
        return None
    return cv2


def detect_lines(
    image: np.ndarray,
    settings: CalibrationConfig,
    *,
    include_lines: bool = True,
) -> LineEvidence | None:
    """Find white-on-grass lines. ``None`` means the array is not a frame.

    ``include_lines=False`` only counts and samples white pixels. The stage
    uses that cheaper path to reject a close-up before it spends time on a
    Hough transform.
    """

    bgr = as_bgr_uint8(image)
    if bgr is None:
        return None
    small, step = _downsample(bgr, settings.max_image_side)
    mask = white_on_grass_mask(small, settings)
    count = int(mask.sum())
    samples = _sample_white(mask, step) if count else np.zeros((0, 2), dtype=np.float64)
    if not include_lines or count < settings.min_white_pixels:
        return LineEvidence(lines=(), white_xy=samples, white_count=count)
    cv2 = _optional_cv2()
    if cv2 is not None:
        lines = _hough_cv2(mask, cv2, settings)
        if len(lines) < 4:
            lines = _hough_numpy(mask, settings)
    else:
        lines = _hough_numpy(mask, settings)
    scaled = tuple(_scale_line(line, step) for line in lines)
    return LineEvidence(lines=scaled, white_xy=samples, white_count=count)


def as_bgr_uint8(image: Any) -> np.ndarray | None:
    """Accept a BGR uint8 frame, or a float frame in ``[0, 1]`` or ``[0, 255]``."""

    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] < 3:
        return None
    if image.dtype == np.uint8:
        return np.ascontiguousarray(image[:, :, :3])
    data = image[:, :, :3].astype(np.float64)
    if not np.isfinite(data).all():
        return None
    peak = float(data.max()) if data.size else 0.0
    if peak <= 1.0:
        data = data * 255.0
    return np.clip(data, 0.0, 255.0).astype(np.uint8)


def white_on_grass_mask(image: np.ndarray, settings: CalibrationConfig) -> np.ndarray:
    """Boolean mask of bright, low-saturation pixels sitting on green grass."""

    blue = image[:, :, 0].astype(np.int16)
    green = image[:, :, 1].astype(np.int16)
    red = image[:, :, 2].astype(np.int16)
    high = np.maximum(np.maximum(red, green), blue)
    low = np.minimum(np.minimum(red, green), blue)
    white = (low >= settings.white_min) & ((high - low) <= settings.white_spread_max)
    if int(white.sum()) < settings.min_white_pixels:
        return np.zeros(white.shape, dtype=bool)
    grass = (
        (green > red + settings.grass_green_margin)
        & (green > blue + settings.grass_green_margin)
        & (green >= settings.grass_green_min)
    )
    near_grass = _dilate(grass, radius=5)
    return white & near_grass


def line_from_endpoints(x1: float, y1: float, x2: float, y2: float) -> Line | None:
    """Infinite line through the segment. ``x cos theta + y sin theta = rho``.

    ``theta`` is kept in ``[0, pi)``. Adding ``pi`` and reducing modulo ``pi``
    does not flip the normal, so ``rho`` keeps its sign. Forcing ``rho`` to be
    positive used to mirror lines on one side of the frame and made their
    intersections miss the pitch.
    """

    dx = x2 - x1
    dy = y2 - y1
    length = float(np.hypot(dx, dy))
    if length < 1.0:
        return None
    theta = float((np.arctan2(dy, dx) + np.pi / 2.0) % np.pi)
    rho = float(x1 * np.cos(theta) + y1 * np.sin(theta))
    return Line(rho=rho, theta=theta, length=length, x1=x1, y1=y1, x2=x2, y2=y2)


def _downsample(image: np.ndarray, max_side: int) -> tuple[np.ndarray, int]:
    height, width = image.shape[:2]
    step = max(1, int(np.ceil(max(height, width) / float(max_side))))
    if step == 1:
        return image, 1
    return image[::step, ::step], step


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Square dilation. Two 1D passes stay cheap on a downsized frame."""

    if radius <= 0:
        return mask
    values = mask.astype(np.uint8)
    padded = np.pad(values, ((0, 0), (radius, radius)))
    horizontal = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1, axis=1).max(axis=-1)
    padded = np.pad(horizontal, ((radius, radius), (0, 0)))
    vertical = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1, axis=0).max(axis=-1)
    return vertical.astype(bool)


def _sample_white(mask: np.ndarray, step: int) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    stride = max(1, int(np.ceil(xs.size / 800.0)))
    return np.column_stack(
        [xs[::stride].astype(np.float64) * step, ys[::stride].astype(np.float64) * step]
    )


def _scale_line(line: Line, step: int) -> Line:
    if step == 1:
        return line
    return Line(
        rho=line.rho * step,
        theta=line.theta,
        length=line.length * step,
        x1=line.x1 * step,
        y1=line.y1 * step,
        x2=line.x2 * step,
        y2=line.y2 * step,
    )


def _hough_numpy(mask: np.ndarray, settings: CalibrationConfig) -> list[Line]:
    ys, xs = np.nonzero(mask)
    if xs.size < settings.min_white_pixels:
        return []
    stride = max(1, int(xs.size // 5000))
    x_sample = xs[::stride].astype(np.float64)
    y_sample = ys[::stride].astype(np.float64)
    thetas = np.linspace(0.0, np.pi, 180, endpoint=False)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    rho = x_sample[:, None] * cos_t[None, :] + y_sample[:, None] * sin_t[None, :]
    rho_max = int(np.ceil(np.hypot(mask.shape[0], mask.shape[1]))) + 1
    rho_index = np.rint(rho).astype(np.int32) + rho_max
    valid = (rho_index >= 0) & (rho_index < 2 * rho_max + 1)
    accumulator = np.zeros((thetas.size, 2 * rho_max + 1), dtype=np.int32)
    for index in range(thetas.size):
        column = rho_index[valid[:, index], index]
        np.add.at(accumulator[index], column, 1)
    # A fixed fraction of the sample count hides the 18-yard line once the
    # touchlines dominate the accumulator. Keep peaks that are still a
    # meaningful share of the strongest line.
    strongest = int(accumulator.max()) if accumulator.size else 0
    min_votes = max(12, int(0.18 * strongest))
    peaks = _peaks(accumulator, thetas, rho_max, min_votes, limit=24)
    min_length = settings.min_line_length_ratio * float(max(mask.shape))
    lines: list[Line] = []
    full_x = xs.astype(np.float64)
    full_y = ys.astype(np.float64)
    for _votes, theta, rho_value in peaks:
        offset = np.abs(full_x * np.cos(theta) + full_y * np.sin(theta) - rho_value)
        near = offset <= 1.6
        if int(near.sum()) < 8:
            continue
        line = _line_from_pixels(full_x[near], full_y[near], theta, rho_value)
        if line is not None and line.length >= min_length:
            lines.append(line)
    return _merge_lines(lines)


def _hough_cv2(mask: np.ndarray, cv2: Any, settings: CalibrationConfig) -> list[Line]:
    edges = cv2.Canny(mask.astype(np.uint8) * 255, 50, 150)
    min_length = max(8.0, settings.min_line_length_ratio * float(max(mask.shape)))
    raw = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180.0,
        threshold=30,
        minLineLength=min_length,
        maxLineGap=12,
    )
    if raw is None:
        return []
    lines: list[Line] = []
    for row in raw.reshape(-1, 4):
        line = line_from_endpoints(float(row[0]), float(row[1]), float(row[2]), float(row[3]))
        if line is not None and line.length >= min_length:
            lines.append(line)
    return _merge_lines(lines)


def _peaks(
    accumulator: np.ndarray,
    thetas: np.ndarray,
    rho_max: int,
    min_votes: int,
    limit: int,
) -> list[tuple[int, float, float]]:
    work = accumulator.copy()
    found: list[tuple[int, float, float]] = []
    for _ in range(limit):
        flat = int(np.argmax(work))
        votes = int(work.flat[flat])
        if votes < min_votes:
            break
        theta_index, rho_index = np.unravel_index(flat, work.shape)
        found.append((votes, float(thetas[theta_index]), float(rho_index - rho_max)))
        t0 = max(0, int(theta_index) - 4)
        t1 = min(work.shape[0], int(theta_index) + 5)
        r0 = max(0, int(rho_index) - 8)
        r1 = min(work.shape[1], int(rho_index) + 9)
        work[t0:t1, r0:r1] = 0
    return found


def _line_from_pixels(xs: np.ndarray, ys: np.ndarray, theta: float, rho: float) -> Line | None:
    direction = np.array([-np.sin(theta), np.cos(theta)], dtype=np.float64)
    points = np.column_stack([xs, ys])
    center = points.mean(axis=0)
    projection = (points - center) @ direction
    start = center + direction * float(projection.min())
    end = center + direction * float(projection.max())
    return line_from_endpoints(float(start[0]), float(start[1]), float(end[0]), float(end[1]))


def _merge_lines(lines: list[Line]) -> list[Line]:
    ordered = sorted(lines, key=lambda line: line.length, reverse=True)
    kept: list[Line] = []
    for line in ordered:
        if any(_same_line(line, other) for other in kept):
            continue
        kept.append(line)
    return kept


def _same_line(first: Line, second: Line) -> bool:
    delta = abs(first.theta - second.theta) % np.pi
    delta = min(delta, np.pi - delta)
    if delta > np.deg2rad(8.0):
        return False
    return abs(first.rho - second.rho) < 12.0
