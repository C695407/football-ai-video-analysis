"""Pitch-plane occupancy grids and PNG heatmaps.

Bins count raw calibrated samples. The PNG is a smoothed picture of that grid
on a pitch diagram, with image-up corresponding to the far touchline. The
grid artifact itself is row-major with row 0 at ``y = 0`` (the near touchline),
so a bin index is ``y_bin * bins_x + x_bin``. Neither one is an image-pixel map.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

from football_ai.calibration.pitch import PitchModel


def accumulate(
    points_m: list[tuple[float, float]],
    *,
    length_m: float,
    width_m: float,
    bins_x: int,
    bins_y: int,
) -> np.ndarray:
    """Count samples that land inside the pitch. Off-pitch points are skipped."""

    grid = np.zeros((bins_y, bins_x), dtype=np.int32)
    if not points_m:
        return grid
    xs = np.array([point[0] for point in points_m], dtype=np.float64)
    ys = np.array([point[1] for point in points_m], dtype=np.float64)
    inside = (xs >= 0.0) & (xs <= length_m) & (ys >= 0.0) & (ys <= width_m)
    if not np.any(inside):
        return grid
    col = np.minimum((xs[inside] / length_m * bins_x).astype(np.int32), bins_x - 1)
    row = np.minimum((ys[inside] / width_m * bins_y).astype(np.int32), bins_y - 1)
    np.add.at(grid, (row, col), 1)
    return grid


def flat_counts(grid: np.ndarray) -> list[int]:
    """Row-major counts. Index ``y_bin * bins_x + x_bin``, row 0 is y = 0."""

    return [int(value) for value in grid.reshape(-1)]


def colorize(grid: np.ndarray, sigma_bins: float, model: PitchModel) -> np.ndarray:
    """RGB picture of one grid. Far touchline is the top row after the flip."""

    blurred = _blur(grid.astype(np.float64), sigma_bins)
    peak = float(blurred.max()) if blurred.size else 0.0
    norm = blurred / peak if peak > 1e-9 else blurred
    picture = np.zeros(grid.shape + (3,), dtype=np.uint8)
    picture[..., 1] = 90
    picture[..., 0] = 30
    picture[..., 2] = 36
    heat = np.clip(norm, 0.0, 1.0)
    picture[..., 0] = np.clip(picture[..., 0] + heat * 220, 0, 255).astype(np.uint8)
    picture[..., 1] = np.clip(picture[..., 1] + heat * 140, 0, 255).astype(np.uint8)
    picture[..., 2] = np.clip(30 + (1.0 - heat) * 40, 0, 255).astype(np.uint8)
    _draw_pitch(picture, model)
    return np.flipud(picture)


def scale_image(rgb: np.ndarray, scale: int) -> np.ndarray:
    if scale <= 1:
        return rgb
    return np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)


def write_png(path: Path, rgb: np.ndarray) -> None:
    """Write an 8-bit RGB PNG. No GUI and no OpenCV."""

    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("PNG writer expects uint8 RGB.")
    height, width = rgb.shape[:2]
    raw = b"".join(b"\x00" + rgb[row].tobytes() for row in range(height))

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _blur(grid: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0 or grid.size == 0:
        return grid
    radius = max(1, int(round(3.0 * sigma)))
    axis = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (axis / sigma) ** 2)
    kernel /= kernel.sum()
    horizontal = _convolve(grid, kernel, axis=1)
    return _convolve(horizontal, kernel, axis=0)


def _convolve(grid: np.ndarray, kernel: np.ndarray, *, axis: int) -> np.ndarray:
    radius = len(kernel) // 2
    pad = [(0, 0)] * grid.ndim
    pad[axis] = (radius, radius)
    padded = np.pad(grid, pad, mode="edge")
    window = np.lib.stride_tricks.sliding_window_view(padded, len(kernel), axis=axis)
    return np.tensordot(window, kernel, axes=([-1], [0]))


def _draw_pitch(picture: np.ndarray, model: PitchModel) -> None:
    height, width = picture.shape[:2]
    if height < 2 or width < 2:
        return

    def pix(x_m: float, y_m: float) -> tuple[int, int]:
        col = int(round(x_m / model.length_m * (width - 1)))
        row = int(round(y_m / model.width_m * (height - 1)))
        return col, row

    for segment in model.segments:
        x0, y0 = pix(*segment.start)
        x1, y1 = pix(*segment.end)
        _line(picture, x0, y0, x1, y1)
    if model.circle_center is not None and model.circle_radius_m is not None:
        cx, cy = pix(*model.circle_center)
        radius = max(1, int(round(model.circle_radius_m / model.length_m * (width - 1))))
        _circle(picture, cx, cy, radius)


def _line(picture: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    for step in range(steps + 1):
        x_coord = int(round(x0 + (x1 - x0) * step / steps))
        y_coord = int(round(y0 + (y1 - y0) * step / steps))
        if 0 <= y_coord < picture.shape[0] and 0 <= x_coord < picture.shape[1]:
            picture[y_coord, x_coord] = (230, 230, 230)


def _circle(picture: np.ndarray, cx: int, cy: int, radius: int) -> None:
    steps = max(12, radius * 6)
    for step in range(steps):
        angle = 2.0 * np.pi * step / steps
        x_coord = int(round(cx + radius * np.cos(angle)))
        y_coord = int(round(cy + radius * np.sin(angle)))
        if 0 <= y_coord < picture.shape[0] and 0 <= x_coord < picture.shape[1]:
            picture[y_coord, x_coord] = (230, 230, 230)
