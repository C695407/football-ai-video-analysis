"""Image pixels to pitch-plane meters.

``solve_homography`` prefers ``cv2.findHomography`` when OpenCV is installed.
The base install uses a normalized direct linear transform in NumPy, so unit
tests do not need OpenCV, a GPU, or a downloaded model. Both paths return a
3x3 matrix that maps ``[u, v, 1]`` (pixels, origin at the top-left) to
``[x, y, w]`` on the pitch. Meters are ``x / w`` and ``y / w``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Exact correspondences (no rasterization) must round-trip well inside this.
EXACT_LENGTH_TOLERANCE_M = 0.05
# A synthetic pitch drawn a few pixels thick is allowed this much length error.
RASTER_LENGTH_TOLERANCE_M = 1.5


def _optional_cv2() -> Any | None:
    try:
        import cv2
    except ImportError:
        return None
    return cv2


def normalize_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley normalization. Returns normalized xy and the 3x3 transform."""

    center = points.mean(axis=0)
    shifted = points - center
    mean_distance = float(np.mean(np.linalg.norm(shifted, axis=1)))
    scale = np.sqrt(2.0) / mean_distance if mean_distance > 1e-12 else 1.0
    transform = np.array(
        [
            [scale, 0.0, -scale * center[0]],
            [0.0, scale, -scale * center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    homog = np.concatenate([points, np.ones((len(points), 1), dtype=np.float64)], axis=1)
    normalized = (transform @ homog.T).T
    return normalized[:, :2], transform


def dlt_homography(src_xy: np.ndarray, dst_xy: np.ndarray) -> np.ndarray:
    """Normalized DLT. ``src_xy`` and ``dst_xy`` are Nx2, N >= 4."""

    src = np.asarray(src_xy, dtype=np.float64)
    dst = np.asarray(dst_xy, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 4:
        raise ValueError("Homography needs at least four point correspondences.")
    src_n, src_t = normalize_points(src)
    dst_n, dst_t = normalize_points(dst)
    rows: list[list[float]] = []
    for (x_coord, y_coord), (u_coord, v_coord) in zip(src_n, dst_n, strict=True):
        rows.append([-x_coord, -y_coord, -1.0, 0.0, 0.0, 0.0, u_coord * x_coord, u_coord * y_coord, u_coord])
        rows.append([0.0, 0.0, 0.0, -x_coord, -y_coord, -1.0, v_coord * x_coord, v_coord * y_coord, v_coord])
    matrix = np.asarray(rows, dtype=np.float64)
    _, _, vh = np.linalg.svd(matrix)
    homography_n = vh[-1].reshape(3, 3)
    homography = np.linalg.inv(dst_t) @ homography_n @ src_t
    scale = homography[2, 2]
    if abs(scale) > 1e-15:
        homography = homography / scale
    return homography


def solve_homography(
    src_xy: np.ndarray,
    dst_xy: np.ndarray,
    *,
    cv2_module: Any | None = None,
    reproj_threshold: float = 3.0,
) -> np.ndarray:
    """Map source pixels to destination meters.

    OpenCV's ``findHomography`` is used when ``cv2`` is available. More than
    four correspondences are fit with RANSAC. The NumPy DLT is the fallback
    and the path unit tests run without the ``ml`` extra.
    """

    src = np.ascontiguousarray(src_xy, dtype=np.float64)
    dst = np.ascontiguousarray(dst_xy, dtype=np.float64)
    cv2 = cv2_module if cv2_module is not None else _optional_cv2()
    if cv2 is not None and len(src) >= 4:
        method = 0
        kwargs: dict[str, float] = {}
        if len(src) > 4:
            method = int(getattr(cv2, "RANSAC", 8))
            kwargs["reproj_threshold"] = float(reproj_threshold)
        try:
            if kwargs:
                solved, _mask = cv2.findHomography(src, dst, method, kwargs["reproj_threshold"])
            else:
                solved, _mask = cv2.findHomography(src, dst, method)
        except TypeError:
            solved = None
        if solved is not None:
            homography = np.asarray(solved, dtype=np.float64)
            if homography.shape == (3, 3) and np.isfinite(homography).all():
                scale = homography[2, 2]
                if abs(scale) > 1e-15:
                    homography = homography / scale
                return homography
    return dlt_homography(src, dst)


def project_points(homography: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Project Nx2 pixels to Nx2 pitch meters. Non-finite rows are NaN."""

    points = np.asarray(pixels, dtype=np.float64)
    if points.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    homog = np.concatenate([points.reshape(-1, 2), np.ones((len(points), 1))], axis=1)
    mapped = (np.asarray(homography, dtype=np.float64) @ homog.T).T
    weight = mapped[:, 2]
    output = np.full((len(points), 2), np.nan, dtype=np.float64)
    good = np.isfinite(weight) & (np.abs(weight) > 1e-12)
    output[good] = mapped[good, :2] / weight[good, None]
    return output


def project_batch(homographies: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Project pixels through several homographies. Result is (B, N, 2)."""

    matrices = np.asarray(homographies, dtype=np.float64)
    points = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    homog = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    mapped = np.einsum("bij,nj->bni", matrices, homog)
    weight = mapped[:, :, 2]
    output = np.full(mapped.shape[:2] + (2,), np.nan, dtype=np.float64)
    good = np.isfinite(weight) & (np.abs(weight) > 1e-12)
    output[good] = mapped[good, :2] / weight[good, None]
    return output
