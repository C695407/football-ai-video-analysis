"""Standard pitch markings in meters.

Dimensions default to a generic FIFA-style 105 m by 68 m pitch. Penalty-area
and center-circle sizes are the usual fixed markings, centered on whatever
length and width the config names. They are not taken from one stadium.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Law-of-the-game sizes in meters. They stay constant when the touchlines move.
PENALTY_DEPTH_M = 16.5
PENALTY_WIDTH_M = 40.32
GOAL_AREA_DEPTH_M = 5.5
GOAL_AREA_WIDTH_M = 18.32
CENTER_CIRCLE_RADIUS_M = 9.15


@dataclass(frozen=True)
class Segment:
    """One straight pitch marking from ``start`` to ``end`` in meters."""

    name: str
    start: tuple[float, float]
    end: tuple[float, float]


@dataclass(frozen=True)
class PitchModel:
    """Lines and the center circle used to score a homography."""

    length_m: float
    width_m: float
    segments: tuple[Segment, ...]
    circle_center: tuple[float, float] | None
    circle_radius_m: float | None
    transverse_marks_m: tuple[float, ...]

    def distances(self, points: np.ndarray) -> np.ndarray:
        """Distance from each point to the nearest marking, in meters."""

        xy = np.asarray(points, dtype=np.float64)
        if xy.size == 0:
            return np.zeros((0,), dtype=np.float64)
        flat = xy.reshape(-1, 2)
        nearest = np.full(len(flat), np.inf, dtype=np.float64)
        if self.segments:
            starts = np.array([segment.start for segment in self.segments], dtype=np.float64)
            ends = np.array([segment.end for segment in self.segments], dtype=np.float64)
            nearest = np.min(_segment_distances(flat, starts, ends), axis=1)
        if self.circle_center is not None and self.circle_radius_m is not None:
            center = np.array(self.circle_center, dtype=np.float64)
            radial = np.abs(np.linalg.norm(flat - center, axis=1) - self.circle_radius_m)
            nearest = np.minimum(nearest, radial)
        return nearest.reshape(xy.shape[:-1])


def pitch_model(length_m: float, width_m: float) -> PitchModel:
    """Build the markings that a broadcast frame might show."""

    length = float(length_m)
    width = float(width_m)
    segments: list[Segment] = [
        Segment("touch_near", (0.0, 0.0), (length, 0.0)),
        Segment("touch_far", (0.0, width), (length, width)),
        Segment("goal_left", (0.0, 0.0), (0.0, width)),
        Segment("goal_right", (length, 0.0), (length, width)),
        Segment("halfway", (length / 2.0, 0.0), (length / 2.0, width)),
    ]
    segments.extend(_box("penalty_left", 0.0, length, width, PENALTY_DEPTH_M, PENALTY_WIDTH_M, positive=True))
    segments.extend(_box("penalty_right", length, length, width, PENALTY_DEPTH_M, PENALTY_WIDTH_M, positive=False))
    segments.extend(_box("goal_area_left", 0.0, length, width, GOAL_AREA_DEPTH_M, GOAL_AREA_WIDTH_M, positive=True))
    segments.extend(_box("goal_area_right", length, length, width, GOAL_AREA_DEPTH_M, GOAL_AREA_WIDTH_M, positive=False))
    circle_center: tuple[float, float] | None = None
    circle_radius: float | None = None
    if length > 2.0 * CENTER_CIRCLE_RADIUS_M and width > 2.0 * CENTER_CIRCLE_RADIUS_M:
        circle_center = (length / 2.0, width / 2.0)
        circle_radius = CENTER_CIRCLE_RADIUS_M
    marks = [0.0, length / 2.0, length]
    if _box_fits(length, width, PENALTY_DEPTH_M, PENALTY_WIDTH_M):
        marks.extend([PENALTY_DEPTH_M, length - PENALTY_DEPTH_M])
    if _box_fits(length, width, GOAL_AREA_DEPTH_M, GOAL_AREA_WIDTH_M):
        marks.extend([GOAL_AREA_DEPTH_M, length - GOAL_AREA_DEPTH_M])
    ordered = tuple(sorted({round(mark, 4) for mark in marks if 0.0 <= mark <= length}))
    return PitchModel(
        length_m=length,
        width_m=width,
        segments=tuple(segments),
        circle_center=circle_center,
        circle_radius_m=circle_radius,
        transverse_marks_m=ordered,
    )


def _box_fits(length: float, width: float, depth: float, box_width: float) -> bool:
    return length > 2.0 * depth and width > box_width


def _box(
    prefix: str,
    goal_x: float,
    length: float,
    width: float,
    depth: float,
    box_width: float,
    *,
    positive: bool,
) -> list[Segment]:
    if not _box_fits(length, width, depth, box_width):
        return []
    near = (width - box_width) / 2.0
    far = (width + box_width) / 2.0
    front = goal_x + depth if positive else goal_x - depth
    return [
        Segment(f"{prefix}_front", (front, near), (front, far)),
        Segment(f"{prefix}_near", (goal_x, near), (front, near)),
        Segment(f"{prefix}_far", (goal_x, far), (front, far)),
    ]


def _segment_distances(points: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Distance from each point to each segment. Shape is (N, M)."""

    delta = ends - starts
    length_sq = np.sum(delta * delta, axis=1)
    offset = points[:, None, :] - starts[None, :, :]
    scale = np.clip(np.sum(offset * delta, axis=2) / np.maximum(length_sq, 1e-12), 0.0, 1.0)
    closest = starts[None, :, :] + scale[:, :, None] * delta
    return np.linalg.norm(points[:, None, :] - closest, axis=2)
