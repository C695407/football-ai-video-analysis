"""Choose a pixel-to-meter homography from pitch lines.

Each pair of line families suggests a quadrilateral. That quadrilateral is
tried against the standard markings: a pair of constant-x lines (goal line,
18-yard line, halfway line) and a lateral span. The lateral span is the full
68 m touchline width, or the centered penalty box (40.32 m) or 6-yard box
(18.32 m) when those are the sides in view. A far touchline that has
collapsed to about a pixel is not a 68 m side; the penalty rectangle is
fit from the lines that are still separated. The hypothesis whose white
pixels land on those markings wins. A close second hypothesis is rejected
only when it changes distances between the same image points and those
points are not the same pixel quad. A mirror, a flipped axis, or a shift of
about a meter is the same pitch and is kept. Two labels for one quad, such
as the 16.5 m penalty depth and a 36 m or 47 m span, are one geometry; the
penalty depth is kept.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from football_ai.calibration.homography import dlt_homography, project_batch, project_points, solve_homography
from football_ai.calibration.lines import Line
from football_ai.calibration.pitch import (
    GOAL_AREA_DEPTH_M,
    GOAL_AREA_WIDTH_M,
    PENALTY_DEPTH_M,
    PENALTY_WIDTH_M,
    PitchModel,
)
from football_ai.config import CalibrationConfig


@dataclass(frozen=True)
class HomographyFit:
    """One shot or frame.

    ``homography`` is null when the fit cannot be used. An ``ambiguous`` fit
    still keeps the leading matrix so a shot can accept it when other frames
    agree on the same distances.
    """

    valid: bool
    homography: np.ndarray | None
    quality: float
    inlier_ratio: float
    median_error_m: float
    reason: str


def estimate_homography(
    lines: tuple[Line, ...] | list[Line],
    white_xy: np.ndarray,
    image_size: tuple[int, int],
    model: PitchModel,
    settings: CalibrationConfig,
) -> HomographyFit:
    """Fit pixels → meters. ``image_size`` is ``(width, height)``."""

    samples = np.asarray(white_xy, dtype=np.float64).reshape(-1, 2)
    if len(lines) < 4 or len(samples) < settings.min_inliers:
        return _invalid("no_lines", samples, model)
    families = _cluster_families(list(lines))
    if families is None:
        return _invalid("no_line_families", samples, model)
    width, height = image_size
    quads = _quads(families, width, height)
    if not quads:
        return _invalid("no_quad", samples, model)
    # The full touchline width is the usual broadcast quad. Keep it when it
    # already clears the gate, so a second label cannot turn a decided fit
    # into an ambiguous one. The penalty and 6-yard widths are tried only
    # when that span is rejected: a box whose far touchline has collapsed
    # never produces a 68 m side that passes.
    full_width = ((0.0, float(model.width_m)),)
    candidates = _label_quads(quads, model, settings, full_width)
    if not candidates:
        return _invalid("no_quad", samples, model)
    chosen = _select(candidates, samples, model, settings, image_size)
    if chosen.valid:
        return chosen
    boxes = _label_quads(quads, model, settings, _box_intervals(model.width_m))
    if not boxes:
        return chosen
    return _select(candidates + boxes, samples, model, settings, image_size)


def score_homography(
    homography: np.ndarray,
    white_xy: np.ndarray,
    model: PitchModel,
    settings: CalibrationConfig,
) -> tuple[float, float, int]:
    """Return ``(inlier_ratio, median_error_m, inlier_count)`` for one homography."""

    samples = np.asarray(white_xy, dtype=np.float64).reshape(-1, 2)
    if len(samples) == 0:
        return 0.0, float("inf"), 0
    distances = model.distances(project_points(homography, samples))
    finite = np.isfinite(distances)
    if not np.any(finite):
        return 0.0, float("inf"), 0
    inliers = int(np.sum(finite & (distances <= settings.line_tolerance_m)))
    ratio = inliers / int(finite.sum())
    median = float(np.median(distances[finite]))
    return ratio, median, inliers


def _invalid(reason: str, samples: np.ndarray, model: PitchModel) -> HomographyFit:
    del samples, model
    return HomographyFit(
        valid=False,
        homography=None,
        quality=0.0,
        inlier_ratio=0.0,
        median_error_m=float("inf"),
        reason=reason,
    )


# Two image lines meet when |sin| of their angle is at least this. About 3°.
# Nearly parallel lines are still one vanishing-point family; they are just
# not used as a quad corner.
_MIN_CORNER_SINE = 0.05
# A Hough line joins a vanishing point when it passes within this angle of it.
# Parallel pitch lines in a broadcast view often differ by much more than this
# in image angle; the shared vanishing point is what groups them.
_VANISHING_TOLERANCE_DEG = 8.0


@dataclass(frozen=True)
class _VanishingFamily:
    vx: float
    vy: float
    members: tuple[Line, ...]


def _cluster_families(lines: list[Line]) -> tuple[list[Line], list[Line]] | None:
    """Split lines into the two pitch directions by their vanishing points.

    A 12° bucket around one seed angle drops the other end of a perspective
    view: the goal line and the 18-yard line can differ by more than that
    while still meeting at one vanishing point. Lines that pass near the same
    point are one family even when their image angles diverge.
    """

    proposals = _vanishing_proposals(lines)
    proposals.sort(
        key=lambda item: (len(item.members), sum(line.length for line in item.members)),
        reverse=True,
    )
    for first in proposals:
        if len(first.members) < 2:
            continue
        used = {id(line) for line in first.members}
        best_rest: list[Line] | None = None
        for second in proposals:
            if _same_vanishing(first, second):
                continue
            rest = [line for line in second.members if id(line) not in used]
            if len(rest) < 2:
                continue
            if best_rest is None or len(rest) > len(best_rest):
                best_rest = rest
        if best_rest is not None:
            return list(first.members), best_rest
    return None


def _vanishing_proposals(lines: list[Line]) -> list[_VanishingFamily]:
    seeds = sorted(lines, key=lambda line: line.length, reverse=True)[:14]
    found: list[_VanishingFamily] = []
    for left, right in combinations(seeds, 2):
        point = _vanishing_point(left, right)
        if point is None:
            continue
        members = tuple(line for line in lines if _passes_near(point, line))
        if len(members) >= 2:
            found.append(_VanishingFamily(point[0], point[1], members))
    return found


def _vanishing_point(first: Line, second: Line) -> tuple[float, float] | None:
    point = _intersect(first, second, min_abs_sine=1e-4)
    if point is not None and np.isfinite(point[0]) and np.isfinite(point[1]):
        return point
    direction = np.array([-np.sin(first.theta), np.cos(first.theta)], dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        return None
    direction /= norm
    return float(direction[0] * 1.0e6), float(direction[1] * 1.0e6)


def _passes_near(point: tuple[float, float], line: Line) -> bool:
    """True when the infinite line aims at ``point`` within the angle tolerance.

    Distance is measured from the segment midpoint, not from the origin. A
    corner where one touchline meets the goal line is then supported by those
    two lines only, and the other parallel markings stay with their own
    vanishing point.
    """

    direction = np.array([-np.sin(line.theta), np.cos(line.theta)], dtype=np.float64)
    normal = np.array([np.cos(line.theta), np.sin(line.theta)], dtype=np.float64)
    midpoint = np.array([(line.x1 + line.x2) * 0.5, (line.y1 + line.y2) * 0.5], dtype=np.float64)
    offset = np.array(point, dtype=np.float64) - midpoint
    perpendicular = abs(float(np.dot(offset, normal)))
    along = abs(float(np.dot(offset, direction)))
    if along < 1.0:
        return perpendicular <= 2.0
    return perpendicular <= along * np.tan(np.deg2rad(_VANISHING_TOLERANCE_DEG))


def _same_vanishing(first: _VanishingFamily, second: _VanishingFamily) -> bool:
    first_vector = np.array([first.vx, first.vy], dtype=np.float64)
    second_vector = np.array([second.vx, second.vy], dtype=np.float64)
    first_norm = float(np.linalg.norm(first_vector))
    second_norm = float(np.linalg.norm(second_vector))
    if first_norm < 1.0 or second_norm < 1.0:
        return False
    cosine = abs(float(np.dot(first_vector, second_vector) / (first_norm * second_norm)))
    return cosine > np.cos(np.deg2rad(25.0))


def _select(
    candidates: list[tuple[np.ndarray, np.ndarray, float]],
    samples: np.ndarray,
    model: PitchModel,
    settings: CalibrationConfig,
    image_size: tuple[int, int],
) -> HomographyFit:
    """Score labeled quads and keep one homography, or a reasoned rejection."""

    homographies = np.stack([item[0] for item in candidates])
    quads = np.stack([item[1] for item in candidates])
    spans = np.array([item[2] for item in candidates], dtype=np.float64)
    ratios = np.zeros(len(candidates), dtype=np.float64)
    medians = np.full(len(candidates), np.inf, dtype=np.float64)
    inlier_counts = np.zeros(len(candidates), dtype=np.int32)
    chunk = 48
    for start in range(0, len(candidates), chunk):
        stop = min(start + chunk, len(candidates))
        distances = model.distances(project_batch(homographies[start:stop], samples))
        finite = np.isfinite(distances)
        inlier = finite & (distances <= settings.line_tolerance_m)
        counts = finite.sum(axis=1)
        hits = inlier.sum(axis=1)
        inlier_counts[start:stop] = hits
        good_rows = counts > 0
        local = np.zeros(stop - start, dtype=np.float64)
        local[good_rows] = hits[good_rows] / counts[good_rows]
        ratios[start:stop] = local
        for offset in np.flatnonzero(good_rows):
            medians[start + int(offset)] = float(np.median(distances[int(offset), finite[int(offset)]]))
    keep = (
        (ratios >= settings.quality_threshold)
        & (medians <= settings.max_median_error_m)
        & (inlier_counts >= settings.min_inliers)
    )
    if not np.any(keep):
        best = int(np.argmax(ratios))
        return HomographyFit(
            valid=False,
            homography=None,
            quality=float(ratios[best]),
            inlier_ratio=float(ratios[best]),
            median_error_m=float(medians[best]) if np.isfinite(medians[best]) else float("inf"),
            reason="below_quality_threshold",
        )
    order = np.argsort(-ratios)
    ranked = [int(index) for index in order if keep[index]]
    best_index = _choose_quad_label(
        ranked[0],
        ranked,
        homographies,
        ratios,
        medians,
        inlier_counts,
        quads,
        spans,
        settings,
    )
    if _has_conflicting_scale(
        best_index,
        ranked,
        homographies,
        ratios,
        medians,
        image_size,
        settings,
        quads,
    ):
        return HomographyFit(
            valid=False,
            homography=homographies[best_index],
            quality=float(ratios[best_index]),
            inlier_ratio=float(ratios[best_index]),
            median_error_m=float(medians[best_index]),
            reason="ambiguous",
        )
    search = homographies[best_index]
    search_ratio = float(ratios[best_index])
    search_median = float(medians[best_index])
    homography, quality, median = _refine_if_better(
        search,
        samples,
        model,
        settings,
        search_ratio,
        search_median,
    )
    return HomographyFit(
        valid=True,
        homography=homography,
        quality=quality,
        inlier_ratio=quality,
        median_error_m=median,
        reason="ok",
    )


def _quads(
    families: tuple[list[Line], list[Line]],
    width: int,
    height: int,
) -> list[np.ndarray]:
    """Pixel quads whose far edge has not collapsed to a vanishing point."""

    found: list[np.ndarray] = []
    min_area = 0.04 * float(width * height)
    for family_y, family_x in (families, (families[1], families[0])):
        lines_y = _longest(family_y, 6)
        lines_x = _longest(family_x, 6)
        for line_y0, line_y1 in combinations(lines_y, 2):
            for line_x0, line_x1 in combinations(lines_x, 2):
                # The lower image line is the near side and the left image
                # line is the smaller x. A pure flip is the same pitch.
                near, far = _vertical_order(line_y0, line_y1)
                left, right = _horizontal_order(line_x0, line_x1)
                corners = _quad(near, far, left, right, width, height, min_area)
                if corners is None:
                    continue
                found.append(
                    np.array(
                        [
                            corners["near_left"],
                            corners["near_right"],
                            corners["far_right"],
                            corners["far_left"],
                        ],
                        dtype=np.float64,
                    )
                )
    return found


def _label_quads(
    quads: list[np.ndarray],
    model: PitchModel,
    settings: CalibrationConfig,
    intervals: tuple[tuple[float, float], ...],
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Map each quad onto constant-x marks and one lateral (pitch-y) span."""

    marks = model.transverse_marks_m
    spans = [(left, right) for left, right in combinations(marks, 2) if right - left >= settings.min_transverse_span_m]
    if not spans or not intervals:
        return []
    found: list[tuple[np.ndarray, np.ndarray, float]] = []
    for ordered in quads:
        for x_left, x_right in spans:
            for y_near, y_far in intervals:
                dst = np.array(
                    [
                        [x_left, y_near],
                        [x_right, y_near],
                        [x_right, y_far],
                        [x_left, y_far],
                    ],
                    dtype=np.float64,
                )
                try:
                    homography = dlt_homography(ordered, dst)
                except (np.linalg.LinAlgError, ValueError):
                    continue
                if not np.isfinite(homography).all():
                    continue
                found.append((homography, ordered, float(x_right - x_left)))
    return found


def _box_intervals(width_m: float) -> tuple[tuple[float, float], ...]:
    """Centered penalty-area and 6-yard widths. The full touchline span is separate.

    A penalty camera sees the box sides (40.32 m) or the 6-yard sides (18.32 m)
    instead of both touchlines. The near image line is the smaller pitch ``y``.
    """

    width = float(width_m)
    intervals: list[tuple[float, float]] = []
    for box_width in (PENALTY_WIDTH_M, GOAL_AREA_WIDTH_M):
        if width <= box_width + 1e-6:
            continue
        inset = (width - box_width) / 2.0
        intervals.append((inset, inset + box_width))
    return tuple(intervals)


def _midpoint(line: Line) -> tuple[float, float]:
    return (0.5 * (line.x1 + line.x2), 0.5 * (line.y1 + line.y2))


def _vertical_order(first: Line, second: Line) -> tuple[Line, Line]:
    """Return ``(near, far)`` with near lower in the image (larger pixel y)."""

    if _midpoint(first)[1] >= _midpoint(second)[1]:
        return first, second
    return second, first


def _horizontal_order(first: Line, second: Line) -> tuple[Line, Line]:
    """Return ``(left, right)`` in image pixels."""

    if _midpoint(first)[0] <= _midpoint(second)[0]:
        return first, second
    return second, first


def _longest(lines: list[Line], limit: int) -> list[Line]:
    return sorted(lines, key=lambda line: line.length, reverse=True)[:limit]


def _quad(
    line_y0: Line,
    line_y1: Line,
    line_x0: Line,
    line_x1: Line,
    width: int,
    height: int,
    min_area: float,
) -> dict[str, np.ndarray] | None:
    y0_x0 = _intersect(line_y0, line_x0)
    y0_x1 = _intersect(line_y0, line_x1)
    y1_x1 = _intersect(line_y1, line_x1)
    y1_x0 = _intersect(line_y1, line_x0)
    if any(point is None for point in (y0_x0, y0_x1, y1_x1, y1_x0)):
        return None
    points = (y0_x0, y0_x1, y1_x1, y1_x0)
    assert points[0] is not None and points[1] is not None and points[2] is not None and points[3] is not None
    if any(not _inside(point, width, height) for point in points):
        return None
    polygon = np.array(points, dtype=np.float64)
    if abs(_shoelace(polygon)) < min_area or _self_intersects(polygon):
        return None
    if _collapsed_quad(polygon):
        return None
    return {
        "src": polygon,
        "near_left": points[0],
        "near_right": points[1],
        "far_right": points[2],
        "far_left": points[3],
    }


def _intersect(
    first: Line,
    second: Line,
    min_abs_sine: float = _MIN_CORNER_SINE,
) -> tuple[float, float] | None:
    """Intersection of two infinite lines.

    ``min_abs_sine`` is ``|sin|`` of the angle between them. Quad corners use
    a small gate so a perspective pair can meet. A pair that is still too
    shallow lands far outside the frame and is dropped by :func:`_inside`.
    """

    c1, s1 = np.cos(first.theta), np.sin(first.theta)
    c2, s2 = np.cos(second.theta), np.sin(second.theta)
    det = c1 * s2 - s1 * c2
    if abs(det) < min_abs_sine:
        return None
    x_coord = (first.rho * s2 - s1 * second.rho) / det
    y_coord = (c1 * second.rho - first.rho * c2) / det
    if not np.isfinite(x_coord) or not np.isfinite(y_coord):
        return None
    return float(x_coord), float(y_coord)


def _inside(point: tuple[float, float], width: int, height: int) -> bool:
    """Keep corners that sit just outside a cropped broadcast frame."""

    x_coord, y_coord = point
    return -0.5 * width <= x_coord <= 1.5 * width and -0.5 * height <= y_coord <= 1.5 * height


# A far edge of about one pixel is the two sidelines meeting, not a pitch line.
# Mapping that point onto 68 m is a triangle, whatever its shoelace area.
_MIN_QUAD_SIDE_PX = 2.0
_MIN_QUAD_SIDE_FRACTION = 0.01


def _collapsed_quad(polygon: np.ndarray) -> bool:
    sides = np.linalg.norm(np.roll(polygon, -1, axis=0) - polygon, axis=1)
    shortest = float(np.min(sides))
    longest = float(np.max(sides))
    if shortest < _MIN_QUAD_SIDE_PX:
        return True
    return longest > 0.0 and shortest < _MIN_QUAD_SIDE_FRACTION * longest


def _shoelace(polygon: np.ndarray) -> float:
    rolled = np.roll(polygon, -1, axis=0)
    return float(np.sum(polygon[:, 0] * rolled[:, 1] - rolled[:, 0] * polygon[:, 1]) / 2.0)


def _self_intersects(polygon: np.ndarray) -> bool:
    return _segments_cross(polygon[0], polygon[1], polygon[2], polygon[3]) or _segments_cross(
        polygon[1], polygon[2], polygon[3], polygon[0]
    )


def _segments_cross(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    def side(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    return side(a, b, c) * side(a, b, d) < 0.0 and side(c, d, a) * side(c, d, b) < 0.0


# A rival is a second pitch size only when its median error is still in this
# class. An inlier ratio can stay high while the error is many times worse,
# because the 0.8 m gate counts a point that merely lands near some marking.
_MEDIAN_RIVAL_SLACK_M = 0.25
# Distances may differ by about a meter of paint, or by this fraction, and
# still be the same physical pitch. A half-pitch span is far outside either.
_SCALE_FACTOR_TOLERANCE = 0.10


def _has_conflicting_scale(
    best_index: int,
    ranked: list[int],
    homographies: np.ndarray,
    ratios: np.ndarray,
    medians: np.ndarray,
    image_size: tuple[int, int],
    settings: CalibrationConfig,
    quads: np.ndarray | None = None,
) -> bool:
    """True when a close second score implies a different meter scale.

    A mirror, a flipped axis, or a shift of about a meter keeps every distance
    and is not a conflict. The same four pixel corners labeled with another
    X span (16.5 m, 36 m, 47 m) are one quad, not a second pitch. A rival
    whose corners are a different quadrilateral still conflicts when the
    distance ratio is about 2.
    """

    best_ratio = float(ratios[best_index])
    best_median = float(medians[best_index])
    for index in ranked:
        if index == best_index:
            continue
        # Rows are best-score first. A rival scored below the chosen label by
        # at least the margin, and so is every row after it.
        if best_ratio - float(ratios[index]) >= settings.ambiguity_margin:
            break
        if not _median_is_competitive(best_median, float(medians[index])):
            continue
        if quads is not None and _same_pixel_quad(quads[best_index], quads[index]):
            continue
        if _scale_disagrees(
            homographies[best_index],
            homographies[index],
            image_size,
            settings,
        ):
            return True
    return False


# Goal line to the 18-yard line, and the 6-yard box. A longer span of the
# same two image lines (penalty-to-halfway is 36 m, halfway to the far
# goal-area line is 47 m) is the same quad with the wrong label.
_PREFERRED_SPAN_M = (PENALTY_DEPTH_M, GOAL_AREA_DEPTH_M)


def _choose_quad_label(
    best_index: int,
    ranked: list[int],
    homographies: np.ndarray,
    ratios: np.ndarray,
    medians: np.ndarray,
    inliers: np.ndarray,
    quads: np.ndarray,
    spans: np.ndarray,
    settings: CalibrationConfig,
) -> int:
    """Pick one label when several spans share the leader's pixel quad.

    More inliers win, then the higher score, then the lower median. A tie
    prefers the 16.5 m penalty depth or the 6-yard depth over a 36 m or 47 m
    span of the same corners, and only then a lower edge on the near
    touchline. A 40.32 m box that explains more paint than a 68 m label of
    the same corners is kept.
    """

    best_ratio = float(ratios[best_index])
    group = [best_index]
    for index in ranked:
        if index == best_index:
            continue
        if best_ratio - float(ratios[index]) >= settings.ambiguity_margin:
            break
        if _same_pixel_quad(quads[best_index], quads[index]):
            group.append(index)

    def key(index: int) -> tuple[int, float, float, int, int]:
        median = float(medians[index])
        median_key = -median if np.isfinite(median) else -1.0e9
        span = float(spans[index])
        preferred = 1 if any(abs(span - mark) <= 0.3 for mark in _PREFERRED_SPAN_M) else 0
        touchline = 1 if _lower_edge_is_near_touchline(homographies[index], quads[index]) else 0
        return (int(inliers[index]), float(ratios[index]), median_key, preferred, touchline)

    return max(group, key=key)


def _lower_edge_is_near_touchline(homography: np.ndarray, quad: np.ndarray) -> bool:
    """True when the two lower image corners lie on ``y = 0`` and differ in ``x``."""

    lower = quad[np.argsort(quad[:, 1])[-2:]]
    meters = project_points(homography, lower)
    if not np.isfinite(meters).all():
        return False
    separation_x = abs(float(meters[0, 0] - meters[1, 0]))
    separation_y = abs(float(meters[0, 1] - meters[1, 1]))
    near_y = abs(float(meters[:, 1].mean()))
    return separation_y <= 1.0 and separation_x >= 5.0 and near_y <= 1.0


def _same_pixel_quad(first: np.ndarray, second: np.ndarray) -> bool:
    """True when both rows are the same four corners, in any order.

    Swapping which edge is the near line rotates the correspondence. It does
    not make a second quadrilateral.
    """

    if first.shape != (4, 2) or second.shape != (4, 2):
        return False
    longest = float(np.max(np.linalg.norm(np.roll(first, -1, axis=0) - first, axis=1)))
    tolerance = max(4.0, 0.02 * longest)
    remaining = np.array(second, dtype=np.float64, copy=True)
    for point in first:
        distances = np.linalg.norm(remaining - point, axis=1)
        nearest = int(np.argmin(distances))
        if float(distances[nearest]) > tolerance:
            return False
        remaining = np.delete(remaining, nearest, axis=0)
    return True


def _median_is_competitive(best_median: float, other_median: float) -> bool:
    if not np.isfinite(best_median) or not np.isfinite(other_median):
        return False
    limit = max(best_median + _MEDIAN_RIVAL_SLACK_M, best_median * 3.0)
    return other_median <= limit


def same_pitch_scale(
    first: np.ndarray,
    second: np.ndarray,
    image_size: tuple[int, int],
    settings: CalibrationConfig,
) -> bool:
    """True when both matrices give the same distances to an interior grid.

    The grid stays inside the frame, so a reflection or a one-meter shift
    agrees and a half-pitch versus full-pitch mapping does not. A rival that
    does not project the grid is not treated as agreement.
    """

    measured = _measured_scale(first, second, image_size)
    if measured is None:
        return False
    factor, absolute = measured
    if absolute <= settings.same_solution_tol_m:
        return True
    return abs(factor - 1.0) <= _SCALE_FACTOR_TOLERANCE


def _scale_disagrees(
    first: np.ndarray,
    second: np.ndarray,
    image_size: tuple[int, int],
    settings: CalibrationConfig,
) -> bool:
    """True only when the two matrices imply different meter distances.

    A rival that blows up on the comparison grid is not evidence of a second
    pitch size. That used to reject a 5 cm fit whenever the runner-up was
    unstable at the winner's quad corners.
    """

    measured = _measured_scale(first, second, image_size)
    if measured is None:
        return False
    factor, absolute = measured
    if absolute <= settings.same_solution_tol_m:
        return False
    return abs(factor - 1.0) > _SCALE_FACTOR_TOLERANCE


def _measured_scale(
    first: np.ndarray,
    second: np.ndarray,
    image_size: tuple[int, int],
) -> tuple[float, float] | None:
    width, height = image_size
    if width < 2 or height < 2:
        return None
    xs = np.linspace(width * 0.2, width * 0.8, 5)
    ys = np.linspace(height * 0.2, height * 0.8, 5)
    grid = np.array([(x_coord, y_coord) for y_coord in ys for x_coord in xs], dtype=np.float64)
    first_meters = project_points(first, grid)
    second_meters = project_points(second, grid)
    finite = np.isfinite(first_meters).all(axis=1) & np.isfinite(second_meters).all(axis=1)
    finite &= np.linalg.norm(first_meters, axis=1) < 400.0
    finite &= np.linalg.norm(second_meters, axis=1) < 400.0
    kept = np.flatnonzero(finite)
    if kept.size < 6:
        return None
    first_pairs = _pair_distances(first_meters[kept])
    second_pairs = _pair_distances(second_meters[kept])
    long = first_pairs >= 8.0
    if int(long.sum()) < 8:
        long = first_pairs >= 2.0
    if not np.any(long):
        return None
    factor = float(np.median(second_pairs[long] / np.maximum(first_pairs[long], 1e-6)))
    absolute = float(np.median(np.abs(first_pairs[long] - second_pairs[long])))
    if not np.isfinite(factor) or not np.isfinite(absolute):
        return None
    return factor, absolute


def _pair_distances(points: np.ndarray) -> np.ndarray:
    deltas = points[:, None, :] - points[None, :, :]
    matrix = np.linalg.norm(deltas, axis=2)
    return matrix[np.triu_indices(len(points), k=1)]


def _refine_if_better(
    homography: np.ndarray,
    samples: np.ndarray,
    model: PitchModel,
    settings: CalibrationConfig,
    ratio: float,
    median: float,
) -> tuple[np.ndarray, float, float]:
    """Re-fit inliers. OpenCV's findHomography is used when it is installed.

    The search result is kept when the refinement does not land closer to the
    markings. Thick raster lines must not drag an exact four-point fit off.
    """

    distances = model.distances(project_points(homography, samples))
    inliers = np.isfinite(distances) & (distances <= settings.line_tolerance_m)
    if int(inliers.sum()) < 8:
        return homography, ratio, median
    meters = project_points(homography, samples[inliers])
    snapped = _snap(meters, model)
    finite = np.isfinite(snapped).all(axis=1)
    if int(finite.sum()) < 8:
        return homography, ratio, median
    try:
        refined = solve_homography(samples[inliers][finite], snapped[finite])
    except (np.linalg.LinAlgError, ValueError):
        return homography, ratio, median
    if not np.isfinite(refined).all():
        return homography, ratio, median
    refined_ratio, refined_median, _inliers = score_homography(refined, samples, model, settings)
    if refined_ratio + 1e-6 < ratio or refined_median > median + 0.05:
        return homography, ratio, median
    return refined, refined_ratio, refined_median


def _snap(points: np.ndarray, model: PitchModel) -> np.ndarray:
    if not model.segments:
        return points
    starts = np.array([segment.start for segment in model.segments], dtype=np.float64)
    ends = np.array([segment.end for segment in model.segments], dtype=np.float64)
    delta = ends - starts
    length_sq = np.sum(delta * delta, axis=1)
    offset = points[:, None, :] - starts[None, :, :]
    scale = np.clip(np.sum(offset * delta, axis=2) / np.maximum(length_sq, 1e-12), 0.0, 1.0)
    closest = starts[None, :, :] + scale[:, :, None] * delta
    dist = np.linalg.norm(points[:, None, :] - closest, axis=2)
    if model.circle_center is not None and model.circle_radius_m is not None:
        center = np.array(model.circle_center, dtype=np.float64)
        radial = points - center
        norm = np.linalg.norm(radial, axis=1)
        safe = np.maximum(norm, 1e-9)
        circle_point = center + radial * (model.circle_radius_m / safe)[:, None]
        circle_dist = np.abs(norm - model.circle_radius_m)
        use_circle = circle_dist < dist.min(axis=1)
        choice = np.argmin(dist, axis=1)
        snapped = closest[np.arange(len(points)), choice]
        snapped[use_circle] = circle_point[use_circle]
        return snapped
    choice = np.argmin(dist, axis=1)
    return closest[np.arange(len(points)), choice]
