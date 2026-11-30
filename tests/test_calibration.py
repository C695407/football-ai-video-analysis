"""Homography, shot cuts, and null positions when the pitch is not visible."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from football_ai.calibration.fit import (
    HomographyFit,
    _choose_quad_label,
    _has_conflicting_scale,
    estimate_homography,
    same_pitch_scale,
)
from football_ai.calibration.homography import (
    EXACT_LENGTH_TOLERANCE_M,
    RASTER_LENGTH_TOLERANCE_M,
    dlt_homography,
    project_points,
    solve_homography,
)
from football_ai.calibration.lines import Line, LineEvidence, detect_lines, line_from_endpoints
from football_ai.calibration.pitch import PENALTY_WIDTH_M, pitch_model
from football_ai.calibration.stage import CalibrateStage, _choose_shot_fit
from football_ai.config import CalibrationConfig, RunConfig, apply_cli_overrides
from football_ai.detection.types import VideoFrame
from football_ai.io import jsonl_writer, prepare_run_dir, read_json, read_jsonl
from football_ai.jersey.ocr import NoOpOCRBackend
from football_ai.jersey.stage import JerseyOCRStage
from football_ai.metrics.stage import MetricsStage
from football_ai.pipeline import PlaceholderStage, RunContext, StageOutcome, execute_run
from football_ai.schemas import STATUS_NOT_IMPLEMENTED, STATUS_SUCCEEDED, AnalysisWindow
from football_ai.tracking.stage import TrackStage
from football_ai.video.probe import VideoMetadata
from tests.conftest import ffprobe_document, install_ffprobe_json

# Mild broadcast trapezoid. Near touchline is the lower edge (larger pixel y).
_CORNERS_PX = np.array([[80.0, 320.0], [560.0, 320.0], [470.0, 40.0], [170.0, 40.0]], dtype=np.float64)
_CORNERS_M = np.array([[0.0, 0.0], [105.0, 0.0], [105.0, 68.0], [0.0, 68.0]], dtype=np.float64)
# A wider, less skewed view so the NumPy Hough families stay separable.
_RASTER_PX = np.array([[40.0, 340.0], [600.0, 340.0], [560.0, 30.0], [80.0, 30.0]], dtype=np.float64)


def _settings(**overrides: object) -> CalibrationConfig:
    return replace(CalibrationConfig(), max_frames_per_shot=1, **overrides)


def _context(tmp_path: Path, config: RunConfig) -> RunContext:
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video")
    paths = prepare_run_dir(tmp_path / "run")
    metadata = VideoMetadata(
        path=video,
        format_name="mp4",
        duration_sec=10.0,
        width=640,
        height=360,
        fps=25.0,
        frame_count=250,
        frame_count_estimated=False,
        video_codec="h264",
        audio_codec=None,
        has_audio=False,
        file_size_bytes=1000,
    )
    return RunContext(
        config=config,
        metadata=metadata,
        paths=paths,
        window=AnalysisWindow(0.0, None, 0.0, metadata.duration_sec),
        run_id="calibrate-unit",
    )


def _paint(image: np.ndarray, start: np.ndarray, end: np.ndarray, radius: int = 2) -> None:
    steps = max(int(np.linalg.norm(end - start)), 1)
    height, width = image.shape[:2]
    for scale in np.linspace(0.0, 1.0, max(steps, 2)):
        x_coord, y_coord = start * (1.0 - scale) + end * scale
        xi = int(round(float(x_coord)))
        yi = int(round(float(y_coord)))
        image[
            max(0, yi - radius) : min(height, yi + radius + 1),
            max(0, xi - radius) : min(width, xi + radius + 1),
        ] = (255, 255, 255)


def render_pitch(corners_px: np.ndarray, *, extend_halfway: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Draw a 105 m x 68 m pitch. Returns BGR image and pixels-to-meters homography."""

    homography = dlt_homography(corners_px, _CORNERS_M)
    inverse = dlt_homography(_CORNERS_M, corners_px)
    model = pitch_model(105.0, 68.0)
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    image[:] = (40, 140, 50)
    for segment in model.segments:
        start = project_points(inverse, np.array([segment.start], dtype=np.float64))[0]
        end = project_points(inverse, np.array([segment.end], dtype=np.float64))[0]
        if extend_halfway and segment.name == "halfway":
            direction = end - start
            direction = direction / np.linalg.norm(direction)
            start = start - direction * 28.0
            end = end + direction * 28.0
        _paint(image, start, end, 2)
    angles = np.linspace(0.0, 2.0 * np.pi, 200, endpoint=False)
    circle = np.stack([52.5 + 9.15 * np.cos(angles), 34.0 + 9.15 * np.sin(angles)], axis=1)
    pixels = project_points(inverse, circle)
    for index in range(len(pixels)):
        _paint(image, pixels[index], pixels[(index + 1) % len(pixels)], 1)
    return image, homography


def _white_and_lines(inverse: np.ndarray) -> tuple[list, np.ndarray]:
    model = pitch_model(105.0, 68.0)
    lines = []
    samples: list[np.ndarray] = []
    for segment in model.segments:
        start_m = np.array(segment.start, dtype=np.float64)
        end_m = np.array(segment.end, dtype=np.float64)
        start = project_points(inverse, start_m.reshape(1, 2))[0]
        end = project_points(inverse, end_m.reshape(1, 2))[0]
        line = line_from_endpoints(float(start[0]), float(start[1]), float(end[0]), float(end[1]))
        assert line is not None
        lines.append(line)
        for scale in np.linspace(0.0, 1.0, 24):
            meters = start_m * (1.0 - scale) + end_m * scale
            samples.append(project_points(inverse, meters.reshape(1, 2))[0])
    angles = np.linspace(0.0, 2.0 * np.pi, 80, endpoint=False)
    circle = np.stack([52.5 + 9.15 * np.cos(angles), 34.0 + 9.15 * np.sin(angles)], axis=1)
    samples.extend(project_points(inverse, circle))
    return lines, np.asarray(samples, dtype=np.float64)


def _row(frame: int, shot: int, box: tuple[float, float, float, float], *, cls: str = "player") -> dict:
    return {
        "frame_idx": frame,
        "timestamp_sec": frame / 25.0,
        "shot_id": shot,
        "tracks": [
            {
                "track_id": 1,
                "entity_id": 1,
                "class_name": cls,
                "team_id": 0,
                "bbox_xyxy": list(box),
                "confidence": 0.9,
                "jersey_number": None,
                "player_key": "E1",
            }
        ],
    }


def _box_at(foot_xy: tuple[float, float]) -> tuple[float, float, float, float]:
    x_coord, y_coord = foot_xy
    return (x_coord - 8.0, y_coord - 40.0, x_coord + 8.0, y_coord)


def _frames(images: dict[int, np.ndarray]):
    def factory(context, indexes):
        del context
        return [VideoFrame(index=index, timestamp_sec=index / 25.0, image=images[index]) for index in indexes]

    return factory


def test_exact_correspondences_recover_pitch_length_and_width():
    homography = dlt_homography(_CORNERS_PX, _CORNERS_M)
    projected = project_points(homography, _CORNERS_PX)
    assert np.allclose(projected, _CORNERS_M, atol=EXACT_LENGTH_TOLERANCE_M)
    length = float(np.linalg.norm(projected[1] - projected[0]))
    width = float(np.linalg.norm(projected[3] - projected[0]))
    assert length == pytest.approx(105.0, abs=EXACT_LENGTH_TOLERANCE_M)
    assert width == pytest.approx(68.0, abs=EXACT_LENGTH_TOLERANCE_M)


def test_known_line_endpoints_project_the_touchline_to_105_meters():
    inverse = dlt_homography(_CORNERS_M, _CORNERS_PX)
    lines, white = _white_and_lines(inverse)
    fit = estimate_homography(lines, white, (640, 360), pitch_model(105.0, 68.0), CalibrationConfig())
    assert fit.valid is True
    assert fit.reason == "ok"
    assert fit.homography is not None
    ends = project_points(fit.homography, _CORNERS_PX[:2])
    length = float(np.linalg.norm(ends[1] - ends[0]))
    side = project_points(fit.homography, _CORNERS_PX[[0, 3]])
    width = float(np.linalg.norm(side[1] - side[0]))
    assert length == pytest.approx(105.0, abs=EXACT_LENGTH_TOLERANCE_M)
    assert width == pytest.approx(68.0, abs=EXACT_LENGTH_TOLERANCE_M)


def _compose(transform: np.ndarray, homography: np.ndarray) -> np.ndarray:
    composed = transform @ homography
    return composed / composed[2, 2]


def test_mirror_and_small_shift_are_not_a_different_pitch_scale():
    """A penalty-area fit must survive a mirror, a flip, or a one-meter shift.

    This is the start-60 failure: quality about 0.80 and a few centimeters of
    error, discarded because a near-equivalent rival fell inside the 0.08
    margin. A doubled scale is a real conflict. A 43 m error never gets that far.
    """

    inverse = dlt_homography(_CORNERS_M, _CORNERS_PX)
    lines, white = _white_and_lines(inverse)
    settings = CalibrationConfig()
    fit = estimate_homography(lines, white, (640, 360), pitch_model(105.0, 68.0), settings)
    assert fit.valid is True, fit.reason
    assert fit.homography is not None
    assert fit.median_error_m < 0.25
    base = fit.homography
    mirror_x = _compose(np.array([[-1.0, 0.0, 105.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), base)
    mirror_y = _compose(np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 68.0], [0.0, 0.0, 1.0]]), base)
    shift = _compose(np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), base)
    doubled = _compose(np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]]), base)
    assert same_pitch_scale(base, mirror_x, (640, 360), settings)
    assert same_pitch_scale(base, mirror_y, (640, 360), settings)
    assert same_pitch_scale(base, shift, (640, 360), settings)
    assert same_pitch_scale(base, doubled, (640, 360), settings) is False

    stacked = np.stack([base, mirror_x, doubled])
    ratios = np.array([0.80, 0.75, 0.74])
    medians = np.array([0.045, 0.050, 0.060])
    assert (
        _has_conflicting_scale(0, [0, 1], stacked, ratios, medians, (640, 360), settings) is False
    )
    assert _has_conflicting_scale(0, [0, 2], stacked, ratios, medians, (640, 360), settings) is True
    weak_median = np.array([0.045, 0.050, 1.20])
    weak_ratio = np.array([0.80, 0.75, 0.74])
    assert (
        _has_conflicting_scale(0, [0, 2], stacked, weak_ratio, weak_median, (640, 360), settings)
        is False
    )
    # A rival that blows up inside the frame is not a second pitch size.
    unstable = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1e-4, -0.018]])
    unstable_stack = np.stack([base, unstable])
    assert (
        _has_conflicting_scale(
            0,
            [0, 1],
            unstable_stack,
            np.array([0.80, 0.76]),
            np.array([0.045, 0.080]),
            (640, 360),
            settings,
        )
        is False
    )

    scrambled = np.column_stack(
        [np.linspace(0.0, 639.0, 80), np.linspace(20.0, 340.0, 80)]
    )
    poor = estimate_homography(lines, scrambled, (640, 360), pitch_model(105.0, 68.0), settings)
    assert poor.valid is False
    assert poor.reason == "below_quality_threshold"
    assert poor.homography is None


_FAR_PENALTY_PX = np.array([[70.0, 340.0], [590.0, 300.0], [500.0, 36.0], [120.0, 48.0]], dtype=np.float64)
_FAR_PENALTY_M = np.array([[88.5, 0.0], [105.0, 0.0], [105.0, 68.0], [88.5, 68.0]], dtype=np.float64)


# Far corners a pixel apart: the broadcast quad whose 36 m label measured
# scale factor 2.18 against the 16.5 m penalty depth.
_COLLAPSED_PENALTY_PX = np.array(
    [[433.4, 1061.3], [1306.5, 1015.5], [280.4, 759.7], [279.7, 759.6]],
    dtype=np.float64,
)


def _span_homography(corners: np.ndarray, x_left: float, x_right: float) -> np.ndarray:
    destination = np.array(
        [[x_left, 0.0], [x_right, 0.0], [x_right, 68.0], [x_left, 68.0]],
        dtype=np.float64,
    )
    return dlt_homography(corners, destination)


def test_same_pixel_quad_keeps_the_sixteen_point_five_meter_label():
    """One penalty quad labeled 16.5 m, 36 m, and 47 m is not two pitches.

    These are the start-60 keeper scores: quality about 0.80 and 0.75, medians
    of a few centimeters, and the same four corners. The 36 m span is 2.18
    times the penalty depth, so the scale test still disagrees. The frame
    keeps the 16.5 m label instead of returning ``ambiguous``.
    """

    settings = CalibrationConfig()
    corners = _COLLAPSED_PENALTY_PX
    homographies = np.stack(
        [
            _span_homography(corners, 88.5, 105.0),
            _span_homography(corners, 16.5, 52.5),
            _span_homography(corners, 52.5, 99.5),
        ]
    )
    quads = np.stack([corners, corners, corners])
    ratios = np.array([0.796748, 0.753388, 0.746600])
    medians = np.array([0.045084, 0.027017, 0.050900])
    inliers = np.array([588, 556, 550])
    spans = np.array([16.5, 36.0, 47.0])
    image_size = (1920, 1080)
    assert same_pitch_scale(homographies[0], homographies[1], image_size, settings) is False
    chosen = _choose_quad_label(
        0, [0, 1, 2], homographies, ratios, medians, inliers, quads, spans, settings
    )
    assert chosen == 0
    assert spans[chosen] == pytest.approx(16.5)
    assert (
        _has_conflicting_scale(chosen, [0, 1, 2], homographies, ratios, medians, image_size, settings, quads)
        is False
    )
    shifted = corners + np.array([80.0, -40.0])
    different = np.stack([corners, shifted])
    assert (
        _has_conflicting_scale(
            0,
            [0, 1],
            homographies[:2],
            ratios[:2],
            medians[:2],
            image_size,
            settings,
            different,
        )
        is True
    )


def _far_penalty_lines_and_white() -> tuple[list, np.ndarray]:
    inverse = dlt_homography(_FAR_PENALTY_M, _FAR_PENALTY_PX)

    def endpoint(meters: tuple[float, float]) -> np.ndarray:
        return project_points(inverse, np.array(meters, dtype=np.float64).reshape(1, 2))[0]

    def samples(start: tuple[float, float], end: tuple[float, float], count: int) -> list[np.ndarray]:
        points = []
        for scale in np.linspace(0.0, 1.0, count):
            meters = np.array(start) * (1.0 - scale) + np.array(end) * scale
            points.append(project_points(inverse, meters.reshape(1, 2))[0])
        return points

    edges = (
        ((88.5, 0.0), (105.0, 0.0)),
        ((105.0, 0.0), (105.0, 68.0)),
        ((88.5, 68.0), (105.0, 68.0)),
        ((88.5, 0.0), (88.5, 68.0)),
    )
    lines = []
    white: list[np.ndarray] = []
    for (start, end), count in zip(edges, (90, 70, 70, 70), strict=True):
        first = endpoint(start)
        second = endpoint(end)
        line = line_from_endpoints(float(first[0]), float(first[1]), float(second[0]), float(second[1]))
        assert line is not None
        lines.append(line)
        white.extend(samples(start, end, count))
    near = (68.0 - 18.32) / 2.0
    far = (68.0 + 18.32) / 2.0
    white.extend(samples((99.5, near), (99.5, far), 24))
    white.extend(samples((94.0, 18.0), (94.0, 50.0), 55))
    return lines, np.asarray(white, dtype=np.float64)


def test_penalty_area_quad_accepts_the_sixteen_meter_depth():
    """A fitted penalty quad stays valid when 36 m and 47 m labels also score."""

    lines, white = _far_penalty_lines_and_white()
    fit = estimate_homography(lines, white, (640, 360), pitch_model(105.0, 68.0), CalibrationConfig())
    assert fit.valid is True, fit.reason
    assert fit.reason == "ok"
    assert fit.homography is not None
    assert fit.quality >= 0.65
    ends = project_points(fit.homography, _FAR_PENALTY_PX[:2])
    length = float(np.linalg.norm(ends[1] - ends[0]))
    assert length == pytest.approx(16.5, abs=0.05)


def test_collapsed_far_edge_is_not_a_quad():
    """A far edge of about one pixel is a vanishing point, not a 68 m side."""

    corners = (
        (80.0, 340.0),
        (560.0, 340.0),
        (321.0, 80.0),
        (320.0, 80.0),
    )
    lines = []
    white: list[np.ndarray] = []
    for start, end in zip(corners, corners[1:] + corners[:1], strict=True):
        line = line_from_endpoints(start[0], start[1], end[0], end[1])
        assert line is not None
        lines.append(line)
        for scale in np.linspace(0.0, 1.0, 20):
            white.append(np.array(start) * (1.0 - scale) + np.array(end) * scale)
    fit = estimate_homography(
        lines,
        np.asarray(white, dtype=np.float64),
        (640, 360),
        pitch_model(105.0, 68.0),
        CalibrationConfig(),
    )
    assert fit.valid is False
    assert fit.reason == "no_quad"
    assert fit.homography is None


def test_high_error_samples_stay_below_the_quality_threshold():
    """The start-120 class stays null: below the quality gate, with multi-meter error.

    The reject itself is unchanged (``quality_threshold`` 0.55, homography null).
    The exact median is not stable across machines: one run is above 5 m and a
    Windows run of the same fixture is about 3 m, both well past the 1.5 m
    acceptance gate. Lock the class, not a single median cutoff.
    """

    inverse = dlt_homography(_CORNERS_M, _CORNERS_PX)
    lines, _white = _white_and_lines(inverse)
    scrambled = np.array([[index * 5.0, float((index * 17) % 300)] for index in range(120)], dtype=np.float64)
    poor = estimate_homography(lines, scrambled, (640, 360), pitch_model(105.0, 68.0), CalibrationConfig())
    assert poor.valid is False
    assert poor.reason == "below_quality_threshold"
    assert poor.quality < 0.4
    assert poor.median_error_m > 1.5
    assert poor.homography is None
    assert CalibrationConfig().quality_threshold == 0.55


def _penalty_box_correspondence() -> tuple[np.ndarray, np.ndarray]:
    """16.5 m by 40.32 m box, near side along the bottom of the frame."""

    near = (68.0 - PENALTY_WIDTH_M) / 2.0
    far = near + PENALTY_WIDTH_M
    meters = np.array(
        [[0.0, near], [16.5, near], [16.5, far], [0.0, far]],
        dtype=np.float64,
    )
    pixels = np.array(
        [[80.0, 310.0], [560.0, 290.0], [450.0, 70.0], [160.0, 85.0]],
        dtype=np.float64,
    )
    return meters, pixels


def _lines_from_segments(inverse: np.ndarray, names: set[str]) -> tuple[dict[str, Line], np.ndarray]:
    model = pitch_model(105.0, 68.0)
    lines: dict[str, Line] = {}
    samples: list[np.ndarray] = []
    for segment in model.segments:
        if segment.name not in names:
            continue
        start_m = np.array(segment.start, dtype=np.float64)
        end_m = np.array(segment.end, dtype=np.float64)
        meters = np.stack(
            [start_m * (1.0 - scale) + end_m * scale for scale in np.linspace(0.0, 1.0, 36)],
            axis=0,
        )
        pixels = project_points(inverse, meters)
        line = line_from_endpoints(
            float(pixels[0, 0]),
            float(pixels[0, 1]),
            float(pixels[-1, 0]),
            float(pixels[-1, 1]),
        )
        assert line is not None
        lines[segment.name] = line
        samples.append(pixels[::2])
    return lines, np.vstack(samples)


def test_penalty_width_calibrates_when_the_far_touchline_collapses():
    """A penalty camera whose far touchline falls into the vanishing point.

    The box sides are 40.32 m apart. Labeling them as the full 68 m width
    leaves the 6-yard paint off the model, so the frame used to stay under
    0.55. The homography has to recover the 16.5 m depth and the penalty
    width from lines that are still separated, not from a ~1 px far edge.
    """

    _meters, pixels = _penalty_box_correspondence()
    inverse = dlt_homography(_meters, pixels)
    names = {
        "goal_left",
        "penalty_left_front",
        "penalty_left_near",
        "penalty_left_far",
        "goal_area_left_front",
        "goal_area_left_near",
        "goal_area_left_far",
    }
    named, white = _lines_from_segments(inverse, names)
    lines = list(named.values())
    # Far touchline through the vanishing point of the goal line and the
    # 18-yard line. The two corners are a fraction of a pixel apart.
    goal = named["goal_left"]
    eighteen = named["penalty_left_front"]
    vanish_x = goal.rho * np.sin(eighteen.theta) - np.sin(goal.theta) * eighteen.rho
    vanish_y = np.cos(goal.theta) * eighteen.rho - goal.rho * np.cos(eighteen.theta)
    det = np.cos(goal.theta) * np.sin(eighteen.theta) - np.sin(goal.theta) * np.cos(eighteen.theta)
    vanish = np.array([vanish_x / det, vanish_y / det], dtype=np.float64)
    along_goal = np.array([-np.sin(goal.theta), np.cos(goal.theta)])
    along_eighteen = np.array([-np.sin(eighteen.theta), np.cos(eighteen.theta)])
    collapsed_a = vanish + along_goal * 0.35
    collapsed_b = vanish + along_eighteen * 0.35
    edge = collapsed_b - collapsed_a
    edge = edge / np.linalg.norm(edge)
    far = line_from_endpoints(
        float((collapsed_a - edge * 180.0)[0]),
        float((collapsed_a - edge * 180.0)[1]),
        float((collapsed_b + edge * 180.0)[0]),
        float((collapsed_b + edge * 180.0)[1]),
    )
    assert far is not None
    assert float(np.linalg.norm(collapsed_b - collapsed_a)) < 1.0
    lines.append(far)
    fit = estimate_homography(lines, white, (640, 360), pitch_model(105.0, 68.0), CalibrationConfig())
    assert fit.valid is True, fit.reason
    assert fit.reason == "ok"
    assert fit.homography is not None
    assert fit.quality >= 0.55
    assert fit.median_error_m <= 1.5
    near_y = (68.0 - PENALTY_WIDTH_M) / 2.0
    probes = project_points(
        inverse,
        np.array([[0.0, 34.0], [16.5, 34.0], [8.0, near_y], [8.0, near_y + PENALTY_WIDTH_M]], dtype=np.float64),
    )
    recovered = project_points(fit.homography, probes)
    depth = float(np.linalg.norm(recovered[1] - recovered[0]))
    width = float(np.linalg.norm(recovered[3] - recovered[2]))
    assert depth == pytest.approx(16.5, abs=0.05)
    assert width == pytest.approx(PENALTY_WIDTH_M, abs=0.05)
    # Eight pixels in the middle of the box are a few meters, not a 68 m side.
    step = np.vstack([probes[0], probes[0] + np.array([8.0, 0.0])])
    moved = project_points(fit.homography, step)
    assert float(np.linalg.norm(moved[1] - moved[0])) < 5.0


def test_subpixel_far_edge_is_still_not_a_quad():
    """The rejected start-60 quad: far corners 0.7 px apart are not a 68 m side."""

    corners = _COLLAPSED_PENALTY_PX
    lines = []
    white: list[np.ndarray] = []
    long_sides = ((0, 1), (1, 2), (3, 0))
    for start, end in long_sides:
        line = line_from_endpoints(
            float(corners[start, 0]),
            float(corners[start, 1]),
            float(corners[end, 0]),
            float(corners[end, 1]),
        )
        assert line is not None
        lines.append(line)
        for scale in np.linspace(0.0, 1.0, 24):
            white.append(corners[start] * (1.0 - scale) + corners[end] * scale)
    edge = corners[3] - corners[2]
    assert float(np.linalg.norm(edge)) < 1.0
    direction = edge / np.linalg.norm(edge)
    far_start = corners[2] - direction * 400.0
    far_end = corners[3] + direction * 400.0
    far = line_from_endpoints(float(far_start[0]), float(far_start[1]), float(far_end[0]), float(far_end[1]))
    assert far is not None
    assert far.length > 100.0
    lines.append(far)
    fit = estimate_homography(
        lines,
        np.asarray(white, dtype=np.float64),
        (1920, 1080),
        pitch_model(105.0, 68.0),
        CalibrationConfig(),
    )
    assert fit.valid is False
    assert fit.reason == "no_quad"
    assert fit.homography is None


def test_shot_accepts_frames_that_only_lost_to_a_mirror():
    """Several frames of one shot can each be marked ambiguous and still agree."""

    inverse = dlt_homography(_CORNERS_M, _CORNERS_PX)
    lines, white = _white_and_lines(inverse)
    settings = CalibrationConfig()
    fit = estimate_homography(lines, white, (640, 360), pitch_model(105.0, 68.0), settings)
    assert fit.homography is not None
    mirror = _compose(
        np.array([[-1.0, 0.0, 105.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        fit.homography,
    )
    doubled = _compose(np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]]), fit.homography)
    ambiguous = [
        HomographyFit(False, fit.homography, 0.80, 0.80, 0.045, "ambiguous"),
        HomographyFit(False, mirror, 0.77, 0.77, 0.060, "ambiguous"),
    ]
    chosen = _choose_shot_fit(ambiguous, (640, 360), settings)
    assert chosen is not None
    assert chosen.valid is True
    assert chosen.reason == "ok"
    assert chosen.median_error_m == pytest.approx(0.045)

    conflict = [
        HomographyFit(False, fit.homography, 0.80, 0.80, 0.045, "ambiguous"),
        HomographyFit(False, doubled, 0.78, 0.78, 0.080, "ambiguous"),
    ]
    rejected = _choose_shot_fit(conflict, (640, 360), settings)
    assert rejected is not None
    assert rejected.valid is False
    assert rejected.reason == "ambiguous"

    poor = [HomographyFit(False, None, 0.348, 0.348, 43.01, "below_quality_threshold")]
    kept_out = _choose_shot_fit(poor, (640, 360), settings)
    assert kept_out is not None
    assert kept_out.valid is False
    assert kept_out.reason == "below_quality_threshold"
    # Windows start-120 after collapsed quads were dropped: quality about 0.24,
    # median several meters. Still not a calibration.
    start_120 = [HomographyFit(False, None, 0.23871, 0.23871, 5.37625, "below_quality_threshold")]
    still_out = _choose_shot_fit(start_120, (1920, 1080), settings)
    assert still_out is not None
    assert still_out.valid is False
    assert still_out.reason == "below_quality_threshold"
    assert still_out.homography is None


def test_right_end_lines_still_meet_the_touchline():
    """The side whose raw rho is negative must not be mirrored off the frame.

    On some platforms that side is the longer transverse family. Its pairs
    used to miss the 0.2 sine gate or land far outside the image, so the
    exact trapezoid returned ``no_quad``.
    """

    inverse = dlt_homography(_CORNERS_M, _CORNERS_PX)
    lines, white = _white_and_lines(inverse)
    kept = []
    kept_white: list[np.ndarray] = []
    model = pitch_model(105.0, 68.0)
    for line, segment in zip(lines, model.segments, strict=True):
        transverse = abs(np.degrees(line.theta) - 90.0) > 1.0
        right_end = line.theta > np.pi / 2.0
        if not transverse or right_end:
            kept.append(line)
            start = np.array(segment.start, dtype=np.float64)
            end = np.array(segment.end, dtype=np.float64)
            for scale in np.linspace(0.0, 1.0, 24):
                meters = start * (1.0 - scale) + end * scale
                kept_white.append(project_points(inverse, meters.reshape(1, 2))[0])
    fit = estimate_homography(kept, np.asarray(kept_white), (640, 360), model, CalibrationConfig())
    assert fit.valid is True, fit.reason
    assert fit.homography is not None
    ends = project_points(fit.homography, _CORNERS_PX[:2])
    length = float(np.linalg.norm(ends[1] - ends[0]))
    assert length == pytest.approx(105.0, abs=EXACT_LENGTH_TOLERANCE_M)


def test_penalty_area_perspective_lines_form_a_quad():
    """Goal line, 6-yard line, and 18-yard line share a vanishing point.

    Their image angles span more than the old 12° family bucket, which is the
    view that returned ``no_quad`` / ``no_line_families`` on a penalty-area
    broadcast. The 18-yard depth must come back as about 16.5 m.
    """

    penalty_meters = np.array([[0.0, 0.0], [22.0, 0.0], [22.0, 68.0], [0.0, 68.0]], dtype=np.float64)
    penalty_pixels = np.array([[70.0, 340.0], [590.0, 300.0], [500.0, 36.0], [120.0, 48.0]], dtype=np.float64)
    inverse = dlt_homography(penalty_meters, penalty_pixels)
    model = pitch_model(105.0, 68.0)
    lines = []
    samples: list[np.ndarray] = []
    transverse: list[float] = []
    for segment in model.segments:
        start_m = np.array(segment.start, dtype=np.float64)
        end_m = np.array(segment.end, dtype=np.float64)
        start = project_points(inverse, start_m.reshape(1, 2))[0]
        end = project_points(inverse, end_m.reshape(1, 2))[0]
        if max(start[0], end[0]) < -40 or min(start[0], end[0]) > 680:
            continue
        if max(start[1], end[1]) < -40 or min(start[1], end[1]) > 400:
            continue
        line = line_from_endpoints(float(start[0]), float(start[1]), float(end[0]), float(end[1]))
        assert line is not None
        lines.append(line)
        if abs(start_m[0] - end_m[0]) < 1e-6:
            transverse.append(float(np.degrees(line.theta)))
        for scale in np.linspace(0.0, 1.0, 24):
            meters = start_m * (1.0 - scale) + end_m * scale
            samples.append(project_points(inverse, meters.reshape(1, 2))[0])
    assert max(transverse) - min(transverse) > 12.0
    fit = estimate_homography(lines, np.asarray(samples), (640, 360), model, CalibrationConfig())
    assert fit.valid is True, fit.reason
    assert fit.homography is not None
    goal = project_points(inverse, np.array([[0.0, 34.0]], dtype=np.float64))
    eighteen = project_points(inverse, np.array([[16.5, 34.0]], dtype=np.float64))
    recovered = project_points(fit.homography, np.vstack([goal, eighteen]))
    depth = float(np.linalg.norm(recovered[1] - recovered[0]))
    assert depth == pytest.approx(16.5, abs=EXACT_LENGTH_TOLERANCE_M)


def test_rendered_penalty_area_recovers_the_eighteen_yard_line():
    """A drawn penalty box must yield a homography, not ``no_quad``.

    The 18-yard line is shorter than the touchlines, and its image angle is
    not within 12° of the goal line. Both used to be dropped before a quad
    could be built.
    """

    region_m = np.array([[0.0, 0.0], [22.0, 0.0], [22.0, 68.0], [0.0, 68.0]], dtype=np.float64)
    region_px = np.array([[70.0, 340.0], [590.0, 300.0], [500.0, 36.0], [120.0, 48.0]], dtype=np.float64)
    inverse = dlt_homography(region_m, region_px)
    model = pitch_model(105.0, 68.0)
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    image[:] = (40, 140, 50)
    for segment in model.segments:
        start = project_points(inverse, np.array([segment.start], dtype=np.float64))[0]
        end = project_points(inverse, np.array([segment.end], dtype=np.float64))[0]
        if max(start[0], end[0]) < -20 or min(start[0], end[0]) > 660:
            continue
        if max(start[1], end[1]) < -20 or min(start[1], end[1]) > 380:
            continue
        _paint(image, start, end, 2)
    evidence = detect_lines(image, CalibrationConfig())
    assert evidence is not None
    transverse = [line for line in evidence.lines if abs(np.degrees(line.theta) - 90.0) > 20.0]
    assert len(transverse) >= 2
    fit = estimate_homography(
        evidence.lines,
        evidence.white_xy,
        (640, 360),
        model,
        CalibrationConfig(),
    )
    assert fit.valid is True, fit.reason
    assert fit.homography is not None
    goal = project_points(inverse, np.array([[0.0, 34.0]], dtype=np.float64))
    eighteen = project_points(inverse, np.array([[16.5, 34.0]], dtype=np.float64))
    recovered = project_points(fit.homography, np.vstack([goal, eighteen]))
    depth = float(np.linalg.norm(recovered[1] - recovered[0]))
    assert depth == pytest.approx(16.5, abs=RASTER_LENGTH_TOLERANCE_M)


def test_rendered_pitch_length_stays_inside_the_raster_tolerance():
    image, _homography = render_pitch(_RASTER_PX, extend_halfway=True)
    evidence = detect_lines(image, CalibrationConfig())
    assert evidence is not None
    assert len(evidence.lines) >= 4
    fit = estimate_homography(
        evidence.lines,
        evidence.white_xy,
        (640, 360),
        pitch_model(105.0, 68.0),
        CalibrationConfig(),
    )
    assert fit.valid is True, fit.reason
    assert fit.homography is not None
    ends = project_points(fit.homography, _RASTER_PX[:2])
    length = float(np.linalg.norm(ends[1] - ends[0]))
    assert length == pytest.approx(105.0, abs=RASTER_LENGTH_TOLERANCE_M)


def test_solve_homography_uses_opencv_when_a_module_is_injected():
    class _Cv2:
        RANSAC = 8
        calls = 0

        def findHomography(self, src, dst, method, reproj_threshold=None):
            del method, reproj_threshold
            self.calls += 1
            return dlt_homography(src, dst), None

    module = _Cv2()
    solved = solve_homography(_CORNERS_PX, _CORNERS_M, cv2_module=module)
    assert module.calls == 1
    assert np.allclose(project_points(solved, _CORNERS_PX), _CORNERS_M, atol=EXACT_LENGTH_TOLERANCE_M)


def test_closeup_without_lines_stays_null(tmp_path: Path):
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    image[:] = (30, 40, 20)
    config = replace(RunConfig(), calibration=_settings())
    context = _context(tmp_path, config)
    with jsonl_writer(context.paths.tracks) as write:
        write(_row(0, 0, _box_at((320.0, 200.0))))
    outcome = CalibrateStage(frame_source_factory=_frames({0: image})).run(context)
    assert outcome.status == STATUS_SUCCEEDED
    saved = read_jsonl(context.paths.tracks)
    assert saved[0]["tracks"][0]["pitch_x_m"] is None
    assert saved[0]["tracks"][0]["pitch_y_m"] is None
    assert saved[0]["tracks"][0]["player_key"] == "E1"
    document = read_json(context.paths.calibration)
    assert document["distance_unit"] == "m"
    assert document["shots"][0]["valid"] is False
    assert document["shots"][0]["homography"] is None
    assert outcome.metrics["points_projected"] == 0
    assert outcome.metrics["points_left_null"] == 1
    assert outcome.metrics["shots_with_valid_homography"] == 0


def test_shot_cut_invalidates_the_homography_and_drops_the_jump(tmp_path: Path):
    pitch, _homography = render_pitch(_RASTER_PX, extend_halfway=True)
    closeup = np.zeros_like(pitch)
    closeup[:] = (20, 30, 25)
    inverse = dlt_homography(_CORNERS_M, _RASTER_PX)
    stay = project_points(inverse, np.array([[20.0, 34.0]]))[0]
    jumped = project_points(inverse, np.array([[95.0, 34.0]]))[0]
    images = {0: pitch, 1: pitch, 2: closeup, 3: closeup}
    config = replace(RunConfig(), calibration=_settings())
    context = _context(tmp_path, config)
    feet = {
        0: (float(stay[0]), float(stay[1])),
        1: (float(stay[0]), float(stay[1])),
        2: (float(jumped[0]), float(jumped[1])),
        3: (float(jumped[0]), float(jumped[1])),
    }
    with jsonl_writer(context.paths.tracks) as write:
        for frame, shot in ((0, 0), (1, 0), (2, 1), (3, 1)):
            write(_row(frame, shot, _box_at(feet[frame])))
    outcome = CalibrateStage(frame_source_factory=_frames(images)).run(context)
    assert outcome.status == STATUS_SUCCEEDED
    document = read_json(context.paths.calibration)
    assert [shot["shot_id"] for shot in document["shots"]] == [0, 1]
    assert document["shots"][0]["valid"] is True
    assert document["shots"][0]["homography"] is not None
    assert document["shots"][1]["valid"] is False
    assert document["shots"][1]["homography"] is None
    saved = read_jsonl(context.paths.tracks)
    assert saved[0]["tracks"][0]["pitch_x_m"] == pytest.approx(20.0, abs=RASTER_LENGTH_TOLERANCE_M)
    assert saved[1]["tracks"][0]["pitch_y_m"] is not None
    assert saved[2]["tracks"][0]["pitch_x_m"] is None
    assert saved[2]["tracks"][0]["pitch_y_m"] is None
    assert saved[3]["tracks"][0]["pitch_x_m"] is None
    metrics = MetricsStage().run(context)
    summary = read_json(context.paths.metrics_summary)
    assert summary["distance_unit"] == "m"
    assert summary["speed_unit"] == "m/s"
    # Two calibrated samples at the same meter point. The pixel jump on the
    # next shot is uncalibrated, so it is not 75 m of running.
    assert summary["players"][0]["distance_m"] == pytest.approx(0.0, abs=0.05)
    assert summary["players"][0]["sprint_count"] == 0


def test_missing_frames_leave_coordinates_null_instead_of_guessing(tmp_path: Path):
    config = replace(RunConfig(), calibration=_settings())
    context = _context(tmp_path, config)
    with jsonl_writer(context.paths.tracks) as write:
        write(_row(0, 0, _box_at((100.0, 80.0))))
        write(_row(1, 1, _box_at((400.0, 80.0))))
    outcome = CalibrateStage().run(context)
    assert outcome.status == STATUS_SUCCEEDED
    assert "null" in outcome.message
    saved = read_jsonl(context.paths.tracks)
    for row in saved:
        assert row["tracks"][0]["pitch_x_m"] is None
        assert row["tracks"][0]["pitch_y_m"] is None
    document = read_json(context.paths.calibration)
    assert [shot["homography"] for shot in document["shots"]] == [None, None]


def test_detect_track_calibrate_metrics_on_a_non_ascii_path(monkeypatch, tmp_path: Path):
    video = tmp_path / "中文比赛.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document(width=640, height=360, nb_frames="250"))
    image, inverse_ready = render_pitch(_RASTER_PX, extend_halfway=True)
    inverse = dlt_homography(_CORNERS_M, _RASTER_PX)
    del inverse_ready
    rows = []
    images: dict[int, np.ndarray] = {}
    for index in range(6):
        meters = np.array([[30.0 + index * 2.0, 34.0]], dtype=np.float64)
        foot = project_points(inverse, meters)[0]
        images[index] = image
        # Wide enough that a ~10 px step still overlaps the previous box.
        box = (float(foot[0]) - 24.0, float(foot[1]) - 60.0, float(foot[0]) + 24.0, float(foot[1]))
        rows.append(
            {
                "frame_idx": index,
                "timestamp_sec": index * 0.2,
                "detections": [
                    {
                        "bbox_xyxy": list(box),
                        "confidence": 0.95,
                        "class_id": 0,
                        "class_name": "player",
                    }
                ],
            }
        )

    class _FakeDetect:
        name = "detect"

        def is_enabled(self, config) -> bool:
            del config
            return True

        def run(self, context) -> StageOutcome:
            with jsonl_writer(context.paths.detections) as write:
                for row in rows:
                    write(row)
            return StageOutcome(STATUS_SUCCEEDED, "mocked detect", metrics={"frames_processed": 6})

    config = apply_cli_overrides(RunConfig(), video_path=str(video))
    config = replace(
        config,
        calibration=replace(config.calibration, max_frames_per_shot=1),
        jersey_ocr=replace(config.jersey_ocr, backend="noop"),
        tracking=replace(config.tracking, shot_cut_enabled=True),
    )
    output = tmp_path / "输出"
    manifest = execute_run(
        config,
        run_dir=output,
        run_id="phase5",
        stages=[
            _FakeDetect(),
            TrackStage(frame_source_factory=_frames(images)),
            JerseyOCRStage(backend=NoOpOCRBackend(), frame_source_factory=_frames(images)),
            CalibrateStage(frame_source_factory=_frames(images)),
            MetricsStage(),
            PlaceholderStage("report"),
        ],
    )
    assert [stage.status for stage in manifest.stages[:5]] == [STATUS_SUCCEEDED] * 5
    assert manifest.stages[5].status == STATUS_NOT_IMPLEMENTED
    assert manifest.video_path.endswith("中文比赛.mp4")
    assert str(output) in manifest.output_dir or output.name in manifest.output_dir
    calibration = read_json(output / "calibration.json")
    assert calibration["shots"][0]["valid"] is True
    assert calibration["distance_unit"] == "m"
    tracks = read_jsonl(output / "tracks.jsonl")
    player = tracks[0]["tracks"][0]
    assert player["pitch_x_m"] is not None and player["pitch_y_m"] is not None
    assert player["player_key"]
    summary = read_json(output / "metrics_summary.json")
    assert summary["distance_unit"] == "m"
    assert summary["speed_unit"] == "m/s"
    scored = summary["players"][0]
    assert scored["distance_m"] == pytest.approx(10.0, abs=RASTER_LENGTH_TOLERANCE_M)
    assert scored["max_speed_mps"] == pytest.approx(10.0, abs=2.0)
    assert scored["sprint_count"] == 1
    assert scored["distance_m"] != scored["track_id"]
    heatmaps = read_json(output / "heatmaps" / "index.json")
    assert heatmaps["plane"] == "pitch_meters"
    assert heatmaps["distance_unit"] == "m"
    overview = output / "heatmaps" / "overview.png"
    assert overview.read_bytes().startswith(b"\x89PNG")
    on_disk = read_json(output / "run_manifest.json")
    assert on_disk["artifacts"]["calibration"] == "calibration.json"
    assert on_disk["artifacts"]["heatmaps"] == "heatmaps/index.json"
    calibrate_metrics = on_disk["stages"][3]["metrics"]
    assert calibrate_metrics["shots_with_valid_homography"] == 1
    assert calibrate_metrics["points_projected"] >= 6
    assert "elapsed_sec" in calibrate_metrics
    metrics_record = on_disk["stages"][4]["metrics"]
    assert metrics_record["players_scored"] == 1
    assert metrics_record["heatmaps_written"] >= 1
    assert metrics_record["total_calibrated_distance_samples"] >= 6


def test_mask_only_evidence_has_no_lines():
    image, _homography = render_pitch(_RASTER_PX, extend_halfway=True)
    evidence = detect_lines(image, CalibrationConfig(), include_lines=False)
    assert isinstance(evidence, LineEvidence)
    assert evidence.lines == ()
    assert evidence.white_count >= 80
