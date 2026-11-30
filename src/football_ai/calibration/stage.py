"""Calibrate stage: pixels to pitch meters, one homography per shot.

``tracks.jsonl`` keeps every field already written by tracking and jersey OCR.
Player, goalkeeper, and (when configured) ball boxes gain ``pitch_x_m`` and
``pitch_y_m``. Both are null when that frame has no valid homography. A new
``shot_id`` always starts a new fit; the previous matrix is not reused.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any

import numpy as np

from football_ai.calibration.annotate import ANNOTATED_CALIBRATION_NAME
from football_ai.calibration.fit import HomographyFit, estimate_homography, same_pitch_scale, score_homography
from football_ai.calibration.homography import project_points
from football_ai.calibration.lines import LineEvidence, detect_lines
from football_ai.calibration.pitch import PitchModel, pitch_model
from football_ai.config import CalibrationConfig, RunConfig
from football_ai.errors import CalibrationError, DetectionError
from football_ai.io import jsonl_writer, read_jsonl, write_json
from football_ai.pipeline import StageOutcome
from football_ai.schemas import STATUS_SUCCEEDED

FrameSourceFactory = Callable[[Any, Sequence[int]], Iterable[Any]]
WriterFactory = Callable[[Any], Any]

_PERSON_CLASSES = frozenset({"player", "goalkeeper"})


class CalibrateStage:
    """Estimate a per-shot homography and project foot points into meters.

    ``frame_source_factory`` lets tests supply frames without OpenCV. When
    frames cannot be read and no preview was requested, the stage still
    succeeds: every pitch coordinate stays null.
    """

    name = "calibrate"

    def __init__(
        self,
        *,
        frame_source_factory: FrameSourceFactory | None = None,
        annotated_writer_factory: WriterFactory | None = None,
    ) -> None:
        self._frame_source_factory = frame_source_factory
        self._annotated_writer_factory = annotated_writer_factory or build_annotated_writer

    def is_enabled(self, config: RunConfig) -> bool:
        return config.stages.is_enabled(self.name)

    def run(self, context: Any) -> StageOutcome:
        settings = context.config.calibration
        model = pitch_model(settings.pitch_length_m, settings.pitch_width_m)
        rows = load_track_rows(context.paths.tracks)
        if not rows:
            _write_calibration(context.paths.calibration, settings, model, [])
            return StageOutcome(
                status=STATUS_SUCCEEDED,
                message="Pitch calibration completed with no tracks. No homography was estimated.",
                metrics=_metrics(0, 0, 0, 0, 0, None),
            )

        degraded = False
        degrade_reason = ""
        runs = _shot_runs(rows)
        try:
            source = self._open_frames(context, [int(row["frame_idx"]) for row in rows])
            shot_records, homography_for_frame, images_seen = _fit_shots(runs, source, settings, model)
        except (DetectionError, OSError) as exc:
            if settings.save_annotated_video or self._frame_source_factory is not None:
                raise CalibrationError(
                    "Pitch calibration could not read video frames. "
                    "Line fitting and annotated_calibration.mp4 need those frames. "
                    f"{exc}"
                ) from exc
            degraded = True
            degrade_reason = str(exc).strip()
            shot_records, homography_for_frame, images_seen = _fit_shots(runs, None, settings, model)

        if settings.save_annotated_video and rows and images_seen == 0:
            detail = degrade_reason or "the frame source produced no images"
            raise CalibrationError(
                "calibration.save_annotated_video is true, but no video frames were read "
                f"({detail}). annotated_calibration.mp4 was not written."
            )

        projected, left_null = _apply_homographies(rows, homography_for_frame, settings, model)
        with jsonl_writer(context.paths.tracks) as write:
            for row in rows:
                write(row)
        _write_calibration(context.paths.calibration, settings, model, shot_records)

        annotated_name: str | None = None
        if settings.save_annotated_video and images_seen:
            self._write_preview(context, rows)
            annotated_name = ANNOTATED_CALIBRATION_NAME

        valid_shots = sum(1 for shot in shot_records if shot["valid"])
        metrics = _metrics(
            len(rows),
            len(shot_records),
            valid_shots,
            projected,
            left_null,
            annotated_name,
        )
        message = (
            "Pitch calibration completed: "
            f"{metrics['frames_evaluated']} frames, {metrics['shots_evaluated']} shots, "
            f"{metrics['shots_with_valid_homography']} with a valid homography, "
            f"{metrics['points_projected']} points projected, "
            f"{metrics['points_left_null']} left null."
        )
        if degraded:
            message += (
                " Video frames were not available, so every shot stayed uncalibrated "
                "and pitch coordinates are null."
            )
        elif annotated_name is not None:
            message += f" Annotated preview: {annotated_name}."
        return StageOutcome(status=STATUS_SUCCEEDED, message=message, metrics=metrics)

    def _open_frames(self, context: Any, frame_indexes: Sequence[int]) -> Iterable[Any]:
        factory = self._frame_source_factory or build_frame_source
        return factory(context, frame_indexes)

    def _write_preview(self, context: Any, rows: Sequence[dict[str, Any]]) -> None:
        by_index = {int(row["frame_idx"]): row for row in rows}
        writer = self._annotated_writer_factory(context)
        source = self._open_frames(context, [int(row["frame_idx"]) for row in rows])
        iterator = iter(source)
        try:
            for video_frame in iterator:
                row = by_index.get(getattr(video_frame, "index", None))
                if row is None:
                    continue
                writer.write(video_frame, row["tracks"])
        finally:
            _close_iterator(iterator)
            close = getattr(writer, "close", None)
            if callable(close):
                close()


def build_frame_source(context: Any, frame_indexes: Sequence[int]) -> Iterable[Any]:
    """Open the probed video with the same reader tracking uses."""

    from football_ai.tracking.stage import build_frame_source as open_tracked_frames

    return open_tracked_frames(context, frame_indexes)


def build_annotated_writer(context: Any) -> Any:
    """Create ``annotated_calibration.mp4`` inside the run directory."""

    from football_ai.calibration.annotate import Cv2CalibrationWriter

    stride = context.config.detection.frame_stride
    fps = context.metadata.fps / stride if stride else context.metadata.fps
    return Cv2CalibrationWriter(
        context.paths.root / ANNOTATED_CALIBRATION_NAME,
        fps=fps,
        width=context.metadata.width,
        height=context.metadata.height,
    )


def load_track_rows(path: Any) -> list[dict[str, Any]]:
    """Read ``tracks.jsonl`` and keep every key, including jersey fields."""

    try:
        rows = read_jsonl(path)
    except OSError as exc:
        raise CalibrationError(f"Could not read tracks from {path}. ({exc})") from exc
    except ValueError as exc:
        raise CalibrationError(str(exc)) from exc
    loaded: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict) or "tracks" not in row:
            raise CalibrationError(f"tracks.jsonl row is missing tracks: {row!r}.")
        if "frame_idx" not in row or "timestamp_sec" not in row or "shot_id" not in row:
            raise CalibrationError(f"tracks.jsonl row is missing frame, time, or shot_id: {row!r}.")
        if not isinstance(row["tracks"], list):
            raise CalibrationError("tracks.jsonl tracks must be a list.")
        loaded.append(row)
    return loaded


def _shot_runs(rows: Sequence[dict[str, Any]]) -> list[tuple[int, list[dict[str, Any]]]]:
    """Contiguous runs of ``shot_id``. A change always starts a new fit."""

    runs: list[tuple[int, list[dict[str, Any]]]] = []
    current_id: int | None = None
    current: list[dict[str, Any]] = []
    for row in rows:
        shot_id = int(row["shot_id"])
        if current_id is None or shot_id != current_id:
            if current:
                runs.append((int(current_id), current))
            current_id = shot_id
            current = [row]
        else:
            current.append(row)
    if current:
        runs.append((int(current_id), current))
    return runs


def _fit_shots(
    runs: Sequence[tuple[int, list[dict[str, Any]]]],
    source: Iterable[Any] | None,
    settings: CalibrationConfig,
    model: PitchModel,
) -> tuple[list[dict[str, Any]], dict[int, np.ndarray], int]:
    """Fit each shot from its own frames. The returned map never crosses a cut."""

    flat_rows = [row for _shot_id, shot_rows in runs for row in shot_rows]
    paired = list(_zip_rows(flat_rows, source))
    images_seen = sum(1 for _row, image in paired if image is not None)
    cursor = 0
    records: list[dict[str, Any]] = []
    homography_for_frame: dict[int, np.ndarray] = {}
    for shot_id, shot_rows in runs:
        shot_pairs = paired[cursor : cursor + len(shot_rows)]
        cursor += len(shot_rows)
        record, accepted = _fit_one_shot(shot_id, shot_pairs, settings, model)
        records.append(record)
        homography_for_frame.update(accepted)
    return records, homography_for_frame, images_seen


def _fit_one_shot(
    shot_id: int,
    pairs: Sequence[tuple[dict[str, Any], Any | None]],
    settings: CalibrationConfig,
    model: PitchModel,
) -> tuple[dict[str, Any], dict[int, np.ndarray]]:
    previews: list[LineEvidence | None] = []
    image_size: tuple[int, int] | None = None
    for _row, image in pairs:
        if image is None:
            previews.append(None)
            continue
        evidence = detect_lines(image, settings, include_lines=False)
        previews.append(evidence)
        if evidence is not None and image_size is None:
            array = np.asarray(image)
            if array.ndim >= 2:
                image_size = (int(array.shape[1]), int(array.shape[0]))

    candidate_slots = set(_even_slots(len(pairs), settings.max_frames_per_shot))
    attempts: list[HomographyFit] = []
    if image_size is not None:
        for slot in sorted(candidate_slots):
            evidence = previews[slot]
            image = pairs[slot][1]
            if evidence is None or image is None or evidence.white_count < settings.min_white_pixels:
                continue
            detailed = detect_lines(image, settings, include_lines=True)
            if detailed is None or len(detailed.lines) < 4:
                continue
            previews[slot] = detailed
            attempts.append(
                estimate_homography(detailed.lines, detailed.white_xy, image_size, model, settings)
            )

    best = _choose_shot_fit(attempts, image_size, settings)
    valid_frames: list[int] = []
    accepted: dict[int, np.ndarray] = {}
    if best is not None and best.valid and best.homography is not None:
        for slot, (_row, _image) in enumerate(pairs):
            evidence = previews[slot]
            if evidence is None or evidence.white_count < settings.min_white_pixels or len(evidence.white_xy) == 0:
                continue
            ratio, median, inliers = score_homography(best.homography, evidence.white_xy, model, settings)
            if (
                ratio >= settings.quality_threshold
                and median <= settings.max_median_error_m
                and inliers >= settings.min_inliers
            ):
                frame_idx = int(pairs[slot][0]["frame_idx"])
                valid_frames.append(frame_idx)
                accepted[frame_idx] = best.homography
    frame_indexes = [int(row["frame_idx"]) for row, _image in pairs]
    record = {
        "shot_id": shot_id,
        "valid": bool(valid_frames),
        "quality": None if best is None else round(float(best.quality), 6),
        "inlier_ratio": None if best is None else round(float(best.inlier_ratio), 6),
        "median_error_m": _finite_or_none(None if best is None else best.median_error_m),
        "reason": _shot_reason(image_size, best, valid_frames),
        "homography": _matrix(best.homography) if valid_frames and best is not None else None,
        "frame_start": frame_indexes[0] if frame_indexes else None,
        "frame_end": frame_indexes[-1] if frame_indexes else None,
        "frames_evaluated": len(pairs),
        "frames_valid": len(valid_frames),
        "valid_frame_idxs": valid_frames,
    }
    return record, accepted


def _choose_shot_fit(
    attempts: Sequence[HomographyFit],
    image_size: tuple[int, int] | None,
    settings: CalibrationConfig,
) -> HomographyFit | None:
    """Pick one homography for the shot.

    A frame that already passed is used as-is. Otherwise, when several frames
    each lost only to a near-equivalent rival but their winning matrices agree
    on distances, that shared calibration is accepted. One disagreeing frame
    does not outvote the rest. A high-error fit is never promoted.
    """

    if not attempts:
        return None
    valid = [fit for fit in attempts if fit.valid and fit.homography is not None]
    if valid:
        return max(valid, key=lambda fit: fit.quality)
    strong = [
        fit
        for fit in attempts
        if fit.homography is not None
        and fit.quality >= settings.quality_threshold
        and np.isfinite(fit.median_error_m)
        and fit.median_error_m <= settings.max_median_error_m
    ]
    if image_size is not None and len(strong) >= 2:
        chosen = max(strong, key=lambda fit: fit.quality)
        chosen_h = chosen.homography
        others = [fit for fit in strong if fit is not chosen and fit.homography is not None]
        agreeing = [
            fit
            for fit in others
            if chosen_h is not None
            and fit.homography is not None
            and same_pitch_scale(chosen_h, fit.homography, image_size, settings)
        ]
        # One frame can lose to a different-scale rival and still be ignored
        # when the other frames share a calibration.
        if agreeing:
            return HomographyFit(
                valid=True,
                homography=chosen.homography,
                quality=chosen.quality,
                inlier_ratio=chosen.inlier_ratio,
                median_error_m=chosen.median_error_m,
                reason="ok",
            )
    return max(attempts, key=lambda fit: fit.quality)


def _shot_reason(
    image_size: tuple[int, int] | None,
    best: HomographyFit | None,
    valid_frames: Sequence[int],
) -> str:
    if image_size is None:
        return "no_frames"
    if best is None:
        return "no_lines"
    if valid_frames:
        return "ok" if best.valid else best.reason
    if best.valid:
        return "frame_rejected"
    return best.reason


def _even_slots(count: int, limit: int) -> list[int]:
    if count <= 0 or limit <= 0:
        return []
    if count <= limit:
        return list(range(count))
    if limit == 1:
        return [0]
    return sorted({int(round(index * (count - 1) / (limit - 1))) for index in range(limit)})


def _matrix(homography: np.ndarray | None) -> list[list[float]] | None:
    if homography is None:
        return None
    return [[round(float(value), 8) for value in row] for row in homography]


def _finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    number = float(value)
    if not np.isfinite(number):
        return None
    return round(number, 6)


def _apply_homographies(
    rows: Sequence[dict[str, Any]],
    homography_for_frame: dict[int, np.ndarray],
    settings: CalibrationConfig,
    model: PitchModel,
) -> tuple[int, int]:
    classes = set(_PERSON_CLASSES)
    if settings.project_ball:
        classes.add("ball")
    projected = 0
    left_null = 0
    for row in rows:
        homography = homography_for_frame.get(int(row["frame_idx"]))
        for track in row["tracks"]:
            if track.get("class_name") not in classes:
                track["pitch_x_m"] = None
                track["pitch_y_m"] = None
                continue
            point = _project_foot(track.get("bbox_xyxy"), homography, settings, model)
            if point is None:
                track["pitch_x_m"] = None
                track["pitch_y_m"] = None
                left_null += 1
            else:
                track["pitch_x_m"] = point[0]
                track["pitch_y_m"] = point[1]
                projected += 1
    return projected, left_null


def _project_foot(
    bbox: Any,
    homography: np.ndarray | None,
    settings: CalibrationConfig,
    model: PitchModel,
) -> tuple[float, float] | None:
    if homography is None or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    foot = np.array([[(float(bbox[0]) + float(bbox[2])) / 2.0, float(bbox[3])]], dtype=np.float64)
    meters = project_points(homography, foot)[0]
    if not np.isfinite(meters).all():
        return None
    x_coord = float(meters[0])
    y_coord = float(meters[1])
    if (
        x_coord < -settings.max_outside_m
        or x_coord > model.length_m + settings.max_outside_m
        or y_coord < -settings.max_outside_m
        or y_coord > model.width_m + settings.max_outside_m
    ):
        return None
    return round(x_coord, 4), round(y_coord, 4)


def _write_calibration(
    path: Any,
    settings: CalibrationConfig,
    model: PitchModel,
    shots: Sequence[dict[str, Any]],
) -> None:
    write_json(
        path,
        {
            "schema_version": 1,
            "distance_unit": "m",
            "pitch_length_m": model.length_m,
            "pitch_width_m": model.width_m,
            "method": "classical_line_homography",
            "homography_maps": "image_pixels_to_pitch_meters",
            "quality_threshold": settings.quality_threshold,
            "axis": (
                "x runs along the pitch length. The image-left transverse line is the smaller x. "
                "y = 0 is the near touchline, the one lower in the frame. "
                "A new shot_id discards the previous homography."
            ),
            "shots": list(shots),
        },
    )


def _metrics(
    frames: int,
    shots: int,
    valid_shots: int,
    projected: int,
    left_null: int,
    annotated: str | None,
) -> dict[str, Any]:
    return {
        "frames_evaluated": frames,
        "shots_evaluated": shots,
        "shots_with_valid_homography": valid_shots,
        "points_projected": projected,
        "points_left_null": left_null,
        "annotated_video": annotated,
    }


def _zip_rows(
    rows: Sequence[dict[str, Any]],
    source: Iterable[Any] | None,
) -> Iterator[tuple[dict[str, Any], Any | None]]:
    if source is None:
        for row in rows:
            yield row, None
        return
    iterator = iter(source)
    pending = next(iterator, None)
    try:
        for row in rows:
            while pending is not None and int(pending.index) < int(row["frame_idx"]):
                pending = next(iterator, None)
            image = None
            if pending is not None and int(pending.index) == int(row["frame_idx"]):
                image = pending.image
                pending = next(iterator, None)
            yield row, image
    finally:
        _close_iterator(iterator)


def _close_iterator(iterator: Iterator[Any]) -> None:
    close = getattr(iterator, "close", None)
    if callable(close):
        close()
