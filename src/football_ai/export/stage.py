"""Export stage: write standard tracking files from a finished run.

``standard_tracks.jsonl`` has one analysis frame per line. Those timestamps
are the ``timestamp_sec`` values already stored in ``tracks.jsonl``. This
phase does not build a 10 FPS grid and does not copy a neighbor into a
missing time slot.

``player_id`` stays null until a club roster exists. A run-local ``player_key``
such as ``E33`` is not copied into ``player_id``. Unknown jersey numbers and
unknown jersey confidence stay null. A box that is already in ``tracks.jsonl``
is a detection even when its meter coordinates are null.
"""

from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

from football_ai.config import RunConfig
from football_ai.errors import ExportError
from football_ai.io import RunPaths, read_json, read_jsonl, write_json, write_jsonl
from football_ai.pipeline import StageOutcome
from football_ai.schemas import EXPORT_SCHEMA_VERSION, STATUS_SUCCEEDED

SAMPLING_METHOD = "actual_frames_only"
DETECTED_SOURCE = "detected"
BALL_CLASS = "ball"

STANDARD_TRACK_COLUMNS: tuple[str, ...] = (
    "run_id",
    "match_id",
    "frame_idx",
    "timestamp",
    "shot_id",
    "class_name",
    "player_id",
    "player_key",
    "entity_id",
    "track_id",
    "jersey_number",
    "x",
    "y",
    "is_detected",
    "source",
    "detection_confidence",
    "jersey_confidence",
    "confidence",
)

_INT_COLUMNS = frozenset({"frame_idx", "shot_id", "entity_id", "track_id", "jersey_number"})
_FLOAT_COLUMNS = frozenset(
    {"timestamp", "x", "y", "detection_confidence", "jersey_confidence", "confidence"}
)
_TEXT_COLUMNS = frozenset(
    {"run_id", "match_id", "class_name", "player_id", "player_key", "source"}
)

_REQUIRED = (
    ("tracks.jsonl", "tracks"),
    ("identities.json", "identities"),
    ("calibration.json", "calibration"),
    ("video_meta.json", "video_meta"),
)

_CONVERSION_FORMULA = "x = pitch_x_m - pitch_length_m/2; y = pitch_y_m - pitch_width_m/2"
_NULL_COORDINATE_RULE = (
    "If pitch_x_m or pitch_y_m is null, x and y are null. "
    "Null is not treated as 0 before subtracting."
)
_AXIS_X = (
    "Positive x points from the left goal line toward the right goal line, "
    "the same direction as pitch_x_m. It is not an attack direction."
)
_AXIS_Y = (
    "Positive y points from the near sideline toward the far sideline, "
    "the same direction as pitch_y_m. The axis is not flipped."
)


class ExportTracksStage:
    """Write the standard tracking files from artifacts already in the run."""

    name = "export_tracks"

    def is_enabled(self, config: RunConfig) -> bool:
        return config.stages.is_enabled(self.name)

    def run(self, context: Any) -> StageOutcome:
        try:
            frames, metadata = build_standard_tracks(
                context.paths.root,
                run_id=str(context.run_id),
                match_id=None,
                match_id_source="not_provided",
            )
            write_standard_tracks(context.paths.root, frames, metadata)
        except OSError as exc:
            raise ExportError(
                f"Could not write the standard tracking export in {context.paths.root}. ({exc})"
            ) from exc
        metrics = {
            "frames": metadata["frame_count"],
            "objects": metadata["object_count"],
            "sampling_rate": metadata["sampling_rate"],
            "sampling_method": metadata["sampling_method"],
            "video_fps": metadata["video_fps"],
            "observed_frame_step": metadata["observed_frame_step"],
            "match_id": metadata["match_id"],
            "standard_tracks": "standard_tracks.jsonl",
            "standard_tracks_meta": "standard_tracks_meta.json",
            "standard_tracks_csv": "standard_tracks.csv",
        }
        rate = "null" if metadata["sampling_rate"] is None else str(metadata["sampling_rate"])
        message = (
            "Standard tracking export completed: "
            f"{metadata['frame_count']} analysis frames, "
            f"{metadata['object_count']} objects, "
            f"sampling_rate {rate}, sampling_method {SAMPLING_METHOD}. "
            "Wrote standard_tracks.jsonl, standard_tracks_meta.json, and standard_tracks.csv. "
            "Timestamps are the frames in tracks.jsonl. This is not a 10 FPS resample."
        )
        return StageOutcome(status=STATUS_SUCCEEDED, message=message, metrics=metrics)


def write_standard_tracks(
    run_dir: str | Path,
    frames: Sequence[Mapping[str, Any]],
    metadata: Mapping[str, Any],
) -> tuple[Path, Path, Path]:
    """Write the three export files and leave every other run file untouched."""

    paths = RunPaths.for_root(Path(run_dir))
    write_jsonl(paths.standard_tracks, frames)
    write_json(paths.standard_tracks_meta, metadata)
    _write_csv(paths.standard_tracks_csv, _flatten(frames))
    return paths.standard_tracks, paths.standard_tracks_meta, paths.standard_tracks_csv


def build_standard_tracks(
    run_dir: str | Path,
    *,
    match_id: str | None = None,
    match_id_source: str | None = None,
    run_id: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read one finished run directory and return frames plus metadata.

    ``players_summary.csv`` is not read. Empty CSV cells are not numbers.
    ``detection.frame_stride`` is not read. The sampling rate is the reciprocal
    of the median positive ``timestamp_sec`` gap in ``tracks.jsonl``.
    """

    root = Path(run_dir)
    paths = RunPaths.for_root(root)
    _require_inputs(root, paths)
    tracks = _read_tracks(paths.tracks)
    identities = _read_identities(paths.identities)
    calibration = _read_object(paths.calibration, "calibration.json")
    video_meta = _read_object(paths.video_meta, "video_meta.json")
    manifest = _read_optional_object(paths.run_manifest, "run_manifest.json")

    resolved_run_id = _first_text(
        run_id,
        None if manifest is None else manifest.get("run_id"),
    )
    if resolved_run_id is None:
        raise ExportError(
            "run_id is missing from the caller and from run_manifest.json. "
            "The export does not invent an id from a video filename."
        )
    resolved_match_id, source = _resolve_match_id(match_id, match_id_source)
    length_m, width_m = _pitch_size(calibration)
    by_key, by_entity = _index_identities(identities)
    frames = [
        _frame_record(
            row,
            run_id=resolved_run_id,
            match_id=resolved_match_id,
            length_m=length_m,
            width_m=width_m,
            by_key=by_key,
            by_entity=by_entity,
        )
        for row in tracks
    ]
    metadata = _metadata(
        frames=frames,
        source_rows=tracks,
        run_id=resolved_run_id,
        match_id=resolved_match_id,
        match_id_source=source,
        length_m=length_m,
        width_m=width_m,
        video_fps=_finite_number(video_meta.get("fps")),
    )
    return frames, metadata


def read_standard_tracks_csv(path: str | Path) -> list[dict[str, Any]]:
    """Read ``standard_tracks.csv``. An empty cell is null, not zero."""

    csv_path = Path(path)
    try:
        with csv_path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = tuple(reader.fieldnames or ())
            raw_rows = list(reader)
    except OSError as exc:
        raise ExportError(f"Could not read {csv_path.name}. ({exc})") from exc
    if fieldnames != STANDARD_TRACK_COLUMNS:
        raise ExportError(
            f"{csv_path.name} columns must be {', '.join(STANDARD_TRACK_COLUMNS)}, "
            f"got {', '.join(fieldnames) or 'no header'}."
        )
    parsed: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_rows, start=1):
        parsed.append(_parse_csv_row(raw, index))
    return parsed


def _frame_record(
    row: Mapping[str, Any],
    *,
    run_id: str,
    match_id: str | None,
    length_m: float | None,
    width_m: float | None,
    by_key: Mapping[str, Mapping[str, Any]],
    by_entity: Mapping[int, Mapping[str, Any]],
) -> dict[str, Any]:
    boxes = row.get("tracks") if isinstance(row.get("tracks"), list) else []
    objects: list[dict[str, Any]] = []
    for box in boxes:
        if not isinstance(box, dict):
            continue
        objects.append(
            _object_record(
                box,
                length_m=length_m,
                width_m=width_m,
                by_key=by_key,
                by_entity=by_entity,
            )
        )
    timestamp = _finite_number(row.get("timestamp_sec"))
    return {
        "run_id": run_id,
        "match_id": match_id,
        "frame_idx": _optional_int(row.get("frame_idx")),
        "timestamp": timestamp,
        "shot_id": _optional_int(row.get("shot_id")),
        "objects": objects,
    }


def _object_record(
    box: Mapping[str, Any],
    *,
    length_m: float | None,
    width_m: float | None,
    by_key: Mapping[str, Mapping[str, Any]],
    by_entity: Mapping[int, Mapping[str, Any]],
) -> dict[str, Any]:
    class_name = _text(box.get("class_name"))
    is_ball = class_name == BALL_CLASS
    identity = None if is_ball else _identity_for(box, by_key, by_entity)
    player_key = None
    jersey_number = None
    jersey_confidence = None
    if not is_ball:
        player_key = _text(box.get("player_key"))
        if player_key is None and identity is not None:
            player_key = _text(identity.get("player_key"))
        jersey_number = _jersey_number(box.get("jersey_number"))
        if jersey_number is None and identity is not None:
            jersey_number = _jersey_number(identity.get("jersey_number"))
        if identity is not None:
            jersey_confidence = _unit_interval(identity.get("jersey_confidence"))
    detection_confidence = _unit_interval(box.get("confidence"))
    x_coord, y_coord = _center_xy(box, length_m, width_m)
    return {
        "class_name": class_name,
        "player_id": None,
        "player_key": player_key,
        "entity_id": _optional_int(box.get("entity_id")),
        "track_id": _optional_int(box.get("track_id")),
        "jersey_number": jersey_number,
        "x": x_coord,
        "y": y_coord,
        "is_detected": True,
        "source": DETECTED_SOURCE,
        "detection_confidence": detection_confidence,
        "jersey_confidence": jersey_confidence,
        "confidence": detection_confidence,
    }


def _center_xy(
    box: Mapping[str, Any],
    length_m: float | None,
    width_m: float | None,
) -> tuple[float | None, float | None]:
    """Shift a pitch point to center. A null source coordinate stays null.

    Subtracting after replacing null with 0 would place the point at
    ``(-length/2, -width/2)``. That point is not in the source data.
    """

    if length_m is None or width_m is None:
        return None, None
    if "pitch_x_m" not in box or "pitch_y_m" not in box:
        return None, None
    pitch_x = _finite_number(box.get("pitch_x_m"))
    pitch_y = _finite_number(box.get("pitch_y_m"))
    if pitch_x is None or pitch_y is None:
        return None, None
    return (
        _round_meters(pitch_x - (length_m / 2.0)),
        _round_meters(pitch_y - (width_m / 2.0)),
    )


def _metadata(
    *,
    frames: Sequence[Mapping[str, Any]],
    source_rows: Sequence[Mapping[str, Any]],
    run_id: str,
    match_id: str | None,
    match_id_source: str,
    length_m: float | None,
    width_m: float | None,
    video_fps: float | None,
) -> dict[str, Any]:
    timestamps = [frame["timestamp"] for frame in frames if frame["timestamp"] is not None]
    frame_indexes = [float(frame["frame_idx"]) for frame in frames if frame["frame_idx"] is not None]
    interval = _median_positive_delta(timestamps)
    step = _median_positive_delta(frame_indexes)
    sampling_rate = None if interval is None else _snap_rate(1.0 / interval)
    observed_step = None if step is None else _snap_step(step)
    object_count = sum(len(frame["objects"]) for frame in frames)
    null_points, converted_points = _point_counts(frames)
    nominal = _nominal_rate(video_fps, observed_step)
    return {
        "schema_version": EXPORT_SCHEMA_VERSION,
        "run_id": run_id,
        "match_id": match_id,
        "match_id_source": match_id_source,
        "match_id_from_video_filename": False,
        "sampling_method": SAMPLING_METHOD,
        "sampling_rate": sampling_rate,
        "sampling_rate_unit": "Hz",
        "analysis_rate": sampling_rate,
        "analysis_rate_unit": "Hz",
        "sampling_interval_sec": None if interval is None else round(interval, 9),
        "video_fps": video_fps,
        "observed_frame_step": observed_step,
        "nominal_rate_from_video_fps_and_frame_step": nominal,
        "frame_count": len(frames),
        "object_count": object_count,
        "source_frame_count": len(source_rows),
        "claimed_complete_10fps_sample": False,
        "fills_missing_time_slots": False,
        "timestamp_source": "tracks.jsonl timestamp_sec",
        "sampling_rate_source": (
            "reciprocal of the median positive timestamp_sec interval in tracks.jsonl. "
            "detection.frame_stride is not read."
        ),
        "coordinate_system": _coordinate_system(length_m, width_m),
        "null_policy": _null_policy(),
        "confidence_fields": {
            "confidence": "detection confidence copied from tracks[].confidence",
            "detection_confidence": "tracks[].confidence",
            "jersey_confidence": (
                "identities.json jersey_confidence only. "
                "It is not filled from detection confidence and not filled with 0."
            ),
        },
        "points_with_center_coordinates": converted_points,
        "points_with_null_coordinates": null_points,
        "outputs": {
            "frames": "standard_tracks.jsonl",
            "metadata": "standard_tracks_meta.json",
            "rows": "standard_tracks.csv",
            "jsonl_grain": "one_analysis_frame_per_line",
            "csv_grain": "one_row_per_object",
        },
        "sources": {
            "tracks": "tracks.jsonl",
            "identities": "identities.json",
            "calibration": "calibration.json",
            "run_manifest": "run_manifest.json",
            "video_meta": "video_meta.json",
            "players_summary_csv": "not read",
            "report": "not read",
        },
        "notes": _notes(sampling_rate, nominal),
    }


def _coordinate_system(length_m: float | None, width_m: float | None) -> dict[str, Any]:
    center = None
    applied = None
    if length_m is not None and width_m is not None:
        half_length = length_m / 2.0
        half_width = width_m / 2.0
        center = [_round_meters(half_length), _round_meters(half_width)]
        applied = (
            f"x = pitch_x_m - {_number_text(half_length)}; "
            f"y = pitch_y_m - {_number_text(half_width)}"
        )
    return {
        "source_origin": "near_sideline_left_goal_line",
        "source_origin_description": (
            "tracks.jsonl pitch coordinates use the near-sideline / left goal-line corner "
            "as the origin. The center of that pitch is (pitch_length_m/2, pitch_width_m/2)."
        ),
        "export_origin": "pitch_center",
        "pitch_length_m": length_m,
        "pitch_width_m": width_m,
        "center_m": center,
        "pitch_size_source": "calibration.json" if center is not None else None,
        "axis_directions": {
            "x": _AXIS_X,
            "y": _AXIS_Y,
        },
        "y_axis_flipped": False,
        "conversion_formula": _CONVERSION_FORMULA,
        "applied_formula": applied,
        "conversion_applied": center is not None,
        "clips_out_of_bounds": False,
        "null_coordinate_rule": _NULL_COORDINATE_RULE,
    }


def _null_policy() -> dict[str, Any]:
    return {
        "unknown": None,
        "never_write_unknown_as_zero": True,
        "csv_empty_cell_means": "unknown",
        "player_id": (
            "null until a club roster exists. player_key, entity_id, and track_id "
            "are run-local links. player_key is not copied into player_id."
        ),
        "jersey_number": "null when the box and identities.json have no number. Never 0 for unknown.",
        "jersey_confidence": (
            "from identities.json only. Null when unknown. "
            "Not detection confidence and not 0."
        ),
        "coordinates": _NULL_COORDINATE_RULE,
        "missing_objects": (
            "A player or ball absent from a frame's tracks list is omitted. "
            "Off-screen extrapolation is not implemented."
        ),
        "is_detected": (
            "true for every box already present in tracks.jsonl, "
            "including a box whose meter coordinates are null."
        ),
        "source_when_detected": DETECTED_SOURCE,
    }


def _notes(sampling_rate: int | float | None, nominal: int | float | None) -> list[str]:
    notes = [
        "Each standard_tracks.jsonl line is one analysis frame from tracks.jsonl. "
        "The timestamp is timestamp_sec. Missing 0.1 s slots are not created, "
        "and coordinates are not copied onto a time that was not analyzed.",
        "sampling_method is actual_frames_only. This file is not a claimed complete 10 FPS sample. "
        "A true 10 FPS re-analysis is not implemented.",
        "sampling_rate and analysis_rate are the same number: the reciprocal of the median "
        "positive timestamp_sec interval. detection.frame_stride is not read, "
        "because a configured stride has disagreed with the written tracks before.",
        "The source pitch origin is the near sideline at the left goal line. "
        "The export origin is the pitch center, (pitch_length_m/2, pitch_width_m/2), "
        "using the length and width in this run's calibration.json.",
        _CONVERSION_FORMULA + " " + _NULL_COORDINATE_RULE,
        _AXIS_X + " " + _AXIS_Y + " y is not flipped to match another vendor.",
        "Out-of-bounds projections are kept. A real run can have pitch_y_m greater than the pitch width.",
        "player_id is null. The ball keeps a null player_id as well. "
        "A ball may use many track_id values, and no stable ball id is invented.",
        "confidence is detection confidence. jersey_confidence is a separate field.",
        "match_id is null unless the caller passes one. A video filename is not a match name.",
        "players_summary.csv is not read. An empty CSV cell is unknown, not 0.",
    ]
    if sampling_rate is None:
        notes.append(
            "sampling_rate is null because tracks.jsonl does not contain two increasing timestamps."
        )
    elif nominal is not None and not _close(float(sampling_rate), float(nominal)):
        notes.append(
            "sampling_rate is taken from the timestamps. "
            "video_fps divided by the observed frame step was not substituted for it."
        )
    return notes


def _require_inputs(root: Path, paths: RunPaths) -> None:
    if not root.is_dir():
        raise ExportError(
            f"Run directory not found: {root}. "
            "Pass the existing analysis folder with --run-dir. "
            "The export does not create a run."
        )
    missing = [name for name, attr in _REQUIRED if not getattr(paths, attr).is_file()]
    if missing:
        raise ExportError(
            "Missing "
            + ", ".join(missing)
            + f" in {root}. The export only reads an existing run. "
            "It does not re-run detection, tracking, calibration, or the match report."
        )


def _read_object(path: Path, name: str) -> dict[str, Any]:
    try:
        payload = read_json(path)
    except OSError as exc:
        raise ExportError(f"Could not read {name}. ({exc})") from exc
    except ValueError as exc:
        raise ExportError(f"{name} is not valid JSON. ({exc})") from exc
    if not isinstance(payload, dict):
        raise ExportError(f"{name} must be a JSON object.")
    return payload


def _read_optional_object(path: Path, name: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return _read_object(path, name)


def _read_identities(path: Path) -> list[dict[str, Any]]:
    try:
        payload = read_json(path)
    except OSError as exc:
        raise ExportError(f"Could not read identities.json. ({exc})") from exc
    except ValueError as exc:
        raise ExportError(f"identities.json is not valid JSON. ({exc})") from exc
    if not isinstance(payload, list):
        raise ExportError(
            "identities.json must be a JSON list. An empty list is valid when no shirt number was read."
        )
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ExportError(f"identities.json[{index}] must be an object.")
        rows.append(item)
    return rows


def _read_tracks(path: Path) -> list[dict[str, Any]]:
    try:
        payload = read_jsonl(path)
    except OSError as exc:
        raise ExportError(f"Could not read tracks.jsonl. ({exc})") from exc
    except ValueError as exc:
        raise ExportError(f"tracks.jsonl is not valid JSONL. ({exc})") from exc
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ExportError(f"tracks.jsonl record {index + 1} must be an object.")
        rows.append(item)
    return rows


def _index_identities(
    identities: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Mapping[str, Any]], dict[int, Mapping[str, Any]]]:
    by_key: dict[str, Mapping[str, Any]] = {}
    by_entity: dict[int, Mapping[str, Any]] = {}
    for item in identities:
        key = _text(item.get("player_key"))
        if key is not None:
            by_key.setdefault(key, item)
        for entity_id in _id_list(item.get("entity_ids"), item.get("entity_id")):
            by_entity.setdefault(entity_id, item)
    return by_key, by_entity


def _identity_for(
    box: Mapping[str, Any],
    by_key: Mapping[str, Mapping[str, Any]],
    by_entity: Mapping[int, Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    key = _text(box.get("player_key"))
    if key is not None and key in by_key:
        return by_key[key]
    entity_id = _optional_int(box.get("entity_id"))
    if entity_id is not None and entity_id in by_entity:
        return by_entity[entity_id]
    return None


def _pitch_size(calibration: Mapping[str, Any]) -> tuple[float | None, float | None]:
    length = _finite_number(calibration.get("pitch_length_m"))
    width = _finite_number(calibration.get("pitch_width_m"))
    if length is None or width is None or length <= 0 or width <= 0:
        return None, None
    return length, width


def _resolve_match_id(match_id: str | None, match_id_source: str | None) -> tuple[str | None, str]:
    if match_id is None:
        source = _text(match_id_source) or "not_provided"
        return None, source
    if not isinstance(match_id, str):
        raise ExportError(
            "match_id must be a string or omitted. "
            "The export does not invent a match name from a video filename."
        )
    text = match_id.strip()
    if not text or any(character in text for character in "\r\n"):
        raise ExportError(
            "match_id must be a non-empty single-line string when set. "
            "Omit --match-id to leave match_id null. "
            "The export does not invent a match name from a video filename."
        )
    source = _text(match_id_source) or "provided"
    return text, source


def _flatten(frames: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for frame in frames:
        objects = frame.get("objects")
        if not isinstance(objects, list):
            continue
        for obj in objects:
            if not isinstance(obj, Mapping):
                continue
            rows.append(
                {
                    "run_id": frame.get("run_id"),
                    "match_id": frame.get("match_id"),
                    "frame_idx": frame.get("frame_idx"),
                    "timestamp": frame.get("timestamp"),
                    "shot_id": frame.get("shot_id"),
                    "class_name": obj.get("class_name"),
                    "player_id": obj.get("player_id"),
                    "player_key": obj.get("player_key"),
                    "entity_id": obj.get("entity_id"),
                    "track_id": obj.get("track_id"),
                    "jersey_number": obj.get("jersey_number"),
                    "x": obj.get("x"),
                    "y": obj.get("y"),
                    "is_detected": obj.get("is_detected"),
                    "source": obj.get("source"),
                    "detection_confidence": obj.get("detection_confidence"),
                    "jersey_confidence": obj.get("jersey_confidence"),
                    "confidence": obj.get("confidence"),
                }
            )
    return rows


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=STANDARD_TRACK_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _csv_cell(row.get(column)) for column in STANDARD_TRACK_COLUMNS})


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        if value == 0:
            return "0.0"
        return repr(value) if abs(value) >= 1e-4 else format(value, ".10g")
    return str(value)


def _parse_csv_row(raw: Mapping[str, str | None], line_number: int) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for column in STANDARD_TRACK_COLUMNS:
        text = raw.get(column)
        if text is None:
            text = ""
        parsed[column] = _parse_cell(column, text, line_number)
    return parsed


def _parse_cell(column: str, text: str, line_number: int) -> Any:
    """Map one CSV cell. Blank is unknown and is never coerced to 0."""

    if text == "":
        return None
    if column == "is_detected":
        if text == "true":
            return True
        if text == "false":
            return False
        raise ExportError(
            f"standard_tracks.csv line {line_number} column {column} must be true, false, or empty, "
            f"got {text!r}."
        )
    if column in _INT_COLUMNS:
        try:
            return int(text, 10)
        except ValueError as exc:
            raise ExportError(
                f"standard_tracks.csv line {line_number} column {column} must be an integer or empty, "
                f"got {text!r}."
            ) from exc
    if column in _FLOAT_COLUMNS:
        try:
            number = float(text)
        except ValueError as exc:
            raise ExportError(
                f"standard_tracks.csv line {line_number} column {column} must be a number or empty, "
                f"got {text!r}."
            ) from exc
        if not math.isfinite(number):
            raise ExportError(
                f"standard_tracks.csv line {line_number} column {column} must be finite, got {text!r}."
            )
        return number
    if column in _TEXT_COLUMNS:
        return text
    return text


def _point_counts(frames: Sequence[Mapping[str, Any]]) -> tuple[int, int]:
    null_points = 0
    converted = 0
    for frame in frames:
        for obj in frame["objects"]:
            if obj["x"] is None or obj["y"] is None:
                null_points += 1
            else:
                converted += 1
    return null_points, converted


def _median_positive_delta(values: Sequence[float]) -> float | None:
    deltas: list[float] = []
    for previous, current in zip(values, values[1:]):
        delta = current - previous
        if delta > 0 and math.isfinite(delta):
            deltas.append(delta)
    if not deltas:
        return None
    return float(statistics.median(deltas))


def _nominal_rate(video_fps: float | None, step: int | float | None) -> int | float | None:
    if video_fps is None or step is None:
        return None
    if video_fps <= 0 or float(step) <= 0:
        return None
    return _snap_rate(video_fps / float(step))


def _snap_rate(rate: float) -> int | float | None:
    if not math.isfinite(rate) or rate <= 0:
        return None
    nearest = round(rate)
    if nearest >= 1 and abs(rate - nearest) <= 1e-3 * max(1.0, abs(nearest)):
        return int(nearest)
    return round(rate, 6)


def _snap_step(step: float) -> int | float | None:
    if not math.isfinite(step) or step <= 0:
        return None
    nearest = round(step)
    if nearest >= 1 and abs(step - nearest) <= 1e-6:
        return int(nearest)
    return round(step, 6)


def _close(left: float, right: float) -> bool:
    return abs(left - right) <= 1e-3 * max(1.0, abs(left), abs(right))


def _round_meters(value: float) -> float:
    number = round(float(value), 6)
    if number == 0:
        return 0.0
    return number


def _number_text(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text or "0"


def _finite_number(value: Any) -> float | None:
    """Return a finite number. Strings, blanks, and booleans stay unknown."""

    if value is None or isinstance(value, bool) or isinstance(value, str):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if math.isfinite(number):
            return number
    return None


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool) or isinstance(value, str):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and math.isfinite(value) and value >= 0 and value.is_integer():
        return int(value)
    return None


def _unit_interval(value: Any) -> float | None:
    number = _finite_number(value)
    if number is None or not 0.0 <= number <= 1.0:
        return None
    return number


def _jersey_number(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            return int(stripped)
    return None


def _text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _first_text(*values: Any) -> str | None:
    for value in values:
        text = _text(value)
        if text is not None:
            return text
    return None


def _id_list(*groups: Any) -> list[int]:
    found: list[int] = []
    seen: set[int] = set()
    for group in groups:
        if isinstance(group, bool):
            continue
        items = [group] if isinstance(group, int) else group
        if isinstance(items, (str, bytes)) or not isinstance(items, (list, tuple)):
            continue
        for value in items:
            parsed = _optional_int(value)
            if parsed is None or parsed in seen:
                continue
            seen.add(parsed)
            found.append(parsed)
    return found
