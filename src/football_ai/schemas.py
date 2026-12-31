"""File contracts shared by every match-analysis run.

Detection boxes are image pixels. Pitch positions, distance, and speed are
meters and meters per second. They stay null until a shot is calibrated.
Nothing in this module invents a jersey number or a calibrated coordinate.
The match report copies those meter fields. An unknown distance stays null
and is never stored as zero.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

STAGE_NAMES: tuple[str, ...] = (
    "detect",
    "roles",
    "track",
    "jersey_ocr",
    "calibrate",
    "metrics",
    "report",
    "quality",
    "export_tracks",
)

STATUS_SUCCEEDED = "succeeded"
STATUS_SKIPPED = "skipped"
STATUS_FAILED = "failed"
STATUS_NOT_IMPLEMENTED = "not_implemented"
STATUS_NOT_STARTED = "not_started"

STAGE_STATUSES: frozenset[str] = frozenset(
    {
        STATUS_SUCCEEDED,
        STATUS_SKIPPED,
        STATUS_FAILED,
        STATUS_NOT_IMPLEMENTED,
        STATUS_NOT_STARTED,
    }
)

SCHEMA_VERSION = 1
QUALITY_SCHEMA_VERSION = 1
EXPORT_SCHEMA_VERSION = 1
DISTANCE_UNIT = "m"
SPEED_UNIT = "m/s"

PLAYER_SUMMARY_COLUMNS: tuple[str, ...] = (
    "track_id",
    "team",
    "jersey_number",
    "distance_m",
    "max_speed_mps",
    "sprint_count",
    "player_key",
    "entity_id",
    "sprint_distance_m",
    "sprint_duration_sec",
)

_DEFAULT_METRICS_NOTES: tuple[str, ...] = (
    "No metrics have been computed yet. Later phases report distance in meters "
    "and speed in meters per second.",
)


def _reject_blank(value: str | None, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string or null, got {value!r}.")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field} must be null when unknown, not blank.")
    return stripped


def _non_negative(value: float | None, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number or null, got {value!r}.")
    number = float(value)
    if number < 0:
        raise ValueError(f"{field} must be >= 0 when set, got {value}.")
    return number


@dataclass(frozen=True)
class Detection:
    """One detector hit in image pixels.

    ``label`` is a class name such as ``player`` or ``ball``. Coordinates are
    not meters.
    """

    frame_index: int
    timestamp_sec: float
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if isinstance(self.frame_index, bool) or not isinstance(self.frame_index, int):
            raise ValueError(f"frame_index must be an integer >= 0, got {self.frame_index!r}.")
        if self.frame_index < 0:
            raise ValueError(f"frame_index must be >= 0, got {self.frame_index}.")
        if isinstance(self.timestamp_sec, bool) or not isinstance(self.timestamp_sec, (int, float)):
            raise ValueError(f"timestamp_sec must be a number >= 0, got {self.timestamp_sec!r}.")
        if self.timestamp_sec < 0:
            raise ValueError(f"timestamp_sec must be >= 0, got {self.timestamp_sec}.")
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError(f"label must be a non-empty string, got {self.label!r}.")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise ValueError(f"confidence must be a number in [0, 1], got {self.confidence!r}.")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError(f"confidence must be between 0 and 1, got {self.confidence}.")
        for name in ("x1", "y1", "x2", "y2"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a pixel coordinate, got {value!r}.")
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError(
                "Detection box must have positive width and height in image pixels "
                f"(x1={self.x1}, y1={self.y1}, x2={self.x2}, y2={self.y2})."
            )
        object.__setattr__(self, "label", self.label.strip())
        object.__setattr__(self, "timestamp_sec", float(self.timestamp_sec))
        object.__setattr__(self, "confidence", float(self.confidence))
        object.__setattr__(self, "x1", float(self.x1))
        object.__setattr__(self, "y1", float(self.y1))
        object.__setattr__(self, "x2", float(self.x2))
        object.__setattr__(self, "y2", float(self.y2))

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp_sec": self.timestamp_sec,
            "label": self.label,
            "confidence": self.confidence,
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
        }


@dataclass(frozen=True)
class DetectionBox:
    """One box inside a per-frame ``detections.jsonl`` record.

    ``bbox_xyxy`` is ``[x1, y1, x2, y2]`` in image pixels, not meters.
    ``class_id`` is the model's class index. ``class_name`` is the mapped
    label, such as ``player`` or ``ball``.
    """

    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str

    def __post_init__(self) -> None:
        box = self.bbox_xyxy
        if isinstance(box, (str, bytes)) or not isinstance(box, (tuple, list)) or len(box) != 4:
            raise ValueError(
                "bbox_xyxy must be four pixel coordinates [x1, y1, x2, y2], "
                f"got {box!r}."
            )
        coords: list[float] = []
        for value in box:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"bbox_xyxy values must be pixel coordinates, got {value!r}.")
            coords.append(float(value))
        x1, y1, x2, y2 = coords
        if x2 <= x1 or y2 <= y1:
            raise ValueError(
                "Detection box must have positive width and height in image pixels "
                f"(bbox_xyxy={[x1, y1, x2, y2]})."
            )
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise ValueError(f"confidence must be a number in [0, 1], got {self.confidence!r}.")
        confidence = float(self.confidence)
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"confidence must be between 0 and 1, got {self.confidence}.")
        if isinstance(self.class_id, bool) or not isinstance(self.class_id, int) or self.class_id < 0:
            raise ValueError(f"class_id must be an integer >= 0, got {self.class_id!r}.")
        if not isinstance(self.class_name, str) or not self.class_name.strip():
            raise ValueError(f"class_name must be a non-empty string, got {self.class_name!r}.")
        object.__setattr__(self, "bbox_xyxy", (x1, y1, x2, y2))
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "class_name", self.class_name.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox_xyxy": list(self.bbox_xyxy),
            "confidence": self.confidence,
            "class_id": self.class_id,
            "class_name": self.class_name,
        }


@dataclass(frozen=True)
class FrameDetections:
    """Detections for one processed frame, one line of ``detections.jsonl``.

    ``frame_idx`` is the source-video frame index (``timestamp_sec`` is
    ``frame_idx / fps``). Frames the detector kept are written even when
    ``detections`` is empty.
    """

    frame_idx: int
    timestamp_sec: float
    detections: tuple[DetectionBox, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.frame_idx, bool) or not isinstance(self.frame_idx, int) or self.frame_idx < 0:
            raise ValueError(f"frame_idx must be an integer >= 0, got {self.frame_idx!r}.")
        if isinstance(self.timestamp_sec, bool) or not isinstance(self.timestamp_sec, (int, float)):
            raise ValueError(f"timestamp_sec must be a number >= 0, got {self.timestamp_sec!r}.")
        if self.timestamp_sec < 0:
            raise ValueError(f"timestamp_sec must be >= 0, got {self.timestamp_sec}.")
        boxes = tuple(self.detections)
        for box in boxes:
            if not isinstance(box, DetectionBox):
                raise TypeError(f"detections must contain DetectionBox values, got {type(box)!r}.")
        object.__setattr__(self, "timestamp_sec", float(self.timestamp_sec))
        object.__setattr__(self, "detections", boxes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_idx": self.frame_idx,
            "timestamp_sec": self.timestamp_sec,
            "detections": [box.to_dict() for box in self.detections],
        }


@dataclass(frozen=True)
class TrackBox:
    """One tracked object inside a ``tracks.jsonl`` frame.

    ``bbox_xyxy`` is image pixels. ``track_id`` is the within-shot id.
    ``entity_id`` is stable across shot cuts when appearance links the same
    person. ``team_id`` is ``0``, ``1``, or ``None`` (referee, ball, or unknown).
    """

    track_id: int
    entity_id: int
    class_name: str
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    team_id: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.track_id, bool) or not isinstance(self.track_id, int) or self.track_id < 0:
            raise ValueError(f"track_id must be an integer >= 0, got {self.track_id!r}.")
        if isinstance(self.entity_id, bool) or not isinstance(self.entity_id, int) or self.entity_id < 0:
            raise ValueError(f"entity_id must be an integer >= 0, got {self.entity_id!r}.")
        if not isinstance(self.class_name, str) or not self.class_name.strip():
            raise ValueError(f"class_name must be a non-empty string, got {self.class_name!r}.")
        box = self.bbox_xyxy
        if isinstance(box, (str, bytes)) or not isinstance(box, (tuple, list)) or len(box) != 4:
            raise ValueError(
                "bbox_xyxy must be four pixel coordinates [x1, y1, x2, y2], "
                f"got {box!r}."
            )
        coords: list[float] = []
        for value in box:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"bbox_xyxy values must be pixel coordinates, got {value!r}.")
            coords.append(float(value))
        x1, y1, x2, y2 = coords
        if x2 <= x1 or y2 <= y1:
            raise ValueError(
                "Track box must have positive width and height in image pixels "
                f"(bbox_xyxy={[x1, y1, x2, y2]})."
            )
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise ValueError(f"confidence must be a number in [0, 1], got {self.confidence!r}.")
        confidence = float(self.confidence)
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"confidence must be between 0 and 1, got {self.confidence}.")
        team_id = self.team_id
        if team_id is not None and (
            isinstance(team_id, bool) or not isinstance(team_id, int) or team_id < 0
        ):
            raise ValueError(f"team_id must be an integer >= 0 or null, got {team_id!r}.")
        object.__setattr__(self, "bbox_xyxy", (x1, y1, x2, y2))
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "class_name", self.class_name.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "entity_id": self.entity_id,
            "class_name": self.class_name,
            "team_id": self.team_id,
            "bbox_xyxy": list(self.bbox_xyxy),
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class FrameTracks:
    """Tracks for one processed frame, one line of ``tracks.jsonl``.

    ``shot_id`` increments when a broadcast cut starts a new camera shot.
    ``frame_idx`` is the source-video frame index. A processed frame is written
    even when ``tracks`` is empty.
    """

    frame_idx: int
    timestamp_sec: float
    shot_id: int
    tracks: tuple[TrackBox, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.frame_idx, bool) or not isinstance(self.frame_idx, int) or self.frame_idx < 0:
            raise ValueError(f"frame_idx must be an integer >= 0, got {self.frame_idx!r}.")
        if isinstance(self.timestamp_sec, bool) or not isinstance(self.timestamp_sec, (int, float)):
            raise ValueError(f"timestamp_sec must be a number >= 0, got {self.timestamp_sec!r}.")
        if self.timestamp_sec < 0:
            raise ValueError(f"timestamp_sec must be >= 0, got {self.timestamp_sec}.")
        if isinstance(self.shot_id, bool) or not isinstance(self.shot_id, int) or self.shot_id < 0:
            raise ValueError(f"shot_id must be an integer >= 0, got {self.shot_id!r}.")
        boxes = tuple(self.tracks)
        for box in boxes:
            if not isinstance(box, TrackBox):
                raise TypeError(f"tracks must contain TrackBox values, got {type(box)!r}.")
        object.__setattr__(self, "timestamp_sec", float(self.timestamp_sec))
        object.__setattr__(self, "tracks", boxes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_idx": self.frame_idx,
            "timestamp_sec": self.timestamp_sec,
            "shot_id": self.shot_id,
            "tracks": [box.to_dict() for box in self.tracks],
        }


@dataclass(frozen=True)
class TrackPoint:
    """One point on a track.

    The box is in image pixels. ``pitch_x_m`` and ``pitch_y_m`` are meters on
    the pitch plane and stay null until calibration exists for that frame.
    ``jersey_number`` stays null when the number was not read.
    """

    track_id: int
    frame_index: int
    timestamp_sec: float
    x1: float
    y1: float
    x2: float
    y2: float
    pitch_x_m: float | None = None
    pitch_y_m: float | None = None
    team: str | None = None
    jersey_number: str | None = None
    jersey_confidence: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.track_id, bool) or not isinstance(self.track_id, int) or self.track_id < 0:
            raise ValueError(f"track_id must be an integer >= 0, got {self.track_id!r}.")
        if (
            isinstance(self.frame_index, bool)
            or not isinstance(self.frame_index, int)
            or self.frame_index < 0
        ):
            raise ValueError(f"frame_index must be an integer >= 0, got {self.frame_index!r}.")
        if isinstance(self.timestamp_sec, bool) or not isinstance(self.timestamp_sec, (int, float)):
            raise ValueError(f"timestamp_sec must be a number >= 0, got {self.timestamp_sec!r}.")
        if self.timestamp_sec < 0:
            raise ValueError(f"timestamp_sec must be >= 0, got {self.timestamp_sec}.")
        for name in ("x1", "y1", "x2", "y2"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a pixel coordinate, got {value!r}.")
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError(
                "Track box must have positive width and height in image pixels "
                f"(x1={self.x1}, y1={self.y1}, x2={self.x2}, y2={self.y2})."
            )
        if (self.pitch_x_m is None) != (self.pitch_y_m is None):
            raise ValueError(
                "pitch_x_m and pitch_y_m must both be set in meters or both be null."
            )
        pitch_x = _finite_meters(self.pitch_x_m, "pitch_x_m")
        pitch_y = _finite_meters(self.pitch_y_m, "pitch_y_m")
        team = _reject_blank(self.team, "team")
        jersey_number = _reject_blank(self.jersey_number, "jersey_number")
        confidence = self.jersey_confidence
        if confidence is not None:
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
                raise ValueError(
                    f"jersey_confidence must be a number in [0, 1] or null, got {confidence!r}."
                )
            if not 0.0 <= float(confidence) <= 1.0:
                raise ValueError(
                    f"jersey_confidence must be between 0 and 1, got {confidence}."
                )
            confidence = float(confidence)
        object.__setattr__(self, "timestamp_sec", float(self.timestamp_sec))
        object.__setattr__(self, "x1", float(self.x1))
        object.__setattr__(self, "y1", float(self.y1))
        object.__setattr__(self, "x2", float(self.x2))
        object.__setattr__(self, "y2", float(self.y2))
        object.__setattr__(self, "pitch_x_m", pitch_x)
        object.__setattr__(self, "pitch_y_m", pitch_y)
        object.__setattr__(self, "team", team)
        object.__setattr__(self, "jersey_number", jersey_number)
        object.__setattr__(self, "jersey_confidence", confidence)

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "frame_index": self.frame_index,
            "timestamp_sec": self.timestamp_sec,
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "pitch_x_m": self.pitch_x_m,
            "pitch_y_m": self.pitch_y_m,
            "team": self.team,
            "jersey_number": self.jersey_number,
            "jersey_confidence": self.jersey_confidence,
        }


def _finite_meters(value: float | None, field: str) -> float | None:
    """Pitch meters may fall outside the playing surface, but must be finite."""

    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number of meters or null, got {value!r}.")
    number = float(value)
    if number != number or number in {float("inf"), float("-inf")}:
        raise ValueError(f"{field} must be finite, got {value!r}.")
    return number


@dataclass(frozen=True)
class PlayerSummary:
    """One player or goalkeeper. Distance and speed stay null without calibration.

    ``track_id`` is the smallest within-shot id in the group. ``player_key``
    is set when jersey OCR produced one; otherwise the row is a single
    ``entity_id``.     ``sprint_distance_m`` and ``sprint_duration_sec`` are null when distance
    itself is null. A measured player who never sprinted stores zeros.
    """

    track_id: int
    team: str | None = None
    jersey_number: str | None = None
    distance_m: float | None = None
    max_speed_mps: float | None = None
    sprint_count: int | None = None
    player_key: str | None = None
    entity_id: int | None = None
    sprint_distance_m: float | None = None
    sprint_duration_sec: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.track_id, bool) or not isinstance(self.track_id, int) or self.track_id < 0:
            raise ValueError(f"track_id must be an integer >= 0, got {self.track_id!r}.")
        entity_id = self.entity_id
        if entity_id is not None and (
            isinstance(entity_id, bool) or not isinstance(entity_id, int) or entity_id < 0
        ):
            raise ValueError(f"entity_id must be an integer >= 0 or null, got {entity_id!r}.")
        object.__setattr__(self, "entity_id", entity_id)
        object.__setattr__(self, "team", _reject_blank(self.team, "team"))
        object.__setattr__(self, "jersey_number", _reject_blank(self.jersey_number, "jersey_number"))
        object.__setattr__(self, "player_key", _reject_blank(self.player_key, "player_key"))
        object.__setattr__(self, "distance_m", _non_negative(self.distance_m, "distance_m"))
        object.__setattr__(self, "max_speed_mps", _non_negative(self.max_speed_mps, "max_speed_mps"))
        object.__setattr__(self, "sprint_distance_m", _non_negative(self.sprint_distance_m, "sprint_distance_m"))
        object.__setattr__(
            self,
            "sprint_duration_sec",
            _non_negative(self.sprint_duration_sec, "sprint_duration_sec"),
        )
        sprint_count = self.sprint_count
        if sprint_count is not None:
            if isinstance(sprint_count, bool) or not isinstance(sprint_count, int) or sprint_count < 0:
                raise ValueError(f"sprint_count must be an integer >= 0 or null, got {sprint_count!r}.")
        object.__setattr__(self, "sprint_count", sprint_count)

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "team": self.team,
            "jersey_number": self.jersey_number,
            "distance_m": self.distance_m,
            "max_speed_mps": self.max_speed_mps,
            "sprint_count": self.sprint_count,
            "player_key": self.player_key,
            "entity_id": self.entity_id,
            "sprint_distance_m": self.sprint_distance_m,
            "sprint_duration_sec": self.sprint_duration_sec,
        }

    def to_csv_row(self) -> dict[str, str]:
        raw = self.to_dict()
        return {column: "" if raw[column] is None else str(raw[column]) for column in PLAYER_SUMMARY_COLUMNS}


@dataclass(frozen=True)
class MetricsSummary:
    """Match metrics. Units are fixed to meters and meters per second."""

    players: tuple[PlayerSummary, ...] = ()
    notes: tuple[str, ...] = _DEFAULT_METRICS_NOTES
    distance_unit: str = DISTANCE_UNIT
    speed_unit: str = SPEED_UNIT

    def __post_init__(self) -> None:
        if self.distance_unit != DISTANCE_UNIT or self.speed_unit != SPEED_UNIT:
            raise ValueError(
                "Metrics must use meters and meters per second "
                f"(distance_unit={DISTANCE_UNIT!r}, speed_unit={SPEED_UNIT!r})."
            )
        players = tuple(self.players)
        for player in players:
            if not isinstance(player, PlayerSummary):
                raise TypeError(f"players must contain PlayerSummary values, got {type(player)!r}.")
        notes = tuple(self.notes)
        for note in notes:
            if not isinstance(note, str) or not note.strip():
                raise ValueError(f"metrics notes must be non-empty strings, got {note!r}.")
        object.__setattr__(self, "players", players)
        object.__setattr__(self, "notes", notes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "distance_unit": self.distance_unit,
            "speed_unit": self.speed_unit,
            "player_count": len(self.players),
            "players": [player.to_dict() for player in self.players],
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class AnalysisWindow:
    """Requested analysis window and the portion that fits inside the video."""

    start_sec: float
    duration_sec: float | None
    effective_start_sec: float
    effective_duration_sec: float

    def to_dict(self) -> dict[str, float | None]:
        return {
            "start_sec": self.start_sec,
            "duration_sec": self.duration_sec,
            "effective_start_sec": self.effective_start_sec,
            "effective_duration_sec": self.effective_duration_sec,
        }


@dataclass(frozen=True)
class StageStatusRecord:
    """One stage entry stored in ``run_manifest.json``."""

    name: str
    enabled: bool
    status: str
    started_at: str | None
    finished_at: str | None
    elapsed_sec: float | None
    message: str
    metrics: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.name not in STAGE_NAMES:
            raise ValueError(f"Unknown stage name {self.name!r}. Expected one of {STAGE_NAMES}.")
        if self.status not in STAGE_STATUSES:
            raise ValueError(f"Unknown stage status {self.status!r}.")
        if not isinstance(self.enabled, bool):
            raise ValueError(f"enabled must be a boolean, got {self.enabled!r}.")
        if not isinstance(self.message, str):
            raise ValueError("stage message must be a string.")
        if self.metrics is not None:
            if not isinstance(self.metrics, dict):
                raise ValueError(f"stage metrics must be a mapping or null, got {self.metrics!r}.")
            object.__setattr__(self, "metrics", dict(self.metrics))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "enabled": self.enabled,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_sec": self.elapsed_sec,
            "message": self.message,
        }
        if self.metrics is not None:
            payload["metrics"] = self.metrics
        return payload


@dataclass(frozen=True)
class RunManifest:
    """Top-level description of one analysis run."""

    run_id: str
    created_at: str
    video_path: str
    config_path: str | None
    output_dir: str
    window: AnalysisWindow
    runtime: dict[str, Any]
    stages: tuple[StageStatusRecord, ...]
    artifacts: dict[str, str]
    football_ai_version: str
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "stages", tuple(self.stages))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "football_ai_version": self.football_ai_version,
            "run_id": self.run_id,
            "created_at": self.created_at,
            "video_path": self.video_path,
            "config_path": self.config_path,
            "output_dir": self.output_dir,
            "window": self.window.to_dict(),
            "runtime": {
                "device": self.runtime["device"],
                "fp16": self.runtime["fp16"],
                "max_vram_gb": self.runtime["max_vram_gb"],
            },
            "stages": [stage.to_dict() for stage in self.stages],
            "artifacts": dict(self.artifacts),
        }


def _count_or_none(value: int | None, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be an integer >= 0 or null, got {value!r}.")
    return value


def _id_tuple(values: tuple[int, ...] | list[int], field: str) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, (tuple, list)):
        raise ValueError(f"{field} must be a list of integer ids, got {values!r}.")
    result: list[int] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{field} must contain integers >= 0, got {value!r}.")
        result.append(value)
    return tuple(result)


def _optional_text(value: str | None, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string or null, got {value!r}.")
    return value.strip()


def _relative_artifact(value: str | None, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a relative path or null, got {value!r}.")
    text = value.strip().replace("\\", "/")
    parts = tuple(part for part in text.split("/") if part not in {"", "."})
    if not parts or ".." in parts or text.startswith("/"):
        raise ValueError(f"{field} must stay inside the run directory, got {value!r}.")
    return "/".join(parts)


def _coverage(value: float | None, field: str) -> float | None:
    number = _non_negative(value, field)
    if number is not None and number > 1.0:
        raise ValueError(f"{field} must be between 0 and 1, got {value}.")
    return number


def _sum_optional(values: Sequence[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    if not present:
        return None
    return round(sum(present), 4)


def _sum_optional_int(values: Sequence[int | None]) -> int | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return int(sum(present))


@dataclass(frozen=True)
class ReportPlayer:
    """One player row in ``report.json``.

    Distance, speed, and sprint fields are copied from the metrics summary.
    They stay null together when that player has no calibrated path. A caution
    explains an implausible max speed; it does not replace the number.
    """

    track_id: int
    player_key: str | None = None
    entity_ids: tuple[int, ...] = ()
    track_ids: tuple[int, ...] = ()
    team: str | None = None
    jersey_number: str | None = None
    frames_seen: int | None = None
    calibrated_frames: int | None = None
    calibration_coverage: float | None = None
    distance_m: float | None = None
    max_speed_mps: float | None = None
    sprint_count: int | None = None
    sprint_distance_m: float | None = None
    sprint_duration_sec: float | None = None
    supporting_samples: int | None = None
    supporting_duration_sec: float | None = None
    speed_caution: str | None = None
    heatmap: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.track_id, bool) or not isinstance(self.track_id, int) or self.track_id < 0:
            raise ValueError(f"track_id must be an integer >= 0, got {self.track_id!r}.")
        object.__setattr__(self, "player_key", _optional_text(self.player_key, "player_key"))
        object.__setattr__(self, "entity_ids", _id_tuple(self.entity_ids, "entity_ids"))
        object.__setattr__(self, "track_ids", _id_tuple(self.track_ids, "track_ids"))
        object.__setattr__(self, "team", _optional_text(self.team, "team"))
        object.__setattr__(self, "jersey_number", _optional_text(self.jersey_number, "jersey_number"))
        frames_seen = _count_or_none(self.frames_seen, "frames_seen")
        calibrated_frames = _count_or_none(self.calibrated_frames, "calibrated_frames")
        coverage = _coverage(self.calibration_coverage, "calibration_coverage")
        if frames_seen is None:
            if calibrated_frames is not None or coverage is not None:
                raise ValueError(
                    "calibrated_frames and calibration_coverage must be null when frames_seen is null."
                )
        else:
            if calibrated_frames is None or coverage is None:
                raise ValueError(
                    "calibrated_frames and calibration_coverage are required when frames_seen is set."
                )
            if calibrated_frames > frames_seen:
                raise ValueError(
                    f"calibrated_frames ({calibrated_frames}) cannot exceed frames_seen ({frames_seen})."
                )
        object.__setattr__(self, "frames_seen", frames_seen)
        object.__setattr__(self, "calibrated_frames", calibrated_frames)
        object.__setattr__(self, "calibration_coverage", coverage)
        distance = _non_negative(self.distance_m, "distance_m")
        speed = _non_negative(self.max_speed_mps, "max_speed_mps")
        sprint_count = _count_or_none(self.sprint_count, "sprint_count")
        sprint_distance = _non_negative(self.sprint_distance_m, "sprint_distance_m")
        sprint_duration = _non_negative(self.sprint_duration_sec, "sprint_duration_sec")
        if distance is None:
            filled = {
                "max_speed_mps": speed,
                "sprint_count": sprint_count,
                "sprint_distance_m": sprint_distance,
                "sprint_duration_sec": sprint_duration,
            }
            present = [name for name, value in filled.items() if value is not None]
            if present:
                raise ValueError(
                    "A player with null distance_m must keep speed and sprint fields null, "
                    f"got {', '.join(present)}."
                )
        samples = _count_or_none(self.supporting_samples, "supporting_samples")
        support_duration = _non_negative(self.supporting_duration_sec, "supporting_duration_sec")
        caution = _optional_text(self.speed_caution, "speed_caution")
        if (samples is None) != (support_duration is None):
            raise ValueError(
                "supporting_samples and supporting_duration_sec must both be set or both be null."
            )
        if samples is not None and samples < 2:
            raise ValueError(
                f"supporting_samples must be >= 2 when a speed path exists, got {samples}."
            )
        if speed is None and (samples is not None or caution is not None):
            raise ValueError(
                "supporting path and speed_caution must be null when max_speed_mps is null."
            )
        if speed is not None and samples is None and caution is None:
            raise ValueError(
                "max_speed_mps with no supporting path must carry a speed_caution. "
                "The speed itself is not removed."
            )
        object.__setattr__(self, "distance_m", distance)
        object.__setattr__(self, "max_speed_mps", speed)
        object.__setattr__(self, "sprint_count", sprint_count)
        object.__setattr__(self, "sprint_distance_m", sprint_distance)
        object.__setattr__(self, "sprint_duration_sec", sprint_duration)
        object.__setattr__(self, "supporting_samples", samples)
        object.__setattr__(self, "supporting_duration_sec", support_duration)
        object.__setattr__(self, "speed_caution", caution)
        object.__setattr__(self, "heatmap", _relative_artifact(self.heatmap, "heatmap"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "player_key": self.player_key,
            "entity_ids": list(self.entity_ids),
            "track_ids": list(self.track_ids),
            "team": self.team,
            "jersey_number": self.jersey_number,
            "frames_seen": self.frames_seen,
            "calibrated_frames": self.calibrated_frames,
            "calibration_coverage": self.calibration_coverage,
            "distance_m": self.distance_m,
            "max_speed_mps": self.max_speed_mps,
            "sprint_count": self.sprint_count,
            "sprint_distance_m": self.sprint_distance_m,
            "sprint_duration_sec": self.sprint_duration_sec,
            "supporting_samples": self.supporting_samples,
            "supporting_duration_sec": self.supporting_duration_sec,
            "speed_caution": self.speed_caution,
            "heatmap": self.heatmap,
        }


@dataclass(frozen=True)
class ReportTotals:
    """Run-level sums. A null metric stays null instead of becoming zero."""

    player_count: int
    players_with_distance: int
    players_without_distance: int
    distance_m: float | None = None
    max_speed_mps: float | None = None
    max_speed_caution: str | None = None
    sprint_count: int | None = None
    sprint_distance_m: float | None = None
    sprint_duration_sec: float | None = None

    def __post_init__(self) -> None:
        for name in ("player_count", "players_with_distance", "players_without_distance"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be an integer >= 0, got {value!r}.")
        if self.players_with_distance + self.players_without_distance != self.player_count:
            raise ValueError(
                "players_with_distance + players_without_distance must equal player_count, "
                f"got {self.players_with_distance} + {self.players_without_distance} "
                f"and player_count {self.player_count}."
            )
        object.__setattr__(self, "distance_m", _non_negative(self.distance_m, "distance_m"))
        object.__setattr__(self, "max_speed_mps", _non_negative(self.max_speed_mps, "max_speed_mps"))
        object.__setattr__(self, "sprint_count", _count_or_none(self.sprint_count, "sprint_count"))
        object.__setattr__(
            self,
            "sprint_distance_m",
            _non_negative(self.sprint_distance_m, "sprint_distance_m"),
        )
        object.__setattr__(
            self,
            "sprint_duration_sec",
            _non_negative(self.sprint_duration_sec, "sprint_duration_sec"),
        )
        object.__setattr__(self, "max_speed_caution", _optional_text(self.max_speed_caution, "max_speed_caution"))
        if self.max_speed_mps is None and self.max_speed_caution is not None:
            raise ValueError("max_speed_caution must be null when max_speed_mps is null.")
        if self.players_with_distance == 0 and (
            self.distance_m is not None
            or self.max_speed_mps is not None
            or self.sprint_count is not None
            or self.sprint_distance_m is not None
            or self.sprint_duration_sec is not None
        ):
            raise ValueError(
                "Run totals must stay null when no player has a calibrated distance. Do not sum those fields as zero."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "player_count": self.player_count,
            "players_with_distance": self.players_with_distance,
            "players_without_distance": self.players_without_distance,
            "distance_m": self.distance_m,
            "max_speed_mps": self.max_speed_mps,
            "max_speed_caution": self.max_speed_caution,
            "sprint_count": self.sprint_count,
            "sprint_distance_m": self.sprint_distance_m,
            "sprint_duration_sec": self.sprint_duration_sec,
        }


def derive_report_totals(players: Sequence[ReportPlayer]) -> ReportTotals:
    """Sum only measured players. Unknown distances do not contribute a zero."""

    rows = tuple(players)
    with_distance = sum(1 for player in rows if player.distance_m is not None)
    speeds = [player for player in rows if player.max_speed_mps is not None]
    peak = None if not speeds else max(player.max_speed_mps for player in speeds)
    caution = None
    if peak is not None:
        at_peak = [player for player in speeds if abs(float(player.max_speed_mps) - float(peak)) <= 1e-9]
        cautioned = [player.speed_caution for player in at_peak if player.speed_caution]
        caution = cautioned[0] if cautioned else None
    return ReportTotals(
        player_count=len(rows),
        players_with_distance=with_distance,
        players_without_distance=len(rows) - with_distance,
        distance_m=_sum_optional([player.distance_m for player in rows]),
        max_speed_mps=None if peak is None else float(peak),
        max_speed_caution=caution,
        sprint_count=_sum_optional_int([player.sprint_count for player in rows]),
        sprint_distance_m=_sum_optional([player.sprint_distance_m for player in rows]),
        sprint_duration_sec=_sum_optional([player.sprint_duration_sec for player in rows]),
    )


@dataclass(frozen=True)
class ReportCalibrationCounts:
    """How many shots and foot points received meter coordinates."""

    shots_evaluated: int
    shots_calibrated: int
    shots_left_null: int
    points_calibrated: int
    points_left_null: int

    def __post_init__(self) -> None:
        for name in (
            "shots_evaluated",
            "shots_calibrated",
            "shots_left_null",
            "points_calibrated",
            "points_left_null",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be an integer >= 0, got {value!r}.")
        if self.shots_calibrated + self.shots_left_null != self.shots_evaluated:
            raise ValueError(
                "shots_calibrated + shots_left_null must equal shots_evaluated, "
                f"got {self.shots_calibrated} + {self.shots_left_null} and {self.shots_evaluated}."
            )

    def to_dict(self) -> dict[str, int]:
        return {
            "shots_evaluated": self.shots_evaluated,
            "shots_calibrated": self.shots_calibrated,
            "shots_left_null": self.shots_left_null,
            "points_calibrated": self.points_calibrated,
            "points_left_null": self.points_left_null,
        }


@dataclass(frozen=True)
class ReportHeatmap:
    """One heatmap already written by the metrics stage."""

    name: str
    path: str
    kind: str
    player_key: str | None = None
    entity_id: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _optional_text(self.name, "name") or "")
        object.__setattr__(self, "kind", _optional_text(self.kind, "kind") or "")
        if not self.name or not self.kind:
            raise ValueError("heatmap name and kind must be non-empty strings.")
        path = _relative_artifact(self.path, "path")
        if path is None:
            raise ValueError("heatmap path must be a relative file inside the run directory.")
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "player_key", _optional_text(self.player_key, "player_key"))
        entity_id = self.entity_id
        if entity_id is not None and (
            isinstance(entity_id, bool) or not isinstance(entity_id, int) or entity_id < 0
        ):
            raise ValueError(f"entity_id must be an integer >= 0 or null, got {entity_id!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": self.path,
            "kind": self.kind,
            "player_key": self.player_key,
            "entity_id": self.entity_id,
        }


@dataclass(frozen=True)
class MatchReport:
    """Machine-readable match report. Units stay meters and meters per second."""

    run_id: str
    video_path: str
    video_width: int
    video_height: int
    video_fps: float
    video_duration_sec: float
    window: AnalysisWindow
    calibration: ReportCalibrationCounts
    totals: ReportTotals
    players: tuple[ReportPlayer, ...] = ()
    heatmaps: tuple[ReportHeatmap, ...] = ()
    notes: tuple[str, ...] = ()
    pitch_length_m: float | None = None
    pitch_width_m: float | None = None
    min_speed_samples: int = 4
    min_path_duration_sec: float = 1.0
    distance_unit: str = DISTANCE_UNIT
    speed_unit: str = SPEED_UNIT

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError(f"run_id must be a non-empty string, got {self.run_id!r}.")
        if not isinstance(self.video_path, str) or not self.video_path.strip():
            raise ValueError(f"video_path must be a non-empty string, got {self.video_path!r}.")
        if self.distance_unit != DISTANCE_UNIT or self.speed_unit != SPEED_UNIT:
            raise ValueError(
                "The match report must use meters and meters per second "
                f"(distance_unit={DISTANCE_UNIT!r}, speed_unit={SPEED_UNIT!r})."
            )
        for name in ("video_width", "video_height"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be an integer > 0, got {value!r}.")
        for name in ("video_fps", "video_duration_sec", "min_path_duration_sec"):
            value = getattr(self, name)
            number = _non_negative(value, name)
            if number is None or number <= 0:
                raise ValueError(f"{name} must be > 0, got {value!r}.")
            object.__setattr__(self, name, number)
        if isinstance(self.min_speed_samples, bool) or not isinstance(self.min_speed_samples, int):
            raise ValueError(f"min_speed_samples must be an integer >= 2, got {self.min_speed_samples!r}.")
        if self.min_speed_samples < 2:
            raise ValueError(f"min_speed_samples must be >= 2, got {self.min_speed_samples}.")
        if not isinstance(self.window, AnalysisWindow):
            raise TypeError(f"window must be an AnalysisWindow, got {type(self.window)!r}.")
        if not isinstance(self.calibration, ReportCalibrationCounts):
            raise TypeError(
                f"calibration must be ReportCalibrationCounts, got {type(self.calibration)!r}."
            )
        if not isinstance(self.totals, ReportTotals):
            raise TypeError(f"totals must be ReportTotals, got {type(self.totals)!r}.")
        players = tuple(self.players)
        for player in players:
            if not isinstance(player, ReportPlayer):
                raise TypeError(f"players must contain ReportPlayer values, got {type(player)!r}.")
        heatmaps = tuple(self.heatmaps)
        for heatmap in heatmaps:
            if not isinstance(heatmap, ReportHeatmap):
                raise TypeError(f"heatmaps must contain ReportHeatmap values, got {type(heatmap)!r}.")
        notes = tuple(self.notes)
        for note in notes:
            if not isinstance(note, str) or not note.strip():
                raise ValueError(f"report notes must be non-empty strings, got {note!r}.")
        if not notes:
            raise ValueError("report notes must explain units and the null-distance contract.")
        expected = derive_report_totals(players)
        if expected != self.totals:
            raise ValueError(
                "Report totals do not match the player rows. "
                "Unknown distances must stay out of the sum."
            )
        length = _non_negative(self.pitch_length_m, "pitch_length_m")
        width = _non_negative(self.pitch_width_m, "pitch_width_m")
        if (length is None) != (width is None):
            raise ValueError("pitch_length_m and pitch_width_m must both be set or both be null.")
        if length is not None and length <= 0:
            raise ValueError(f"pitch_length_m must be > 0 when set, got {length}.")
        if width is not None and width <= 0:
            raise ValueError(f"pitch_width_m must be > 0 when set, got {width}.")
        object.__setattr__(self, "run_id", self.run_id.strip())
        object.__setattr__(self, "video_path", self.video_path.strip())
        object.__setattr__(self, "players", players)
        object.__setattr__(self, "heatmaps", heatmaps)
        object.__setattr__(self, "notes", notes)
        object.__setattr__(self, "pitch_length_m", length)
        object.__setattr__(self, "pitch_width_m", width)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "distance_unit": self.distance_unit,
            "speed_unit": self.speed_unit,
            "run_id": self.run_id,
            "video": {
                "path": self.video_path,
                "width": self.video_width,
                "height": self.video_height,
                "fps": self.video_fps,
                "duration_sec": self.video_duration_sec,
            },
            "window": self.window.to_dict(),
            "pitch_length_m": self.pitch_length_m,
            "pitch_width_m": self.pitch_width_m,
            "speed_caution_rule": {
                "min_path_duration_sec": self.min_path_duration_sec,
                "min_samples": self.min_speed_samples,
                "rewrites_speed": False,
            },
            "totals": self.totals.to_dict(),
            "calibration": self.calibration.to_dict(),
            "heatmaps": [heatmap.to_dict() for heatmap in self.heatmaps],
            "players": [player.to_dict() for player in self.players],
            "sources": {
                "metrics_summary": "metrics_summary.json",
                "players_summary": "players_summary.csv",
                "tracks": "tracks.jsonl",
                "identities": "identities.json",
                "calibration": "calibration.json",
                "heatmaps": "heatmaps/index.json",
            },
            "notes": list(self.notes),
        }
