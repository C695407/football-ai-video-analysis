"""File contracts shared by every match-analysis run.

Detection boxes are image pixels. Pitch positions, distance, and speed are
meters and meters per second. They stay null until a shot is calibrated.
Nothing in this module invents a jersey number or a calibrated coordinate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

STAGE_NAMES: tuple[str, ...] = (
    "detect",
    "track",
    "jersey_ocr",
    "calibrate",
    "metrics",
    "report",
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
    ``entity_id``. ``sprint_distance_m`` is null when distance itself is null.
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
