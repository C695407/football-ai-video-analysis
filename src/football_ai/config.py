"""Typed run configuration loaded from YAML and overridden by the CLI.

The default configuration does not name a video. Callers pass a path at
runtime so any broadcast file can be analyzed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

from football_ai.errors import ConfigError
from football_ai.schemas import STAGE_NAMES

DEVICES: frozenset[str] = frozenset({"auto", "cpu", "cuda"})
DETECTION_BACKENDS: frozenset[str] = frozenset({"ultralytics"})
# ``rapidocr`` is the optional ONNX reader. ``noop`` returns no digits so a run
# can still write identities. Another recognizer implements JerseyOCRBackend.
JERSEY_BACKENDS: frozenset[str] = frozenset({"rapidocr", "noop"})

# COCO names used by official YOLO checkpoints, plus the classes a custom
# football model is expected to emit. Values are the labels written to
# detections.jsonl. Unmapped model classes are dropped at inference time.
DEFAULT_CLASS_MAP: dict[str, str] = {
    "person": "player",
    "sports ball": "ball",
    "player": "player",
    "goalkeeper": "goalkeeper",
    "referee": "referee",
    "ball": "ball",
}

_TOP_LEVEL_KEYS = frozenset(
    {
        "input",
        "output",
        "runtime",
        "stages",
        "detection",
        "roles",
        "tracking",
        "jersey_ocr",
        "calibration",
        "metrics",
        "report",
        "quality",
    }
)
_INPUT_KEYS = frozenset({"video_path", "start_sec", "duration_sec"})
_OUTPUT_KEYS = frozenset({"directory"})
_RUNTIME_KEYS = frozenset({"device", "fp16", "max_vram_gb"})
_STAGE_KEYS = frozenset(STAGE_NAMES)
_DETECTION_KEYS = frozenset(
    {
        "backend",
        "model",
        "weights_dir",
        "conf_threshold",
        "iou_threshold",
        "imgsz",
        "batch_size",
        "frame_stride",
        "max_frames",
        "save_annotated_video",
        "class_map",
    }
)
_ROLES_KEYS = frozenset(
    {
        "team_similarity_thresh",
        "min_feature_boxes",
        "end_zone_fraction",
        "link_iou",
    }
)
_TRACKING_KEYS = frozenset(
    {
        "track_high_thresh",
        "track_low_thresh",
        "new_track_thresh",
        "ball_new_track_thresh",
        "match_thresh",
        "track_buffer",
        "shot_cut_enabled",
        "shot_cut_hist_thresh",
        "shot_cut_min_gap_frames",
        "reid_enabled",
        "reid_similarity_thresh",
        "team_clustering_enabled",
        "max_reid_gallery_per_track",
        "save_annotated_video",
    }
)
_JERSEY_KEYS = frozenset(
    {
        "backend",
        "torso_y_start",
        "torso_y_end",
        "torso_x_margin",
        "min_crop_width",
        "min_crop_height",
        "min_track_confidence",
        "max_crops_per_track",
        "upscale_min_height",
        "min_number",
        "max_number",
        "min_ocr_confidence",
        "min_votes",
        "min_vote_ratio",
        "merge_same_team_jersey",
        "save_annotated_video",
    }
)
_CALIBRATION_KEYS = frozenset(
    {
        "pitch_length_m",
        "pitch_width_m",
        "quality_threshold",
        "ambiguity_margin",
        "line_tolerance_m",
        "max_median_error_m",
        "max_outside_m",
        "min_white_pixels",
        "min_inliers",
        "max_frames_per_shot",
        "max_image_side",
        "min_line_length_ratio",
        "min_transverse_span_m",
        "same_solution_tol_m",
        "project_ball",
        "white_min",
        "white_spread_max",
        "grass_green_margin",
        "grass_green_min",
        "save_annotated_video",
    }
)
_METRICS_KEYS = frozenset(
    {
        "smooth_window",
        "smooth_polyorder",
        "max_gap_sec",
        "max_step_speed_mps",
        "sprint_speed_mps",
        "sprint_min_duration_sec",
        "heatmap_bins_x",
        "heatmap_bins_y",
        "heatmap_sigma_bins",
        "heatmap_scale",
        "save_annotated_video",
    }
)
_REPORT_KEYS = frozenset({"min_speed_samples"})
_QUALITY_KEYS = frozenset({"short_visible_track_sec"})


@dataclass(frozen=True)
class InputConfig:
    """Where the broadcast video comes from and which slice to analyze."""

    video_path: Path | None = None
    start_sec: float = 0.0
    duration_sec: float | None = None


@dataclass(frozen=True)
class OutputConfig:
    """Parent directory for run folders. Each run adds its own subdirectory."""

    directory: Path = Path("outputs")


@dataclass(frozen=True)
class RuntimeConfig:
    """Hardware budget for detection and later inference stages.

    Defaults target an RTX 5060 Laptop with 8 GB of VRAM: automatic device
    selection, FP16 on CUDA, and an 8 GB ceiling. ``device: auto`` uses CUDA
    when it is available and otherwise falls back to CPU with FP32.
    """

    device: str = "auto"
    fp16: bool = True
    max_vram_gb: float = 8.0


@dataclass(frozen=True)
class DetectionConfig:
    """Player and ball detector settings. No video path lives here.

    ``model`` is a Ultralytics model name (``yolo11s.pt``) or a local weight
    file. Official names are resolved by Ultralytics at runtime and are not
    committed. A file under ``weights_dir`` with the same filename wins.
    ``class_map`` accepts COCO names and custom football-model names.
    """

    backend: str = "ultralytics"
    model: str = "yolo11s.pt"
    weights_dir: Path = Path("weights")
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    imgsz: int = 960
    batch_size: int = 8
    frame_stride: int = 1
    max_frames: int | None = None
    save_annotated_video: bool = False
    class_map: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_CLASS_MAP))


@dataclass(frozen=True)
class RolesConfig:
    """Shirt-color and formation rules that separate roles after detection.

    The default detector labels every person as a player. A shirt that matches
    one of the two team colors stays a player. A shirt that matches neither
    team is a goalkeeper near either end of the visible formation, a referee
    inside that formation, or sideline staff outside it. When the two team
    colors cannot be separated, labels stay as the detector wrote them.
    """

    team_similarity_thresh: float = 0.62
    min_feature_boxes: int = 8
    end_zone_fraction: float = 0.18
    link_iou: float = 0.30


@dataclass(frozen=True)
class TrackingConfig:
    """Within-shot tracking, shot cuts, and cross-shot appearance.

    Thresholds are not tied to one video. ``track_buffer`` is a count of
    source frames, so a short occlusion keeps the same ``track_id``. Shot-cut
    and Re-ID settings are used only when the corresponding flag is true.
    ``save_annotated_video`` writes ``annotated_tracks.mp4`` beside the run.
    """

    track_high_thresh: float = 0.5
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.55
    # Broadcast ball boxes often land around 0.27–0.49. They must not use the
    # player spawn threshold, or a visible ball never starts a track.
    ball_new_track_thresh: float = 0.25
    match_thresh: float = 0.3
    track_buffer: int = 30
    shot_cut_enabled: bool = True
    shot_cut_hist_thresh: float = 0.45
    shot_cut_min_gap_frames: int = 10
    reid_enabled: bool = True
    reid_similarity_thresh: float = 0.72
    team_clustering_enabled: bool = True
    max_reid_gallery_per_track: int = 5
    save_annotated_video: bool = False


@dataclass(frozen=True)
class JerseyOCRConfig:
    """Torso crops, digit reading, multi-frame voting, and identity merge.

    Nothing here names a video, a club, or a match. ``backend: rapidocr`` reads
    digits only when the optional OCR extra is installed. ``noop`` writes
    identities with a null jersey number. A later PARSeq (or other) reader
    plugs in behind ``JerseyOCRBackend`` without changing this mapping.
    """

    backend: str = "rapidocr"
    torso_y_start: float = 0.12
    torso_y_end: float = 0.58
    torso_x_margin: float = 0.12
    min_crop_width: int = 14
    min_crop_height: int = 20
    min_track_confidence: float = 0.35
    max_crops_per_track: int = 12
    upscale_min_height: int = 64
    min_number: int = 1
    max_number: int = 99
    min_ocr_confidence: float = 0.45
    min_votes: int = 2
    min_vote_ratio: float = 0.5
    merge_same_team_jersey: bool = True
    save_annotated_video: bool = False


@dataclass(frozen=True)
class CalibrationConfig:
    """Pixel-to-meter homography. Dimensions are a generic pitch, not one stadium.

    A shot is valid only when white pitch lines support one homography well
    enough. A close-up, a failed fit, or two equally good scales stay invalid
    and leave ``pitch_x_m`` / ``pitch_y_m`` null. The previous shot's matrix
    is never reused.
    """

    pitch_length_m: float = 105.0
    pitch_width_m: float = 68.0
    quality_threshold: float = 0.55
    ambiguity_margin: float = 0.08
    line_tolerance_m: float = 0.8
    max_median_error_m: float = 1.5
    max_outside_m: float = 3.0
    min_white_pixels: int = 80
    min_inliers: int = 40
    max_frames_per_shot: int = 8
    max_image_side: int = 640
    min_line_length_ratio: float = 0.08
    min_transverse_span_m: float = 12.0
    same_solution_tol_m: float = 1.0
    project_ball: bool = True
    white_min: int = 170
    white_spread_max: int = 55
    grass_green_margin: int = 12
    grass_green_min: int = 40
    save_annotated_video: bool = False


@dataclass(frozen=True)
class MetricsConfig:
    """Distance, speed, sprints, and pitch-plane heatmaps, all in meters.

    ``smooth_window`` is an odd Savitzky-Golay length in samples. Short tracks
    shrink it. A sprint is ``sprint_speed_mps`` for at least
    ``sprint_min_duration_sec``. A single step faster than
    ``max_step_speed_mps`` is not running: that step is left out of distance
    and max speed. Heatmap bins tile the configured pitch, not the image.
    """

    smooth_window: int = 7
    smooth_polyorder: int = 2
    max_gap_sec: float = 0.5
    # 20 m/s is 72 km/h, above a human sprint, so a real sprint remains and a
    # tracking jump does not. It is not sprint_speed_mps.
    max_step_speed_mps: float = 20.0
    sprint_speed_mps: float = 7.0
    sprint_min_duration_sec: float = 1.0
    heatmap_bins_x: int = 105
    heatmap_bins_y: int = 68
    heatmap_sigma_bins: float = 1.25
    heatmap_scale: int = 4
    save_annotated_video: bool = False


@dataclass(frozen=True)
class ReportConfig:
    """How the match report flags a max speed. The speed value is not rewritten.

    A finite max speed is shown with a caution when its supporting calibrated
    path is shorter than ``metrics.sprint_min_duration_sec`` or contains fewer
    than ``min_speed_samples`` samples. The threshold is generic: it is not a
    match, a stadium, or a clip.
    """

    min_speed_samples: int = 4


@dataclass(frozen=True)
class QualityConfig:
    """Thresholds that belong only to the per-match quality report.

    ``short_visible_track_sec`` flags a player who already has meter
    coordinates but was visible for less than this many seconds. ``None``
    leaves that warning off. It is not ``metrics.sprint_min_duration_sec`` and
    not ``report.min_speed_samples``. Players with no calibrated frames stay
    in the no-coordinate count instead.
    """

    short_visible_track_sec: float | None = None


@dataclass(frozen=True)
class StageToggles:
    """Which later-phase stages a run should attempt."""

    detect: bool = True
    roles: bool = True
    track: bool = True
    jersey_ocr: bool = True
    calibrate: bool = True
    metrics: bool = True
    report: bool = True
    quality: bool = True
    export_tracks: bool = True

    def is_enabled(self, name: str) -> bool:
        if name not in STAGE_NAMES:
            raise ConfigError(f"Unknown stage {name!r}. Expected one of: {', '.join(STAGE_NAMES)}.")
        return bool(getattr(self, name))


@dataclass(frozen=True)
class RunConfig:
    """Complete configuration for one ``football-ai run`` invocation."""

    input: InputConfig = field(default_factory=InputConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    stages: StageToggles = field(default_factory=StageToggles)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    roles: RolesConfig = field(default_factory=RolesConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    jersey_ocr: JerseyOCRConfig = field(default_factory=JerseyOCRConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    report: ReportConfig = field(default_factory=ReportConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)


def default_config() -> RunConfig:
    """Return the built-in defaults mirrored by ``configs/default.yaml``."""

    return RunConfig()


def load_config(path: str | Path) -> RunConfig:
    """Load a YAML config file. Missing sections keep the built-in defaults."""

    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(
            f"Config file not found: {config_path}. "
            "Pass an existing YAML file via --config, or run from the repository root "
            "so configs/default.yaml can be found."
        )
    try:
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"Could not read config file {config_path}. ({exc})") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(
            f"Could not parse YAML config {config_path}: {exc}. "
            "Fix the file or pass a different --config path."
        ) from exc
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise ConfigError(f"Config file {config_path} must contain a YAML mapping at the top level.")
    config = config_from_mapping(loaded)
    validate_config(config)
    return config


def config_from_mapping(data: dict[str, object]) -> RunConfig:
    """Build a :class:`RunConfig` from a plain mapping, rejecting unknown keys."""

    unknown = sorted(set(data) - _TOP_LEVEL_KEYS)
    if unknown:
        raise ConfigError(
            "Unknown config key(s): "
            + ", ".join(unknown)
            + ". Allowed keys: "
            + ", ".join(sorted(_TOP_LEVEL_KEYS))
            + "."
        )
    base = RunConfig()
    input_data = _section(data, "input", _INPUT_KEYS)
    output_data = _section(data, "output", _OUTPUT_KEYS)
    runtime_data = _section(data, "runtime", _RUNTIME_KEYS)
    stage_data = _section(data, "stages", _STAGE_KEYS)
    detection_data = _section(data, "detection", _DETECTION_KEYS)
    roles_data = _section(data, "roles", _ROLES_KEYS)
    tracking_data = _section(data, "tracking", _TRACKING_KEYS)
    jersey_data = _section(data, "jersey_ocr", _JERSEY_KEYS)
    calibration_data = _section(data, "calibration", _CALIBRATION_KEYS)
    metrics_data = _section(data, "metrics", _METRICS_KEYS)
    report_data = _section(data, "report", _REPORT_KEYS)
    quality_data = _section(data, "quality", _QUALITY_KEYS)

    input_config = base.input
    if "video_path" in input_data:
        input_config = replace(input_config, video_path=_as_optional_path(input_data["video_path"]))
    if "start_sec" in input_data:
        input_config = replace(input_config, start_sec=_as_float(input_data["start_sec"], "input.start_sec"))
    if "duration_sec" in input_data:
        input_config = replace(
            input_config,
            duration_sec=_as_optional_float(input_data["duration_sec"], "input.duration_sec"),
        )

    output_config = base.output
    if "directory" in output_data:
        directory = output_data["directory"]
        if not isinstance(directory, str) or not directory.strip():
            raise ConfigError(
                "output.directory must be a non-empty path string, "
                f"got {directory!r}."
            )
        output_config = replace(output_config, directory=Path(directory.strip()))

    runtime_config = base.runtime
    if "device" in runtime_data:
        device = runtime_data["device"]
        if not isinstance(device, str):
            raise ConfigError(f"runtime.device must be a string, got {device!r}.")
        runtime_config = replace(runtime_config, device=device.strip())
    if "fp16" in runtime_data:
        runtime_config = replace(runtime_config, fp16=_as_bool(runtime_data["fp16"], "runtime.fp16"))
    if "max_vram_gb" in runtime_data:
        runtime_config = replace(
            runtime_config,
            max_vram_gb=_as_float(runtime_data["max_vram_gb"], "runtime.max_vram_gb"),
        )

    stage_values = {name: getattr(base.stages, name) for name in STAGE_NAMES}
    for name in STAGE_NAMES:
        if name in stage_data:
            stage_values[name] = _as_bool(stage_data[name], f"stages.{name}")
    stages = StageToggles(**stage_values)
    detection_config = _detection_from_section(base.detection, detection_data)
    roles_config = _roles_from_section(base.roles, roles_data)
    tracking_config = _tracking_from_section(base.tracking, tracking_data)
    jersey_config = _jersey_from_section(base.jersey_ocr, jersey_data)
    calibration_config = _calibration_from_section(base.calibration, calibration_data)
    metrics_config = _metrics_from_section(base.metrics, metrics_data)
    report_config = _report_from_section(base.report, report_data)
    quality_config = _quality_from_section(base.quality, quality_data)
    return RunConfig(
        input=input_config,
        output=output_config,
        runtime=runtime_config,
        stages=stages,
        detection=detection_config,
        roles=roles_config,
        tracking=tracking_config,
        jersey_ocr=jersey_config,
        calibration=calibration_config,
        metrics=metrics_config,
        report=report_config,
        quality=quality_config,
    )


def apply_cli_overrides(
    config: RunConfig,
    *,
    video_path: str | None = None,
    start_sec: float | None = None,
    duration_sec: float | None = None,
    model: str | None = None,
    frame_stride: int | None = None,
    max_frames: int | None = None,
    save_annotated: bool | None = None,
    device: str | None = None,
) -> RunConfig:
    """Override fields that were explicitly passed on the command line.

    ``None`` means the flag was omitted, so the YAML or default value is kept.
    ``--output`` is not applied here: it selects the run directory itself,
    while ``output.directory`` is only the parent used when ``--output`` is omitted.
    """

    input_config = config.input
    if video_path is not None:
        input_config = replace(input_config, video_path=_as_optional_path(video_path, allow_empty=False))
    if start_sec is not None:
        input_config = replace(input_config, start_sec=_as_float(start_sec, "--start"))
    if duration_sec is not None:
        input_config = replace(input_config, duration_sec=_as_optional_float(duration_sec, "--duration"))

    runtime_config = config.runtime
    if device is not None:
        if not isinstance(device, str):
            raise ConfigError(f"--device must be a string, got {device!r}.")
        runtime_config = replace(runtime_config, device=device.strip())

    detection_config = config.detection
    if model is not None:
        detection_config = replace(detection_config, model=_as_nonempty_string(model, "--model"))
    if frame_stride is not None:
        detection_config = replace(
            detection_config,
            frame_stride=_as_positive_int(frame_stride, "--frame-stride"),
        )
    if max_frames is not None:
        detection_config = replace(
            detection_config,
            max_frames=_as_positive_int(max_frames, "--max-frames"),
        )
    tracking_config = config.tracking
    jersey_config = config.jersey_ocr
    calibration_config = config.calibration
    metrics_config = config.metrics
    if save_annotated is not None:
        if not isinstance(save_annotated, bool):
            raise ConfigError(f"--save-annotated must be a boolean, got {save_annotated!r}.")
        detection_config = replace(detection_config, save_annotated_video=save_annotated)
        tracking_config = replace(tracking_config, save_annotated_video=save_annotated)
        jersey_config = replace(jersey_config, save_annotated_video=save_annotated)
        calibration_config = replace(calibration_config, save_annotated_video=save_annotated)
        metrics_config = replace(metrics_config, save_annotated_video=save_annotated)
    return replace(
        config,
        input=input_config,
        runtime=runtime_config,
        detection=detection_config,
        tracking=tracking_config,
        jersey_ocr=jersey_config,
        calibration=calibration_config,
        metrics=metrics_config,
    )


def validate_config(config: RunConfig, *, require_video: bool = False) -> None:
    """Raise :class:`ConfigError` when a value cannot be used for a run."""

    if require_video and config.input.video_path is None:
        raise ConfigError(
            "No input video. Pass --video <path> or set input.video_path in the YAML config. "
            "Do not hardcode a video path in the repository."
        )
    if config.input.start_sec < 0:
        raise ConfigError(
            f"input.start_sec must be >= 0, got {config.input.start_sec}. "
            "Time is measured in seconds from the start of the video."
        )
    if config.input.duration_sec is not None and config.input.duration_sec <= 0:
        raise ConfigError(
            f"input.duration_sec must be > 0 when set, got {config.input.duration_sec}. "
            "Use null or omit --duration to analyze through the end of the video."
        )
    if config.runtime.device not in DEVICES:
        allowed = ", ".join(sorted(DEVICES))
        raise ConfigError(
            f"runtime.device must be one of {allowed}, got {config.runtime.device!r}."
        )
    if not isinstance(config.runtime.fp16, bool):
        raise ConfigError(f"runtime.fp16 must be a boolean, got {config.runtime.fp16!r}.")
    if (
        isinstance(config.runtime.max_vram_gb, bool)
        or not isinstance(config.runtime.max_vram_gb, (int, float))
        or not math.isfinite(config.runtime.max_vram_gb)
        or config.runtime.max_vram_gb <= 0
    ):
        raise ConfigError(
            f"runtime.max_vram_gb must be a finite number > 0, got {config.runtime.max_vram_gb!r}."
        )
    if not isinstance(config.output.directory, Path):
        raise ConfigError("output.directory must be a path.")
    if not str(config.output.directory).strip():
        raise ConfigError("output.directory must not be empty.")
    _validate_detection(config.detection)
    _validate_roles(config.roles)
    _validate_tracking(config.tracking)
    _validate_jersey(config.jersey_ocr)
    _validate_calibration(config.calibration)
    _validate_metrics(config.metrics)
    _validate_report(config.report)
    _validate_quality(config.quality)


def resolve_config_path(explicit: str | None, *, cwd: Path | None = None) -> Path | None:
    """Find the YAML file for this invocation.

    An explicit ``--config`` must exist. When the flag is omitted, use
    ``configs/default.yaml`` under ``cwd`` if that file is present, otherwise
    ``None`` so the caller can use :func:`default_config`.
    """

    root = Path.cwd() if cwd is None else cwd
    if explicit is not None:
        path = Path(explicit)
        if not path.is_absolute():
            path = root / path
        if not path.is_file():
            raise ConfigError(
                f"Config file not found: {explicit}. "
                "Pass an existing YAML file via --config."
            )
        return path
    default_path = root / "configs" / "default.yaml"
    if default_path.is_file():
        return default_path
    return None


def _section(data: dict[str, object], key: str, allowed: frozenset[str]) -> dict[str, object]:
    raw = data.get(key, {})
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{key} must be a mapping, got {type(raw).__name__}.")
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ConfigError(
            f"Unknown {key} key(s): "
            + ", ".join(str(name) for name in unknown)
            + ". Allowed keys: "
            + ", ".join(sorted(allowed))
            + "."
        )
    return raw


def _as_bool(value: object, label: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ConfigError(f"{label} must be a boolean (true or false), got {value!r}.")


def _as_float(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{label} must be a number, got {value!r}.")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigError(f"{label} must be a finite number, got {value!r}.")
    return number


def _as_optional_float(value: object, label: str) -> float | None:
    if value is None:
        return None
    return _as_float(value, label)


def _detection_from_section(base: DetectionConfig, data: dict[str, object]) -> DetectionConfig:
    config = base
    if "backend" in data:
        config = replace(config, backend=_as_nonempty_string(data["backend"], "detection.backend"))
    if "model" in data:
        config = replace(config, model=_as_nonempty_string(data["model"], "detection.model"))
    if "weights_dir" in data:
        config = replace(config, weights_dir=_as_directory(data["weights_dir"], "detection.weights_dir"))
    if "conf_threshold" in data:
        config = replace(
            config,
            conf_threshold=_as_unit_interval(data["conf_threshold"], "detection.conf_threshold"),
        )
    if "iou_threshold" in data:
        config = replace(
            config,
            iou_threshold=_as_unit_interval(data["iou_threshold"], "detection.iou_threshold"),
        )
    if "imgsz" in data:
        config = replace(config, imgsz=_as_positive_int(data["imgsz"], "detection.imgsz"))
    if "batch_size" in data:
        config = replace(config, batch_size=_as_positive_int(data["batch_size"], "detection.batch_size"))
    if "frame_stride" in data:
        config = replace(
            config,
            frame_stride=_as_positive_int(data["frame_stride"], "detection.frame_stride"),
        )
    if "max_frames" in data:
        config = replace(
            config,
            max_frames=_as_optional_positive_int(data["max_frames"], "detection.max_frames"),
        )
    if "save_annotated_video" in data:
        config = replace(
            config,
            save_annotated_video=_as_bool(data["save_annotated_video"], "detection.save_annotated_video"),
        )
    if "class_map" in data:
        config = replace(config, class_map=_as_class_map(data["class_map"]))
    return config


def _validate_detection(detection: DetectionConfig) -> None:
    if detection.backend not in DETECTION_BACKENDS:
        allowed = ", ".join(sorted(DETECTION_BACKENDS))
        raise ConfigError(
            f"detection.backend must be one of {allowed}, got {detection.backend!r}. "
            "The detector interface can grow another backend later; this phase ships ultralytics."
        )
    if not isinstance(detection.model, str) or not detection.model.strip():
        raise ConfigError(
            "detection.model must be a non-empty model name or weight-file path, "
            f"got {detection.model!r}."
        )
    if not isinstance(detection.weights_dir, Path) or not str(detection.weights_dir).strip():
        raise ConfigError("detection.weights_dir must be a non-empty directory path.")
    _as_unit_interval(detection.conf_threshold, "detection.conf_threshold")
    _as_unit_interval(detection.iou_threshold, "detection.iou_threshold")
    imgsz = _as_positive_int(detection.imgsz, "detection.imgsz")
    if imgsz < 32:
        raise ConfigError(
            f"detection.imgsz must be >= 32, got {detection.imgsz}. "
            "960 is the default for an 8 GB GPU running yolo11s in FP16."
        )
    _as_positive_int(detection.batch_size, "detection.batch_size")
    _as_positive_int(detection.frame_stride, "detection.frame_stride")
    if detection.max_frames is not None:
        _as_positive_int(detection.max_frames, "detection.max_frames")
    if not isinstance(detection.save_annotated_video, bool):
        raise ConfigError(
            "detection.save_annotated_video must be a boolean, "
            f"got {detection.save_annotated_video!r}."
        )
    if not isinstance(detection.class_map, dict) or not detection.class_map:
        raise ConfigError(
            "detection.class_map must be a non-empty mapping of model class names "
            "to output labels (for example person: player)."
        )
    _as_class_map(detection.class_map)


def _roles_from_section(base: RolesConfig, data: dict[str, object]) -> RolesConfig:
    config = base
    if "team_similarity_thresh" in data:
        config = replace(
            config,
            team_similarity_thresh=_as_unit_interval(
                data["team_similarity_thresh"],
                "roles.team_similarity_thresh",
            ),
        )
    if "min_feature_boxes" in data:
        config = replace(
            config,
            min_feature_boxes=_as_positive_int(data["min_feature_boxes"], "roles.min_feature_boxes"),
        )
    if "end_zone_fraction" in data:
        config = replace(
            config,
            end_zone_fraction=_as_unit_interval(data["end_zone_fraction"], "roles.end_zone_fraction"),
        )
    if "link_iou" in data:
        config = replace(config, link_iou=_as_unit_interval(data["link_iou"], "roles.link_iou"))
    return config


def _validate_roles(roles: RolesConfig) -> None:
    thresh = _as_unit_interval(roles.team_similarity_thresh, "roles.team_similarity_thresh")
    if thresh <= 0.0:
        raise ConfigError(f"roles.team_similarity_thresh must be > 0, got {roles.team_similarity_thresh!r}.")
    boxes = _as_positive_int(roles.min_feature_boxes, "roles.min_feature_boxes")
    if boxes < 2:
        raise ConfigError(f"roles.min_feature_boxes must be >= 2, got {roles.min_feature_boxes}.")
    fraction = _as_unit_interval(roles.end_zone_fraction, "roles.end_zone_fraction")
    if not 0.0 < fraction <= 0.5:
        raise ConfigError(
            f"roles.end_zone_fraction must be greater than 0 and at most 0.5, got {roles.end_zone_fraction!r}."
        )
    iou = _as_unit_interval(roles.link_iou, "roles.link_iou")
    if iou <= 0.0:
        raise ConfigError(f"roles.link_iou must be > 0, got {roles.link_iou!r}.")


def _tracking_from_section(base: TrackingConfig, data: dict[str, object]) -> TrackingConfig:
    config = base
    if "track_high_thresh" in data:
        config = replace(
            config,
            track_high_thresh=_as_unit_interval(data["track_high_thresh"], "tracking.track_high_thresh"),
        )
    if "track_low_thresh" in data:
        config = replace(
            config,
            track_low_thresh=_as_unit_interval(data["track_low_thresh"], "tracking.track_low_thresh"),
        )
    if "new_track_thresh" in data:
        config = replace(
            config,
            new_track_thresh=_as_unit_interval(data["new_track_thresh"], "tracking.new_track_thresh"),
        )
    if "ball_new_track_thresh" in data:
        config = replace(
            config,
            ball_new_track_thresh=_as_unit_interval(
                data["ball_new_track_thresh"],
                "tracking.ball_new_track_thresh",
            ),
        )
    if "match_thresh" in data:
        config = replace(
            config,
            match_thresh=_as_unit_interval(data["match_thresh"], "tracking.match_thresh"),
        )
    if "track_buffer" in data:
        config = replace(
            config,
            track_buffer=_as_non_negative_int(data["track_buffer"], "tracking.track_buffer"),
        )
    if "shot_cut_enabled" in data:
        config = replace(
            config,
            shot_cut_enabled=_as_bool(data["shot_cut_enabled"], "tracking.shot_cut_enabled"),
        )
    if "shot_cut_hist_thresh" in data:
        config = replace(
            config,
            shot_cut_hist_thresh=_as_unit_interval(
                data["shot_cut_hist_thresh"],
                "tracking.shot_cut_hist_thresh",
            ),
        )
    if "shot_cut_min_gap_frames" in data:
        config = replace(
            config,
            shot_cut_min_gap_frames=_as_positive_int(
                data["shot_cut_min_gap_frames"],
                "tracking.shot_cut_min_gap_frames",
            ),
        )
    if "reid_enabled" in data:
        config = replace(config, reid_enabled=_as_bool(data["reid_enabled"], "tracking.reid_enabled"))
    if "reid_similarity_thresh" in data:
        config = replace(
            config,
            reid_similarity_thresh=_as_unit_interval(
                data["reid_similarity_thresh"],
                "tracking.reid_similarity_thresh",
            ),
        )
    if "team_clustering_enabled" in data:
        config = replace(
            config,
            team_clustering_enabled=_as_bool(
                data["team_clustering_enabled"],
                "tracking.team_clustering_enabled",
            ),
        )
    if "max_reid_gallery_per_track" in data:
        config = replace(
            config,
            max_reid_gallery_per_track=_as_positive_int(
                data["max_reid_gallery_per_track"],
                "tracking.max_reid_gallery_per_track",
            ),
        )
    if "save_annotated_video" in data:
        config = replace(
            config,
            save_annotated_video=_as_bool(data["save_annotated_video"], "tracking.save_annotated_video"),
        )
    return config


def _validate_tracking(tracking: TrackingConfig) -> None:
    _as_unit_interval(tracking.track_high_thresh, "tracking.track_high_thresh")
    _as_unit_interval(tracking.track_low_thresh, "tracking.track_low_thresh")
    _as_unit_interval(tracking.new_track_thresh, "tracking.new_track_thresh")
    ball_new = _as_unit_interval(tracking.ball_new_track_thresh, "tracking.ball_new_track_thresh")
    match_thresh = _as_unit_interval(tracking.match_thresh, "tracking.match_thresh")
    if match_thresh <= 0:
        raise ConfigError(
            "tracking.match_thresh must be > 0 and <= 1, "
            f"got {tracking.match_thresh}. It is the minimum IoU that links a box to a track."
        )
    if tracking.track_low_thresh > tracking.track_high_thresh:
        raise ConfigError(
            "tracking.track_low_thresh must be <= tracking.track_high_thresh, "
            f"got low={tracking.track_low_thresh} and high={tracking.track_high_thresh}."
        )
    if ball_new < tracking.track_low_thresh:
        raise ConfigError(
            "tracking.ball_new_track_thresh must be >= tracking.track_low_thresh, "
            f"got ball={tracking.ball_new_track_thresh} and low={tracking.track_low_thresh}. "
            "Boxes below track_low_thresh are dropped before a ball track can start."
        )
    _as_non_negative_int(tracking.track_buffer, "tracking.track_buffer")
    if not isinstance(tracking.shot_cut_enabled, bool):
        raise ConfigError(
            f"tracking.shot_cut_enabled must be a boolean, got {tracking.shot_cut_enabled!r}."
        )
    _as_unit_interval(tracking.shot_cut_hist_thresh, "tracking.shot_cut_hist_thresh")
    _as_positive_int(tracking.shot_cut_min_gap_frames, "tracking.shot_cut_min_gap_frames")
    if not isinstance(tracking.reid_enabled, bool):
        raise ConfigError(f"tracking.reid_enabled must be a boolean, got {tracking.reid_enabled!r}.")
    _as_unit_interval(tracking.reid_similarity_thresh, "tracking.reid_similarity_thresh")
    if not isinstance(tracking.team_clustering_enabled, bool):
        raise ConfigError(
            "tracking.team_clustering_enabled must be a boolean, "
            f"got {tracking.team_clustering_enabled!r}."
        )
    _as_positive_int(tracking.max_reid_gallery_per_track, "tracking.max_reid_gallery_per_track")
    if not isinstance(tracking.save_annotated_video, bool):
        raise ConfigError(
            "tracking.save_annotated_video must be a boolean, "
            f"got {tracking.save_annotated_video!r}."
        )


def _jersey_from_section(base: JerseyOCRConfig, data: dict[str, object]) -> JerseyOCRConfig:
    config = base
    if "backend" in data:
        config = replace(config, backend=_as_nonempty_string(data["backend"], "jersey_ocr.backend"))
    if "torso_y_start" in data:
        config = replace(
            config,
            torso_y_start=_as_unit_interval(data["torso_y_start"], "jersey_ocr.torso_y_start"),
        )
    if "torso_y_end" in data:
        config = replace(
            config,
            torso_y_end=_as_unit_interval(data["torso_y_end"], "jersey_ocr.torso_y_end"),
        )
    if "torso_x_margin" in data:
        config = replace(
            config,
            torso_x_margin=_as_unit_interval(data["torso_x_margin"], "jersey_ocr.torso_x_margin"),
        )
    if "min_crop_width" in data:
        config = replace(
            config,
            min_crop_width=_as_positive_int(data["min_crop_width"], "jersey_ocr.min_crop_width"),
        )
    if "min_crop_height" in data:
        config = replace(
            config,
            min_crop_height=_as_positive_int(data["min_crop_height"], "jersey_ocr.min_crop_height"),
        )
    if "min_track_confidence" in data:
        config = replace(
            config,
            min_track_confidence=_as_unit_interval(
                data["min_track_confidence"],
                "jersey_ocr.min_track_confidence",
            ),
        )
    if "max_crops_per_track" in data:
        config = replace(
            config,
            max_crops_per_track=_as_positive_int(
                data["max_crops_per_track"],
                "jersey_ocr.max_crops_per_track",
            ),
        )
    if "upscale_min_height" in data:
        config = replace(
            config,
            upscale_min_height=_as_positive_int(
                data["upscale_min_height"],
                "jersey_ocr.upscale_min_height",
            ),
        )
    if "min_number" in data:
        config = replace(
            config,
            min_number=_as_non_negative_int(data["min_number"], "jersey_ocr.min_number"),
        )
    if "max_number" in data:
        config = replace(
            config,
            max_number=_as_non_negative_int(data["max_number"], "jersey_ocr.max_number"),
        )
    if "min_ocr_confidence" in data:
        config = replace(
            config,
            min_ocr_confidence=_as_unit_interval(
                data["min_ocr_confidence"],
                "jersey_ocr.min_ocr_confidence",
            ),
        )
    if "min_votes" in data:
        config = replace(config, min_votes=_as_positive_int(data["min_votes"], "jersey_ocr.min_votes"))
    if "min_vote_ratio" in data:
        config = replace(
            config,
            min_vote_ratio=_as_unit_interval(data["min_vote_ratio"], "jersey_ocr.min_vote_ratio"),
        )
    if "merge_same_team_jersey" in data:
        config = replace(
            config,
            merge_same_team_jersey=_as_bool(
                data["merge_same_team_jersey"],
                "jersey_ocr.merge_same_team_jersey",
            ),
        )
    if "save_annotated_video" in data:
        config = replace(
            config,
            save_annotated_video=_as_bool(
                data["save_annotated_video"],
                "jersey_ocr.save_annotated_video",
            ),
        )
    return config


def _validate_jersey(jersey: JerseyOCRConfig) -> None:
    if jersey.backend not in JERSEY_BACKENDS:
        allowed = ", ".join(sorted(JERSEY_BACKENDS))
        raise ConfigError(
            f"jersey_ocr.backend must be one of {allowed}, got {jersey.backend!r}. "
            "rapidocr reads digits when the ocr extra is installed. "
            "noop writes identities without reading a number. "
            "Another recognizer can implement JerseyOCRBackend later."
        )
    y_start = _as_unit_interval(jersey.torso_y_start, "jersey_ocr.torso_y_start")
    y_end = _as_unit_interval(jersey.torso_y_end, "jersey_ocr.torso_y_end")
    if y_start >= y_end:
        raise ConfigError(
            "jersey_ocr.torso_y_start must be < jersey_ocr.torso_y_end, "
            f"got start={jersey.torso_y_start} and end={jersey.torso_y_end}."
        )
    margin = _as_unit_interval(jersey.torso_x_margin, "jersey_ocr.torso_x_margin")
    if margin >= 0.5:
        raise ConfigError(
            "jersey_ocr.torso_x_margin must be < 0.5 so the torso crop keeps a positive width, "
            f"got {jersey.torso_x_margin}."
        )
    _as_positive_int(jersey.min_crop_width, "jersey_ocr.min_crop_width")
    _as_positive_int(jersey.min_crop_height, "jersey_ocr.min_crop_height")
    _as_unit_interval(jersey.min_track_confidence, "jersey_ocr.min_track_confidence")
    _as_positive_int(jersey.max_crops_per_track, "jersey_ocr.max_crops_per_track")
    _as_positive_int(jersey.upscale_min_height, "jersey_ocr.upscale_min_height")
    min_number = _as_non_negative_int(jersey.min_number, "jersey_ocr.min_number")
    max_number = _as_non_negative_int(jersey.max_number, "jersey_ocr.max_number")
    if min_number > max_number:
        raise ConfigError(
            "jersey_ocr.min_number must be <= jersey_ocr.max_number, "
            f"got min={jersey.min_number} and max={jersey.max_number}."
        )
    if max_number > 99:
        raise ConfigError(
            "jersey_ocr.max_number must be <= 99, "
            f"got {jersey.max_number}. A jersey number is one or two digits."
        )
    _as_unit_interval(jersey.min_ocr_confidence, "jersey_ocr.min_ocr_confidence")
    _as_positive_int(jersey.min_votes, "jersey_ocr.min_votes")
    ratio = _as_unit_interval(jersey.min_vote_ratio, "jersey_ocr.min_vote_ratio")
    if ratio <= 0:
        raise ConfigError(
            "jersey_ocr.min_vote_ratio must be > 0 and <= 1, "
            f"got {jersey.min_vote_ratio}. "
            "A ratio of 0 would accept a number that did not win the vote."
        )
    if not isinstance(jersey.merge_same_team_jersey, bool):
        raise ConfigError(
            "jersey_ocr.merge_same_team_jersey must be a boolean, "
            f"got {jersey.merge_same_team_jersey!r}."
        )
    if not isinstance(jersey.save_annotated_video, bool):
        raise ConfigError(
            "jersey_ocr.save_annotated_video must be a boolean, "
            f"got {jersey.save_annotated_video!r}."
        )


def _calibration_from_section(base: CalibrationConfig, data: dict[str, object]) -> CalibrationConfig:
    config = base
    float_fields = (
        ("pitch_length_m", _as_positive_float),
        ("pitch_width_m", _as_positive_float),
        ("quality_threshold", _as_open_unit),
        ("ambiguity_margin", _as_closed_unit),
        ("line_tolerance_m", _as_positive_float),
        ("max_median_error_m", _as_positive_float),
        ("max_outside_m", _as_non_negative_float),
        ("min_line_length_ratio", _as_open_unit),
        ("min_transverse_span_m", _as_positive_float),
        ("same_solution_tol_m", _as_positive_float),
    )
    for name, parser in float_fields:
        if name in data:
            config = replace(config, **{name: parser(data[name], f"calibration.{name}")})
    int_fields = (
        "min_white_pixels",
        "min_inliers",
        "max_frames_per_shot",
        "max_image_side",
        "white_min",
        "white_spread_max",
        "grass_green_margin",
        "grass_green_min",
    )
    for name in int_fields:
        if name in data:
            config = replace(config, **{name: _as_non_negative_int(data[name], f"calibration.{name}")})
    if "project_ball" in data:
        config = replace(config, project_ball=_as_bool(data["project_ball"], "calibration.project_ball"))
    if "save_annotated_video" in data:
        config = replace(
            config,
            save_annotated_video=_as_bool(data["save_annotated_video"], "calibration.save_annotated_video"),
        )
    return config


def _validate_calibration(calibration: CalibrationConfig) -> None:
    _as_positive_float(calibration.pitch_length_m, "calibration.pitch_length_m")
    _as_positive_float(calibration.pitch_width_m, "calibration.pitch_width_m")
    _as_open_unit(calibration.quality_threshold, "calibration.quality_threshold")
    _as_closed_unit(calibration.ambiguity_margin, "calibration.ambiguity_margin")
    _as_positive_float(calibration.line_tolerance_m, "calibration.line_tolerance_m")
    _as_positive_float(calibration.max_median_error_m, "calibration.max_median_error_m")
    _as_non_negative_float(calibration.max_outside_m, "calibration.max_outside_m")
    _as_positive_int(calibration.min_white_pixels, "calibration.min_white_pixels")
    _as_positive_int(calibration.min_inliers, "calibration.min_inliers")
    _as_positive_int(calibration.max_frames_per_shot, "calibration.max_frames_per_shot")
    side = _as_positive_int(calibration.max_image_side, "calibration.max_image_side")
    if side < 64:
        raise ConfigError(
            "calibration.max_image_side must be >= 64, "
            f"got {calibration.max_image_side}."
        )
    _as_open_unit(calibration.min_line_length_ratio, "calibration.min_line_length_ratio")
    _as_positive_float(calibration.min_transverse_span_m, "calibration.min_transverse_span_m")
    _as_positive_float(calibration.same_solution_tol_m, "calibration.same_solution_tol_m")
    if not isinstance(calibration.project_ball, bool):
        raise ConfigError(
            "calibration.project_ball must be a boolean, "
            f"got {calibration.project_ball!r}."
        )
    for name in ("white_min", "white_spread_max", "grass_green_margin", "grass_green_min"):
        value = getattr(calibration, name)
        number = _as_non_negative_int(value, f"calibration.{name}")
        if number > 255:
            raise ConfigError(f"calibration.{name} must be <= 255, got {value}.")
    if not isinstance(calibration.save_annotated_video, bool):
        raise ConfigError(
            "calibration.save_annotated_video must be a boolean, "
            f"got {calibration.save_annotated_video!r}."
        )


def _metrics_from_section(base: MetricsConfig, data: dict[str, object]) -> MetricsConfig:
    config = base
    if "smooth_window" in data:
        config = replace(config, smooth_window=_as_odd_window(data["smooth_window"], "metrics.smooth_window"))
    if "smooth_polyorder" in data:
        config = replace(
            config,
            smooth_polyorder=_as_positive_int(data["smooth_polyorder"], "metrics.smooth_polyorder"),
        )
    if "max_gap_sec" in data:
        config = replace(config, max_gap_sec=_as_positive_float(data["max_gap_sec"], "metrics.max_gap_sec"))
    if "max_step_speed_mps" in data:
        config = replace(
            config,
            max_step_speed_mps=_as_positive_float(
                data["max_step_speed_mps"],
                "metrics.max_step_speed_mps",
            ),
        )
    if "sprint_speed_mps" in data:
        config = replace(
            config,
            sprint_speed_mps=_as_positive_float(data["sprint_speed_mps"], "metrics.sprint_speed_mps"),
        )
    if "sprint_min_duration_sec" in data:
        config = replace(
            config,
            sprint_min_duration_sec=_as_positive_float(
                data["sprint_min_duration_sec"],
                "metrics.sprint_min_duration_sec",
            ),
        )
    if "heatmap_bins_x" in data:
        config = replace(
            config,
            heatmap_bins_x=_as_positive_int(data["heatmap_bins_x"], "metrics.heatmap_bins_x"),
        )
    if "heatmap_bins_y" in data:
        config = replace(
            config,
            heatmap_bins_y=_as_positive_int(data["heatmap_bins_y"], "metrics.heatmap_bins_y"),
        )
    if "heatmap_sigma_bins" in data:
        config = replace(
            config,
            heatmap_sigma_bins=_as_non_negative_float(
                data["heatmap_sigma_bins"],
                "metrics.heatmap_sigma_bins",
            ),
        )
    if "heatmap_scale" in data:
        config = replace(
            config,
            heatmap_scale=_as_positive_int(data["heatmap_scale"], "metrics.heatmap_scale"),
        )
    if "save_annotated_video" in data:
        config = replace(
            config,
            save_annotated_video=_as_bool(data["save_annotated_video"], "metrics.save_annotated_video"),
        )
    return config


def _validate_metrics(metrics: MetricsConfig) -> None:
    window = _as_odd_window(metrics.smooth_window, "metrics.smooth_window")
    order = _as_positive_int(metrics.smooth_polyorder, "metrics.smooth_polyorder")
    if order >= window:
        raise ConfigError(
            "metrics.smooth_polyorder must be < metrics.smooth_window, "
            f"got order={metrics.smooth_polyorder} and window={metrics.smooth_window}."
        )
    _as_positive_float(metrics.max_gap_sec, "metrics.max_gap_sec")
    _as_positive_float(metrics.sprint_speed_mps, "metrics.sprint_speed_mps")
    step_cap = _as_positive_float(metrics.max_step_speed_mps, "metrics.max_step_speed_mps")
    if step_cap <= metrics.sprint_speed_mps:
        raise ConfigError(
            "metrics.max_step_speed_mps must be greater than metrics.sprint_speed_mps, "
            f"got {metrics.max_step_speed_mps} <= {metrics.sprint_speed_mps}. "
            "The cap drops one impossible step. It is not the sprint threshold."
        )
    _as_positive_float(metrics.sprint_min_duration_sec, "metrics.sprint_min_duration_sec")
    _as_positive_int(metrics.heatmap_bins_x, "metrics.heatmap_bins_x")
    _as_positive_int(metrics.heatmap_bins_y, "metrics.heatmap_bins_y")
    _as_non_negative_float(metrics.heatmap_sigma_bins, "metrics.heatmap_sigma_bins")
    _as_positive_int(metrics.heatmap_scale, "metrics.heatmap_scale")
    if not isinstance(metrics.save_annotated_video, bool):
        raise ConfigError(
            "metrics.save_annotated_video must be a boolean, "
            f"got {metrics.save_annotated_video!r}."
        )


def _report_from_section(base: ReportConfig, data: dict[str, object]) -> ReportConfig:
    config = base
    if "min_speed_samples" in data:
        config = replace(
            config,
            min_speed_samples=_as_positive_int(data["min_speed_samples"], "report.min_speed_samples"),
        )
    return config


def _quality_from_section(base: QualityConfig, data: dict[str, object]) -> QualityConfig:
    config = base
    if "short_visible_track_sec" in data:
        config = replace(
            config,
            short_visible_track_sec=_as_optional_float(
                data["short_visible_track_sec"],
                "quality.short_visible_track_sec",
            ),
        )
    return config


def _validate_quality(quality: QualityConfig) -> None:
    if quality.short_visible_track_sec is None:
        return
    _as_positive_float(quality.short_visible_track_sec, "quality.short_visible_track_sec")


def _validate_report(report: ReportConfig) -> None:
    samples = _as_positive_int(report.min_speed_samples, "report.min_speed_samples")
    if samples < 2:
        raise ConfigError(
            "report.min_speed_samples must be >= 2, "
            f"got {report.min_speed_samples}. "
            "A max speed needs at least two calibrated samples. "
            "Fewer samples than this value, or a path shorter than "
            "metrics.sprint_min_duration_sec, is shown with a caution and is not rewritten."
        )


def _as_positive_float(value: object, label: str) -> float:
    number = _as_float(value, label)
    if number <= 0:
        raise ConfigError(f"{label} must be > 0, got {value!r}.")
    return number


def _as_non_negative_float(value: object, label: str) -> float:
    number = _as_float(value, label)
    if number < 0:
        raise ConfigError(f"{label} must be >= 0, got {value!r}.")
    return number


def _as_open_unit(value: object, label: str) -> float:
    number = _as_float(value, label)
    if not 0.0 < number <= 1.0:
        raise ConfigError(f"{label} must be > 0 and <= 1, got {value!r}.")
    return number


def _as_closed_unit(value: object, label: str) -> float:
    number = _as_float(value, label)
    if not 0.0 <= number <= 1.0:
        raise ConfigError(f"{label} must be between 0 and 1, got {value!r}.")
    return number


def _as_odd_window(value: object, label: str) -> int:
    number = _as_positive_int(value, label)
    if number < 3 or number % 2 == 0:
        raise ConfigError(f"{label} must be an odd integer >= 3, got {value!r}.")
    return number


def _as_class_map(value: object) -> dict[str, str]:
    if not isinstance(value, dict) or not value:
        raise ConfigError(
            "detection.class_map must be a non-empty mapping of model class names "
            f"to output labels, got {value!r}."
        )
    mapped: dict[str, str] = {}
    seen: set[str] = set()
    for key, label in value.items():
        if not isinstance(key, str) or not isinstance(label, str):
            raise ConfigError(
                "detection.class_map keys and values must be strings, "
                f"got {key!r}: {label!r}."
            )
        source = key.strip()
        target = label.strip()
        if not source or not target:
            raise ConfigError(
                "detection.class_map entries must be non-empty strings, "
                f"got {key!r}: {label!r}."
            )
        normalized = " ".join(source.lower().split())
        if normalized in seen:
            raise ConfigError(
                f"detection.class_map lists {source!r} more than once. "
                "Each model class needs one output label."
            )
        seen.add(normalized)
        mapped[source] = target
    return mapped


def _as_nonempty_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label} must be a non-empty string, got {value!r}.")
    return value.strip()


def _as_directory(value: object, label: str) -> Path:
    if isinstance(value, Path):
        text = str(value).strip()
    elif isinstance(value, str):
        text = value.strip()
    else:
        raise ConfigError(f"{label} must be a directory path string, got {value!r}.")
    if not text:
        raise ConfigError(f"{label} must be a non-empty directory path.")
    return Path(text)


def _as_positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{label} must be an integer >= 1, got {value!r}.")
    if value < 1:
        raise ConfigError(f"{label} must be >= 1, got {value}.")
    return value


def _as_non_negative_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{label} must be an integer >= 0, got {value!r}.")
    if value < 0:
        raise ConfigError(f"{label} must be >= 0, got {value}.")
    return value


def _as_optional_positive_int(value: object, label: str) -> int | None:
    if value is None:
        return None
    return _as_positive_int(value, label)


def _as_unit_interval(value: object, label: str) -> float:
    number = _as_float(value, label)
    if not 0.0 <= number <= 1.0:
        raise ConfigError(f"{label} must be between 0 and 1, got {value!r}.")
    return number


def _as_optional_path(value: object, *, allow_empty: bool = False) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, (str, Path)):
        raise ConfigError(
            "input.video_path must be a string path or null, "
            f"got {value!r}. Pass the video at runtime with --video."
        )
    text = str(value).strip()
    if not text:
        if allow_empty:
            return None
        raise ConfigError(
            "input.video_path is empty. Omit it or pass the video with --video. "
            "Do not leave a blank path in the config."
        )
    return Path(text)
