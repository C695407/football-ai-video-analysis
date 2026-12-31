"""Run enabled stages and record status plus timing in the run manifest.

The detect stage reads frames and writes ``detections.jsonl``. The roles stage
relabels goalkeepers, referees, and sideline staff on that file. The track stage
reads those detections and writes ``tracks.jsonl``. The jersey OCR stage reads
tracks, votes shirt numbers, and writes ``identities.json``. Calibration
projects foot points into meters. Metrics writes distance, speed, sprints, and
pitch-plane heatmaps. The report reads those artifacts and writes
``report.json`` and ``report.html``. The quality stage reads the finished run
and writes ``quality_report.json`` and ``quality_report.html``. The export
stage then writes ``standard_tracks.jsonl``, ``standard_tracks_meta.json``,
and ``standard_tracks.csv`` without resampling the frames. Disabled stages
are ``skipped``. An unexpected exception is ``failed`` and stops later stages.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from football_ai import __version__
from football_ai.config import RunConfig, validate_config
from football_ai.errors import ConfigError, StageFailedError
from football_ai.io import (
    RunPaths,
    initialize_summary_artifacts,
    prepare_run_dir,
    write_run_manifest,
    write_video_meta,
)
from football_ai.schemas import (
    STAGE_NAMES,
    STATUS_FAILED,
    STATUS_NOT_IMPLEMENTED,
    STATUS_NOT_STARTED,
    STATUS_SKIPPED,
    STATUS_SUCCEEDED,
    AnalysisWindow,
    RunManifest,
    StageStatusRecord,
)
from football_ai.video.probe import VideoMetadata, probe_video

Clock = Callable[[], datetime]


class StageOutcome:
    """What a stage reports when it returns normally.

    ``metrics`` is copied onto the manifest record for stages that measure
    their work. The pipeline sets ``metrics["elapsed_sec"]`` from the same
    timer as the stage record.
    """

    def __init__(
        self,
        status: str,
        message: str = "",
        metrics: Mapping[str, Any] | None = None,
    ) -> None:
        if status not in {STATUS_SUCCEEDED, STATUS_NOT_IMPLEMENTED, STATUS_FAILED}:
            raise ValueError(
                "StageOutcome status must be succeeded, not_implemented, or failed, "
                f"got {status!r}."
            )
        self.status = status
        self.message = message
        self.metrics = None if metrics is None else dict(metrics)


class Stage(Protocol):
    """One named step in a match-analysis run."""

    name: str

    def is_enabled(self, config: RunConfig) -> bool:
        """Return whether this stage should run for ``config``."""

    def run(self, context: RunContext) -> StageOutcome:
        """Execute the stage. Raise to record ``failed`` and stop the pipeline."""


@dataclass
class RunContext:
    """Inputs a stage may read. Stages must not modify the source video."""

    config: RunConfig
    metadata: VideoMetadata
    paths: RunPaths
    window: AnalysisWindow
    run_id: str
    completed_stages: list[StageStatusRecord] = field(default_factory=list)


_PHASE_NOTES: dict[str, str] = {
    "detect": "Player detection is not implemented in this phase.",
    "roles": "Role labels for goalkeepers, referees, and staff are not implemented in this phase.",
    "track": "Player tracking is not implemented in this phase.",
    "jersey_ocr": "Jersey-number OCR is not implemented in this phase.",
    "calibrate": "Pitch calibration is not implemented in this phase.",
    "metrics": "Meter-based running metrics are not implemented in this phase.",
    "report": "The match report is not implemented in this phase.",
    "quality": "The per-match data quality report is not implemented in this phase.",
    "export_tracks": "Standard tracking export is not implemented in this phase.",
}


class PlaceholderStage:
    """Record an enabled stage as not implemented, without running a model."""

    def __init__(self, name: str) -> None:
        if name not in STAGE_NAMES:
            raise ValueError(f"Unknown stage {name!r}. Expected one of {STAGE_NAMES}.")
        self.name = name

    def is_enabled(self, config: RunConfig) -> bool:
        return config.stages.is_enabled(self.name)

    def run(self, context: RunContext) -> StageOutcome:
        del context
        return StageOutcome(status=STATUS_NOT_IMPLEMENTED, message=_PHASE_NOTES[self.name])


def default_stages() -> list[Stage]:
    """Return the contract stages in manifest order.

    ``detect`` is the player and ball detector. ``roles`` separates goalkeepers,
    referees, and sideline staff from outfield players. ``track`` associates those
    boxes within a shot and links appearance across shot cuts. ``jersey_ocr``
    reads shirt numbers and writes canonical player identities. ``calibrate``
    maps a shot onto the pitch in meters. ``metrics`` writes distance, speed,
    sprints, and     pitch-plane heatmaps. ``report`` writes the match JSON and
    the local HTML dashboard from those artifacts. ``quality`` reads that
    finished run and writes the per-match data-quality JSON and HTML.
    ``export_tracks`` writes the standard tracking files from the same run
    and does not resample the analysis frames.
    """

    from football_ai.calibration.stage import CalibrateStage
    from football_ai.detection.stage import DetectStage
    from football_ai.export.stage import ExportTracksStage
    from football_ai.jersey.stage import JerseyOCRStage
    from football_ai.metrics.stage import MetricsStage
    from football_ai.quality.stage import QualityStage
    from football_ai.report.stage import ReportStage
    from football_ai.roles.stage import RoleStage
    from football_ai.tracking.stage import TrackStage

    stages: list[Stage] = []
    for name in STAGE_NAMES:
        if name == "detect":
            stages.append(DetectStage())
        elif name == "roles":
            stages.append(RoleStage())
        elif name == "track":
            stages.append(TrackStage())
        elif name == "jersey_ocr":
            stages.append(JerseyOCRStage())
        elif name == "calibrate":
            stages.append(CalibrateStage())
        elif name == "metrics":
            stages.append(MetricsStage())
        elif name == "report":
            stages.append(ReportStage())
        elif name == "quality":
            stages.append(QualityStage())
        elif name == "export_tracks":
            stages.append(ExportTracksStage())
        else:
            stages.append(PlaceholderStage(name))
    return stages


class Pipeline:
    """Execute stages in order and collect manifest records."""

    def __init__(self, stages: Sequence[Stage]) -> None:
        names = [stage.name for stage in stages]
        if any(name not in STAGE_NAMES for name in names):
            unknown = [name for name in names if name not in STAGE_NAMES]
            raise ValueError(f"Unknown stage name(s): {unknown}.")
        duplicates = {name for name in names if names.count(name) > 1}
        if duplicates:
            raise ValueError(f"Duplicate stage name(s): {sorted(duplicates)}.")
        self.stages = list(stages)

    def run(self, context: RunContext, *, clock: Clock | None = None) -> list[StageStatusRecord]:
        now = clock or utcnow
        records: list[StageStatusRecord] = []
        failed_name: str | None = None

        def remember(record: StageStatusRecord) -> None:
            records.append(record)
            completed = getattr(context, "completed_stages", None)
            if isinstance(completed, list):
                completed.append(record)

        for stage in self.stages:
            enabled = stage.is_enabled(context.config)
            if failed_name is not None:
                remember(
                    StageStatusRecord(
                        name=stage.name,
                        enabled=enabled,
                        status=STATUS_NOT_STARTED,
                        started_at=None,
                        finished_at=None,
                        elapsed_sec=None,
                        message=f"Not started because stage {failed_name!r} failed.",
                    )
                )
                continue
            if not enabled:
                stamp = format_timestamp(now())
                remember(
                    StageStatusRecord(
                        name=stage.name,
                        enabled=False,
                        status=STATUS_SKIPPED,
                        started_at=stamp,
                        finished_at=stamp,
                        elapsed_sec=0.0,
                        message="Disabled in the run configuration.",
                    )
                )
                continue
            started_at = format_timestamp(now())
            timer = time.perf_counter()
            try:
                outcome = stage.run(context)
            except Exception as exc:  # noqa: BLE001 - recorded, then the run stops
                message = str(exc).strip() or exc.__class__.__name__
                remember(
                    StageStatusRecord(
                        name=stage.name,
                        enabled=True,
                        status=STATUS_FAILED,
                        started_at=started_at,
                        finished_at=format_timestamp(now()),
                        elapsed_sec=round(time.perf_counter() - timer, 6),
                        message=message,
                    )
                )
                failed_name = stage.name
                continue
            if not isinstance(outcome, StageOutcome):
                remember(
                    StageStatusRecord(
                        name=stage.name,
                        enabled=True,
                        status=STATUS_FAILED,
                        started_at=started_at,
                        finished_at=format_timestamp(now()),
                        elapsed_sec=round(time.perf_counter() - timer, 6),
                        message=f"Stage returned {type(outcome).__name__}, expected StageOutcome.",
                    )
                )
                failed_name = stage.name
                continue
            elapsed = round(time.perf_counter() - timer, 6)
            metrics = None
            if outcome.metrics is not None:
                metrics = dict(outcome.metrics)
                metrics["elapsed_sec"] = elapsed
            remember(
                StageStatusRecord(
                    name=stage.name,
                    enabled=True,
                    status=outcome.status,
                    started_at=started_at,
                    finished_at=format_timestamp(now()),
                    elapsed_sec=elapsed,
                    message=outcome.message,
                    metrics=metrics,
                )
            )
            if outcome.status == STATUS_FAILED:
                failed_name = stage.name
        return records


def execute_run(
    config: RunConfig,
    *,
    run_dir: Path | None = None,
    config_path: Path | None = None,
    stages: Sequence[Stage] | None = None,
    run_id: str | None = None,
    clock: Clock | None = None,
) -> RunManifest:
    """Probe the video, write the run contract, and execute ``stages``.

    The manifest is written even when a stage fails, and the failure is then
    re-raised as :class:`StageFailedError`. ``not_implemented`` is a successful
    infrastructure result: the stage was enabled and honestly did no model work.
    """

    validate_config(config, require_video=True)
    video_path = config.input.video_path
    if video_path is None:
        raise ConfigError(
            "No input video. Pass --video <path> or set input.video_path in the YAML config. "
            "Do not hardcode a video path in the repository."
        )
    now = clock or utcnow
    created = now()
    resolved_run_id = _validate_run_id(run_id) if run_id is not None else new_run_id(created)
    metadata = probe_video(video_path)
    window = resolve_window(metadata, config)
    if run_dir is None:
        destination = Path(config.output.directory) / resolved_run_id
    else:
        destination = Path(run_dir)
    paths = prepare_run_dir(destination)
    write_video_meta(paths.video_meta, metadata)
    initialize_summary_artifacts(paths)

    context = RunContext(
        config=config,
        metadata=metadata,
        paths=paths,
        window=window,
        run_id=resolved_run_id,
    )
    pipeline = Pipeline(default_stages() if stages is None else stages)
    records = pipeline.run(context, clock=now)
    manifest = build_manifest(
        run_id=resolved_run_id,
        created_at=created,
        config=config,
        config_path=config_path,
        metadata=metadata,
        paths=paths,
        window=window,
        stages=records,
    )
    write_run_manifest(paths.run_manifest, manifest)
    failed = next((record for record in records if record.status == STATUS_FAILED), None)
    if failed is not None:
        raise StageFailedError(failed.name, failed.message)
    return manifest


def resolve_window(metadata: VideoMetadata, config: RunConfig) -> AnalysisWindow:
    """Clip the requested start/duration to the probed video duration."""

    start = config.input.start_sec
    duration = config.input.duration_sec
    if start >= metadata.duration_sec:
        raise ConfigError(
            f"input.start_sec ({start}) is outside the probed video duration "
            f"({metadata.duration_sec}s). Choose a start time inside the video."
        )
    remaining = metadata.duration_sec - start
    if duration is None:
        effective = remaining
    else:
        effective = min(duration, remaining)
    if effective <= 0:
        raise ConfigError(
            f"The analysis window starting at {start}s has no positive length "
            f"inside a video of {metadata.duration_sec}s."
        )
    return AnalysisWindow(
        start_sec=start,
        duration_sec=duration,
        effective_start_sec=start,
        effective_duration_sec=effective,
    )


def build_manifest(
    *,
    run_id: str,
    created_at: datetime,
    config: RunConfig,
    config_path: Path | None,
    metadata: VideoMetadata,
    paths: RunPaths,
    window: AnalysisWindow,
    stages: Sequence[StageStatusRecord],
) -> RunManifest:
    return RunManifest(
        run_id=run_id,
        created_at=format_timestamp(created_at),
        video_path=str(metadata.path),
        config_path=str(config_path.resolve()) if config_path is not None else None,
        output_dir=str(paths.root),
        window=window,
        runtime={
            "device": config.runtime.device,
            "fp16": config.runtime.fp16,
            "max_vram_gb": config.runtime.max_vram_gb,
        },
        stages=tuple(stages),
        artifacts=paths.artifact_names(),
        football_ai_version=__version__,
    )


def new_run_id(now: datetime) -> str:
    """Return a sortable run id such as ``20261127T162030Z-ab12cd34``."""

    compact = format_timestamp(now).replace("-", "").replace(":", "")
    return f"{compact}-{uuid.uuid4().hex[:8]}"


def format_timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _validate_run_id(run_id: str) -> str:
    if (
        not isinstance(run_id, str)
        or not run_id.strip()
        or run_id.strip() in {".", ".."}
        or "/" in run_id
        or "\\" in run_id
    ):
        raise ConfigError(
            f"run_id must be a single directory name, got {run_id!r}."
        )
    return run_id.strip()
