"""User-facing errors for the football-ai command line and library."""

from __future__ import annotations


class FootballAIError(Exception):
    """Expected failure that the CLI should print and turn into a non-zero exit."""


class ConfigError(FootballAIError):
    """The run configuration is missing a required value or contains an invalid one."""


class RunError(FootballAIError):
    """A run directory could not be created or already contains another run."""


class VideoError(FootballAIError):
    """Base error for probing, clipping, and frame access."""


class VideoNotFoundError(VideoError):
    """The path does not exist."""


class VideoUnreadableError(VideoError):
    """The path exists but is not a readable video ffprobe can describe."""


class FfprobeNotFoundError(VideoError):
    """The ffprobe executable is missing or cannot be started."""


class FfmpegNotFoundError(VideoError):
    """The ffmpeg executable is missing or cannot be started."""


class ClipExtractError(VideoError):
    """ffmpeg could not write a time-bounded clip or frame."""


class DetectionError(FootballAIError):
    """Player and ball detection could not read frames or run the model."""


class MissingDependencyError(DetectionError):
    """An optional ML package required for detection is not installed."""


class TrackingError(FootballAIError):
    """Tracking could not read detections, frames, or write tracks."""


class JerseyOCRError(FootballAIError):
    """Jersey OCR could not read tracks, frames, or write identities."""


class MissingOCRDependencyError(JerseyOCRError):
    """The optional OCR package required to read jersey digits is not installed."""


class CalibrationError(FootballAIError):
    """Pitch calibration could not read tracks or frames, or could not write its artifact."""


class MetricsError(FootballAIError):
    """Running metrics could not read calibrated tracks or write summaries."""


class ReportError(FootballAIError):
    """The match report could not read an earlier artifact or write its files."""


class QualityError(FootballAIError):
    """The quality report could not read an existing run or write its files."""


class ExportError(FootballAIError):
    """The tracking export could not read an existing run or write its files."""


class WebError(FootballAIError):
    """The local website could not be started with the given host, port, or workspace."""


class MissingWebDependencyError(WebError):
    """Starlette, Jinja2, or Uvicorn is not installed."""

    def __init__(self) -> None:
        super().__init__(
            "The local website is not installed. "
            'From the repository root run: python -m pip install -e ".[web]" '
            "This extra installs Starlette, Jinja2, and Uvicorn. "
            "It does not install or replace PyTorch."
        )


class StageFailedError(FootballAIError):
    """An enabled pipeline stage raised an unexpected error."""

    def __init__(self, stage_name: str, message: str) -> None:
        self.stage_name = stage_name
        super().__init__(
            f"Stage {stage_name!r} failed: {message}. "
            "Partial stage status was written to run_manifest.json."
        )
