"""Extract a time-bounded clip with ffmpeg without modifying the source."""

from __future__ import annotations

from pathlib import Path

from football_ai.errors import ClipExtractError, FfmpegNotFoundError
from football_ai.video.files import ensure_readable_video
from football_ai.video.process import invoke, tool_error_detail

FFMPEG_MISSING = (
    "ffmpeg is not available on PATH. Install FFmpeg and open a new shell so PATH includes it. "
    "Clip and frame extraction cannot continue without ffmpeg. See docs/phase0-gates.md."
)

CLIP_TIMEOUT_SEC = 1800.0


def extract_clip(
    source: str | Path,
    target: str | Path,
    *,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
    overwrite: bool = True,
    timeout: float = CLIP_TIMEOUT_SEC,
) -> Path:
    """Write a clip of ``source`` to ``target`` and return the absolute target path.

    The source file is only opened for reading. ``start_sec`` is seconds from the
    beginning of the file. ``duration_sec`` is the requested length; omit it to
    copy through the end of the file. The copy uses stream copy (``-c copy``),
    so frames are not re-encoded. Cuts land on the nearest keyframe the
    container allows, which keeps the sample identical to the source.

    Raises :class:`ClipExtractError` when the request is invalid or ffmpeg fails,
    and :class:`FfmpegNotFoundError` when ffmpeg cannot be started.
    """

    source_path = ensure_readable_video(source)
    target_path = Path(target).expanduser()
    if target_path.exists() and target_path.resolve() == source_path:
        raise ClipExtractError(
            "Refusing to write the clip onto the source path. "
            "Choose a different target so the input video stays unchanged."
        )
    if target_path.exists() and target_path.is_dir():
        raise ClipExtractError(
            f"Clip target is a directory: {target_path}. Pass a file path for the output clip."
        )
    _validate_window(start_sec, duration_sec)
    if target_path.exists() and not overwrite:
        raise ClipExtractError(
            f"Clip target already exists: {target_path}. "
            "Pass overwrite=True or choose a new target path."
        )
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ClipExtractError(
            f"Could not create the directory for clip target {target_path}. ({exc})"
        ) from exc

    command = ffmpeg_clip_command(
        source_path,
        target_path,
        start_sec=start_sec,
        duration_sec=duration_sec,
        overwrite=overwrite,
    )
    completed = invoke(
        command,
        timeout=timeout,
        missing_exc=FfmpegNotFoundError,
        missing_message=FFMPEG_MISSING,
        failed_exc=ClipExtractError,
        timeout_message=(
            f"ffmpeg timed out after {timeout:.0f}s while writing {target_path}. "
            "Try a shorter duration_sec or check that the disk is writable."
        ),
    )
    if completed.returncode != 0:
        detail = tool_error_detail(completed)
        raise ClipExtractError(
            f"ffmpeg could not write a clip of {source_path} to {target_path}: {detail}."
        )
    if not target_path.is_file():
        raise ClipExtractError(
            f"ffmpeg exited successfully but did not create the clip file: {target_path}."
        )
    return target_path.resolve()


def ffmpeg_clip_command(
    source: Path,
    target: Path,
    *,
    start_sec: float,
    duration_sec: float | None,
    overwrite: bool,
) -> list[str]:
    """Build the ffmpeg argument list for :func:`extract_clip`."""

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
    ]
    if overwrite:
        command.append("-y")
    command.extend(
        [
            "-ss",
            format_seconds(start_sec),
            "-i",
            str(source),
        ]
    )
    if duration_sec is not None:
        command.extend(["-t", format_seconds(duration_sec)])
    command.extend(
        [
            "-c",
            "copy",
            "-avoid_negative_ts",
            "make_zero",
            str(target),
        ]
    )
    return command


def format_seconds(value: float) -> str:
    """Format a timestamp for ffmpeg without scientific notation."""

    return f"{value:.6f}"


def _validate_window(start_sec: float, duration_sec: float | None) -> None:
    if isinstance(start_sec, bool) or not isinstance(start_sec, (int, float)):
        raise ClipExtractError(
            f"start_sec must be a number of seconds >= 0, got {start_sec!r}."
        )
    if start_sec < 0:
        raise ClipExtractError(
            f"start_sec must be >= 0, got {start_sec}. "
            "Time is measured from the start of the input video."
        )
    if duration_sec is None:
        return
    if isinstance(duration_sec, bool) or not isinstance(duration_sec, (int, float)):
        raise ClipExtractError(
            f"duration_sec must be a positive number of seconds or omitted, got {duration_sec!r}."
        )
    if duration_sec <= 0:
        raise ClipExtractError(
            f"duration_sec must be > 0 when set, got {duration_sec}. "
            "Omit duration_sec to copy from start_sec through the end of the file."
        )
