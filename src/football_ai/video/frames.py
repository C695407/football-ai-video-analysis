"""Frame references and single-frame extraction.

Frame indexes are derived from probed metadata. Iterating frames does not
decode pixels and does not require OpenCV. :func:`extract_frame` asks ffmpeg
for one image when a later step needs pixels.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from football_ai.errors import ClipExtractError, FfmpegNotFoundError
from football_ai.video.clip import FFMPEG_MISSING, format_seconds
from football_ai.video.files import ensure_readable_video
from football_ai.video.probe import VideoMetadata
from football_ai.video.process import invoke, tool_error_detail

FRAME_TIMEOUT_SEC = 120.0


@dataclass(frozen=True)
class FrameRef:
    """One frame addressed by index and presentation timestamp.

    ``timestamp_sec`` is ``index / fps`` from the probed average frame rate.
    Bounding boxes are not included; this is only a time reference.
    """

    index: int
    timestamp_sec: float

    def to_dict(self) -> dict[str, int | float]:
        return {"index": self.index, "timestamp_sec": self.timestamp_sec}


def frame_span(
    metadata: VideoMetadata,
    *,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
) -> tuple[int, int]:
    """Return ``[start, end)`` frame indexes whose timestamps fall in the window.

    A frame at index ``i`` has timestamp ``i / fps``. The window is half-open:
    ``start_sec <= timestamp < end``. ``end`` is the video duration when
    ``duration_sec`` is omitted, otherwise ``min(video duration, start + duration)``.
    Indexes are clamped to ``metadata.frame_count``.
    """

    if metadata.fps <= 0:
        raise ClipExtractError(
            f"Cannot address frames without a positive fps, got {metadata.fps}."
        )
    _validate_window(metadata, start_sec, duration_sec)
    end_sec = _end_sec(metadata, start_sec, duration_sec)
    # Half-open window of presentation timestamps: start_sec <= t < end_sec.
    start_index = math.ceil(start_sec * metadata.fps - 1e-9)
    end_index = math.floor(end_sec * metadata.fps - 1e-9) + 1
    start_index = min(max(int(start_index), 0), metadata.frame_count)
    end_index = min(max(int(end_index), start_index), metadata.frame_count)
    return start_index, end_index


def iter_frames(
    metadata: VideoMetadata,
    *,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
) -> Iterator[FrameRef]:
    """Yield :class:`FrameRef` values inside the requested time window."""

    start_index, end_index = frame_span(
        metadata,
        start_sec=start_sec,
        duration_sec=duration_sec,
    )
    for index in range(start_index, end_index):
        yield FrameRef(index=index, timestamp_sec=index / metadata.fps)


def extract_frame(
    source: str | Path,
    target: str | Path,
    *,
    timestamp_sec: float,
    overwrite: bool = True,
    timeout: float = FRAME_TIMEOUT_SEC,
) -> Path:
    """Write the video frame nearest ``timestamp_sec`` to an image file.

    The source video is not modified. The image format is chosen by ffmpeg
    from ``target``'s suffix (for example ``.png``).
    """

    source_path = ensure_readable_video(source)
    target_path = Path(target).expanduser()
    if isinstance(timestamp_sec, bool) or not isinstance(timestamp_sec, (int, float)):
        raise ClipExtractError(
            f"timestamp_sec must be a number of seconds >= 0, got {timestamp_sec!r}."
        )
    if timestamp_sec < 0:
        raise ClipExtractError(
            f"timestamp_sec must be >= 0, got {timestamp_sec}."
        )
    if target_path.exists() and target_path.resolve() == source_path:
        raise ClipExtractError(
            "Refusing to write a frame onto the source video path."
        )
    if target_path.exists() and not overwrite:
        raise ClipExtractError(
            f"Frame target already exists: {target_path}. "
            "Pass overwrite=True or choose a new target path."
        )
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ClipExtractError(
            f"Could not create the directory for frame target {target_path}. ({exc})"
        ) from exc

    command = ffmpeg_frame_command(
        source_path,
        target_path,
        timestamp_sec=float(timestamp_sec),
        overwrite=overwrite,
    )
    completed = invoke(
        command,
        timeout=timeout,
        missing_exc=FfmpegNotFoundError,
        missing_message=FFMPEG_MISSING,
        failed_exc=ClipExtractError,
        timeout_message=(
            f"ffmpeg timed out after {timeout:.0f}s while writing frame {target_path}."
        ),
    )
    if completed.returncode != 0:
        detail = tool_error_detail(completed)
        raise ClipExtractError(
            f"ffmpeg could not write a frame of {source_path} to {target_path}: {detail}."
        )
    if not target_path.is_file():
        raise ClipExtractError(
            f"ffmpeg exited successfully but did not create the frame file: {target_path}."
        )
    return target_path.resolve()


def ffmpeg_frame_command(
    source: Path,
    target: Path,
    *,
    timestamp_sec: float,
    overwrite: bool,
) -> list[str]:
    """Build the ffmpeg argument list for :func:`extract_frame`."""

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
            format_seconds(timestamp_sec),
            "-i",
            str(source),
            "-frames:v",
            "1",
            str(target),
        ]
    )
    return command


def _end_sec(metadata: VideoMetadata, start_sec: float, duration_sec: float | None) -> float:
    if duration_sec is None:
        return metadata.duration_sec
    return min(metadata.duration_sec, start_sec + duration_sec)


def _validate_window(metadata: VideoMetadata, start_sec: float, duration_sec: float | None) -> None:
    if isinstance(start_sec, bool) or not isinstance(start_sec, (int, float)):
        raise ClipExtractError(f"start_sec must be a number of seconds >= 0, got {start_sec!r}.")
    if start_sec < 0:
        raise ClipExtractError(f"start_sec must be >= 0, got {start_sec}.")
    if start_sec >= metadata.duration_sec:
        raise ClipExtractError(
            f"start_sec ({start_sec}) is outside the video duration ({metadata.duration_sec}s)."
        )
    if duration_sec is None:
        return
    if isinstance(duration_sec, bool) or not isinstance(duration_sec, (int, float)):
        raise ClipExtractError(
            f"duration_sec must be a positive number of seconds or omitted, got {duration_sec!r}."
        )
    if duration_sec <= 0:
        raise ClipExtractError(f"duration_sec must be > 0 when set, got {duration_sec}.")
