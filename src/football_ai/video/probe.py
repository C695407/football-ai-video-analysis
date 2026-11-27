"""Probe a video with ffprobe into a typed metadata record."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from football_ai.errors import FfprobeNotFoundError, VideoUnreadableError
from football_ai.video.files import ensure_readable_video
from football_ai.video.process import invoke, tool_error_detail

FFPROBE_MISSING = (
    "ffprobe is not available on PATH. Install FFmpeg, which includes ffprobe, "
    "and open a new shell so PATH includes it. Video probing cannot continue without ffprobe. "
    "See docs/phase0-gates.md."
)

PROBE_TIMEOUT_SEC = 60.0

_UNSET_RATES = {"", "0/0", "N/A", "NA"}
_UNSET_COUNTS = {"", "N/A", "NA"}


@dataclass(frozen=True)
class VideoMetadata:
    """Container and primary video-stream facts reported by ffprobe.

    ``frame_count_estimated`` is true only when the stream has no usable
    ``nb_frames`` and the count was derived from ``duration_sec * fps``.
    Duration, size, frame rate, and codecs are never invented: if ffprobe
    does not report them, probing fails.
    """

    path: Path
    format_name: str
    duration_sec: float
    width: int
    height: int
    fps: float
    frame_count: int
    frame_count_estimated: bool
    video_codec: str
    audio_codec: str | None
    has_audio: bool
    file_size_bytes: int

    def to_dict(self) -> dict[str, object]:
        return {
            "path": str(self.path),
            "format_name": self.format_name,
            "duration_sec": self.duration_sec,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "frame_count": self.frame_count,
            "frame_count_estimated": self.frame_count_estimated,
            "video_codec": self.video_codec,
            "audio_codec": self.audio_codec,
            "has_audio": self.has_audio,
            "file_size_bytes": self.file_size_bytes,
        }


def probe_video(path: str | Path, *, timeout: float = PROBE_TIMEOUT_SEC) -> VideoMetadata:
    """Probe ``path`` with ffprobe and return :class:`VideoMetadata`.

    Raises :class:`VideoNotFoundError` when the file is missing,
    :class:`VideoUnreadableError` when it cannot be read or parsed, and
    :class:`FfprobeNotFoundError` when the ffprobe executable cannot be started.
    """

    absolute = ensure_readable_video(path)
    command = ffprobe_command(absolute)
    completed = invoke(
        command,
        timeout=timeout,
        missing_exc=FfprobeNotFoundError,
        missing_message=FFPROBE_MISSING,
        failed_exc=VideoUnreadableError,
        timeout_message=(
            f"ffprobe timed out after {timeout:.0f}s while reading {absolute}. "
            "The file may be corrupt, or the disk may be stalled."
        ),
    )
    if completed.returncode != 0:
        detail = tool_error_detail(completed)
        raise VideoUnreadableError(
            f"ffprobe could not read {absolute}: {detail}. "
            "Confirm the file is a valid video container (for example MP4, MOV, MKV, AVI, or TS)."
        )
    payload = _load_ffprobe_json(absolute, completed.stdout)
    return video_metadata_from_ffprobe(
        absolute,
        payload,
        file_size_bytes=absolute.stat().st_size,
    )


def _load_ffprobe_json(path: Path, stdout: object) -> dict[str, object]:
    """Parse ffprobe's JSON document, including a missing stdout buffer.

    On Windows cp936, a failed GBK decode can leave ``stdout`` as ``None``
    even when ffprobe exits 0. That must be a :class:`VideoUnreadableError`,
    not ``TypeError`` from ``json.loads``.
    """

    if not isinstance(stdout, str) or not stdout.strip():
        raise VideoUnreadableError(
            f"ffprobe returned no JSON for {path}. "
            "The output was empty or could not be decoded as UTF-8. "
            "Confirm FFmpeg is installed and the file is a media container "
            "(for example MP4, MOV, MKV, AVI, or TS)."
        )
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise VideoUnreadableError(
            f"ffprobe returned invalid JSON for {path}. "
            "Re-run `ffprobe -print_format json -show_format -show_streams` on the file "
            "and confirm FFmpeg is installed correctly."
        ) from exc
    if not isinstance(payload, dict):
        raise VideoUnreadableError(
            f"ffprobe JSON for {path} was not an object. "
            "Confirm FFmpeg is installed and the file is a media container."
        )
    return payload


def ffprobe_command(path: Path) -> list[str]:
    """Build the ffprobe invocation used for every input container."""

    return [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]


def video_metadata_from_ffprobe(
    path: Path,
    document: Mapping[str, object],
    *,
    file_size_bytes: int,
) -> VideoMetadata:
    """Map an ffprobe JSON object to :class:`VideoMetadata`."""

    if file_size_bytes < 0:
        raise VideoUnreadableError(f"File size is invalid for {path}: {file_size_bytes}.")

    format_info = document.get("format")
    if not isinstance(format_info, Mapping):
        raise VideoUnreadableError(
            f"ffprobe did not report a format section for {path}. "
            "The file may not be a media container."
        )
    streams = document.get("streams")
    if not isinstance(streams, Sequence) or isinstance(streams, (str, bytes)):
        raise VideoUnreadableError(
            f"ffprobe did not report a stream list for {path}. "
            "The file may not be a media container."
        )

    video_stream = _select_video_stream(path, streams)
    audio_stream = _first_stream(streams, "audio")

    format_name = format_info.get("format_name")
    if not isinstance(format_name, str) or not format_name.strip():
        raise VideoUnreadableError(
            f"ffprobe did not report format_name for {path}. "
            "Cannot record the container without inventing one."
        )

    duration_sec = _positive_float(format_info.get("duration"))
    if duration_sec is None:
        duration_sec = _positive_float(video_stream.get("duration"))
    if duration_sec is None:
        raise VideoUnreadableError(
            f"ffprobe did not report a positive duration for {path}. "
            "A broadcast file needs a duration before a run window can be validated."
        )

    width = _positive_int(video_stream.get("width"))
    height = _positive_int(video_stream.get("height"))
    if width is None or height is None:
        raise VideoUnreadableError(
            f"ffprobe did not report a positive width and height for {path}. "
            "The video stream is missing display dimensions."
        )

    fps = _frame_rate(video_stream)
    if fps is None:
        raise VideoUnreadableError(
            f"ffprobe did not report a usable frame rate for {path} "
            "(looked at avg_frame_rate, then r_frame_rate). "
            "Cannot estimate frames without a real frame rate."
        )

    video_codec = video_stream.get("codec_name")
    if not isinstance(video_codec, str) or not video_codec.strip():
        raise VideoUnreadableError(
            f"ffprobe did not report a video codec name for {path}."
        )

    frame_count, estimated = _frame_count(video_stream, duration_sec=duration_sec, fps=fps)
    if frame_count <= 0:
        raise VideoUnreadableError(
            f"Could not determine a positive frame count for {path}. "
            "The stream has no nb_frames value and duration * fps rounded to 0."
        )

    audio_codec: str | None = None
    if audio_stream is not None:
        codec = audio_stream.get("codec_name")
        if isinstance(codec, str) and codec.strip():
            audio_codec = codec.strip()

    return VideoMetadata(
        path=Path(path),
        format_name=format_name.strip(),
        duration_sec=duration_sec,
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        frame_count_estimated=estimated,
        video_codec=video_codec.strip(),
        audio_codec=audio_codec,
        has_audio=audio_stream is not None,
        file_size_bytes=file_size_bytes,
    )


def _select_video_stream(path: Path, streams: Sequence[object]) -> Mapping[str, object]:
    videos = [stream for stream in streams if _is_mapping_type(stream, "video")]
    if not videos:
        raise VideoUnreadableError(
            f"ffprobe did not find a video stream in {path}. "
            "The file may be audio-only or not a video container."
        )
    real = [stream for stream in videos if not _is_attached_picture(stream)]
    chosen = real[0] if real else videos[0]
    return chosen


def _first_stream(streams: Sequence[object], codec_type: str) -> Mapping[str, object] | None:
    for stream in streams:
        if _is_mapping_type(stream, codec_type):
            return stream
    return None


def _is_mapping_type(stream: object, codec_type: str) -> bool:
    return isinstance(stream, Mapping) and stream.get("codec_type") == codec_type


def _is_attached_picture(stream: Mapping[str, object]) -> bool:
    disposition = stream.get("disposition")
    if not isinstance(disposition, Mapping):
        return False
    return bool(disposition.get("attached_pic"))


def _frame_rate(stream: Mapping[str, object]) -> float | None:
    average = _parse_rate(stream.get("avg_frame_rate"))
    if average is not None:
        return average
    return _parse_rate(stream.get("r_frame_rate"))


def _parse_rate(value: object) -> float | None:
    if not isinstance(value, str) or value.strip() in _UNSET_RATES:
        return None
    text = value.strip()
    try:
        if "/" in text:
            numerator, denominator = text.split("/", 1)
            den = float(denominator)
            if den == 0:
                return None
            rate = float(numerator) / den
        else:
            rate = float(text)
    except ValueError:
        return None
    if not math.isfinite(rate) or rate <= 0:
        return None
    return rate


def _frame_count(
    stream: Mapping[str, object],
    *,
    duration_sec: float,
    fps: float,
) -> tuple[int, bool]:
    reported = _parse_nb_frames(stream.get("nb_frames"))
    if reported is not None and reported > 0:
        return reported, False
    estimated = int(round(duration_sec * fps))
    return estimated, True


def _parse_nb_frames(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer() or value < 0:
            return None
        return int(value)
    if not isinstance(value, str) or value.strip() in _UNSET_COUNTS:
        return None
    text = value.strip()
    if not text.isdigit():
        return None
    return int(text)


def _positive_float(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number <= 0:
        return None
    return number


def _positive_int(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    if number <= 0:
        return None
    return number


def format_metadata_text(metadata: VideoMetadata) -> str:
    """Render metadata as stable ``key: value`` lines for the CLI."""

    lines: list[str] = []
    for key, value in metadata.to_dict().items():
        lines.append(f"{key}: {_format_scalar(value)}")
    return "\n".join(lines)


def _format_scalar(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    return str(value)
