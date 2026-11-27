"""Local path checks shared by probing and clip extraction."""

from __future__ import annotations

from pathlib import Path

from football_ai.errors import VideoNotFoundError, VideoUnreadableError


def ensure_readable_video(path: str | Path) -> Path:
    """Return the absolute path of a readable file, or raise an actionable error.

    The suffix is not checked. Any container ffprobe can open is accepted, so a
    broadcast file is not rejected for using an uncommon extension.
    """

    candidate = Path(path).expanduser()
    display = candidate
    if not candidate.exists():
        raise VideoNotFoundError(
            f"Video file does not exist: {display}. "
            "Pass an existing broadcast video (MP4, MOV, MKV, AVI, or TS) at runtime, "
            "for example `football-ai probe <video_path>` or "
            "`football-ai run --video <video_path>`. "
            "This project does not ship sample videos or hardcoded paths."
        )
    if not candidate.is_file():
        raise VideoUnreadableError(
            f"Video path is not a file: {display}. "
            "Pass the path of the video file itself, not a directory."
        )
    try:
        with candidate.open("rb") as handle:
            handle.read(1)
    except OSError as exc:
        raise VideoUnreadableError(
            f"Video file is not readable: {display}. "
            f"Check file permissions and try again. ({exc})"
        ) from exc
    return candidate.resolve()
