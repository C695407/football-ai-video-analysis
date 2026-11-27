"""Subprocess helpers for ffprobe and ffmpeg.

Commands are argument lists. This module never invokes a shell.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence

Completed = subprocess.CompletedProcess[str]


def run_command(command: Sequence[str], timeout: float) -> Completed:
    """Run ``command`` and capture text output.

    stdout and stderr are decoded as UTF-8. ffprobe and ffmpeg write UTF-8
    (including non-ASCII filenames inside JSON) even when the Windows locale
    is cp936. ``text=True`` without ``encoding`` would use that locale, and a
    GBK decode error on Windows is swallowed inside the reader thread, leaving
    ``stdout`` as ``None`` after a successful exit.

    ``FileNotFoundError`` and ``PermissionError`` mean the executable itself
    could not be started. ``subprocess.TimeoutExpired`` means it ran too long.
    """

    return subprocess.run(
        list(command),
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        stdin=subprocess.DEVNULL,
    )


def invoke(
    command: Sequence[str],
    *,
    timeout: float,
    missing_exc: type[Exception],
    missing_message: str,
    failed_exc: type[Exception],
    timeout_message: str,
) -> Completed:
    """Run ``command`` and map a missing executable or timeout to ``missing_exc`` / ``failed_exc``."""

    try:
        completed = run_command(command, timeout)
    except FileNotFoundError as exc:
        raise missing_exc(missing_message) from exc
    except PermissionError as exc:
        raise missing_exc(missing_message) from exc
    except UnicodeError as exc:
        raise failed_exc(
            "Could not decode ffmpeg/ffprobe output as UTF-8 "
            f"({exc}). Confirm FFmpeg is installed and the path is readable."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise failed_exc(timeout_message) from exc
    return completed


def tool_error_detail(completed: Completed, *, limit: int = 500) -> str:
    """Return a short stderr/stdout excerpt suitable for an error message."""

    detail = (completed.stderr or completed.stdout or "").strip()
    if not detail:
        detail = f"command exited with status {completed.returncode}"
    if len(detail) > limit:
        detail = detail[:limit].rstrip() + "..."
    return detail
