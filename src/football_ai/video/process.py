"""Subprocess helpers for ffprobe and ffmpeg.

Commands are argument lists. This module never invokes a shell.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence

Completed = subprocess.CompletedProcess[str]


def run_command(command: Sequence[str], timeout: float) -> Completed:
    """Run ``command`` and capture text output.

    ``FileNotFoundError`` and ``PermissionError`` mean the executable itself
    could not be started. ``subprocess.TimeoutExpired`` means it ran too long.
    """

    return subprocess.run(
        list(command),
        check=False,
        capture_output=True,
        text=True,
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
