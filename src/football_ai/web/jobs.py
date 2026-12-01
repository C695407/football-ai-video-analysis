"""Progress, logs, and terminal status for analyses started by the workbench.

Opening the jobs page may update a ``.jobs`` record after the child process
exits. It reads the log and ``run_manifest.json`` and does not rewrite
analysis artifacts.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from pathlib import Path

from football_ai.pipeline import format_timestamp, utcnow
from football_ai.web.discovery import stage_status_label, video_filename
from football_ai.web.workbench import (
    JOB_WRITE_LOCK,
    JOBS_DIR_NAME,
    _RUN_ID_RE,
    load_job,
    started_view,
    write_job_payload,
)

# Fixed relative names. A job record cannot point these at an arbitrary file.
PROGRESS_FILES: tuple[str, ...] = (
    "video_meta.json",
    "detections.jsonl",
    "tracks.jsonl",
    "identities.json",
    "calibration.json",
    "metrics_summary.json",
    "players_summary.csv",
    "report.json",
    "report.html",
    "quality_report.json",
    "quality_report.html",
    "standard_tracks.jsonl",
    "standard_tracks_meta.json",
    "standard_tracks.csv",
    "run_manifest.json",
)

_STATUS_LABELS = {
    "started": "进行中",
    "succeeded": "已完成",
    "failed": "失败",
    "error": "未能启动",
}
_STATUS_KIND = {
    "started": "part",
    "succeeded": "ok",
    "failed": "bad",
    "error": "bad",
}
_LOG_TAIL_BYTES = 16 * 1024
_LOG_TAIL_LINES = 200
_MESSAGE_LIMIT = 500
_ERROR_LINE = re.compile(r"^error:\s*(.*)$", re.IGNORECASE)


def refresh_jobs(workspace: Path, runner: object | None) -> None:
    """Move started jobs to a terminal status when the child is gone.

    A still-running engine is left on ``started``. The exit code stays null
    unless this process actually observed it. Run directories are not written.
    """

    for payload in _iter_payloads(workspace):
        if payload.get("status") != "started":
            continue
        run_id = payload.get("run_id")
        if not isinstance(run_id, str):
            continue
        observed = _observed_exit_code(runner, run_id)
        if isinstance(observed, int):
            _commit_exit(workspace, run_id, observed)
            continue
        if observed == "running":
            continue
        alive = process_matches_engine(payload.get("pid"))
        if alive is True or alive is None:
            continue
        _commit_inferred(workspace, run_id)


def record_process_exit(workspace: Path, run_id: str, exit_code: int) -> None:
    """Store an exit code observed from the child this server spawned."""

    if isinstance(exit_code, bool) or not isinstance(exit_code, int):
        return
    if not isinstance(run_id, str) or _RUN_ID_RE.fullmatch(run_id) is None:
        return
    _commit_exit(workspace, run_id, exit_code)


def list_job_views(workspace: Path, runner: object | None) -> tuple[dict[str, object], ...]:
    """Refresh terminal status, then return list rows newest first."""

    refresh_jobs(workspace, runner)
    rows = [_view(workspace, payload, include_log=False) for payload in _iter_payloads(workspace)]
    rows.sort(key=lambda item: str(item.get("run_id") or ""))
    rows.sort(key=lambda item: str(item.get("started_at_raw") or ""), reverse=True)
    return tuple(rows)


def job_detail(workspace: Path, runner: object | None, raw_id: object) -> dict[str, object] | None:
    """Refresh, then return one job. ``None`` when the id must not be opened."""

    refresh_jobs(workspace, runner)
    payload = load_job(workspace, raw_id)
    if payload is None:
        return None
    return _view(workspace, payload, include_log=True)


def process_matches_engine(pid: object) -> bool | None:
    """Whether ``pid`` is still the analysis engine.

    ``False`` means the process is gone, or the pid now belongs to something
    else. ``True`` means the live command is ``python -m football_ai run``.
    ``None`` means the process may be alive but its command cannot be read,
    so the caller must not guess a terminal status or an exit code.

    On Windows an exited process can still be opened while a handle remains.
    ``GetExitCodeProcess`` distinguishes that from ``STILL_ACTIVE``. ``os.kill``
    is not used there: signal 0 terminates the process.
    """

    if isinstance(pid, bool) or not isinstance(pid, int) or pid < 1:
        return False
    if os.name == "nt":
        return _windows_process_matches_engine(pid)
    proc_root = Path("/proc") / str(pid)
    if proc_root.exists():
        return _linux_engine_alive(proc_root)
    if Path("/proc").is_dir():
        return False
    return _posix_alive_without_cmdline(pid)


def _commit_exit(workspace: Path, run_id: str, exit_code: int) -> None:
    status = "succeeded" if exit_code == 0 else "failed"
    error = None if exit_code == 0 else _failure_text(workspace, run_id, exit_code)
    _commit(workspace, run_id, status=status, exit_code=exit_code, error=error, observed=True)


def _commit_inferred(workspace: Path, run_id: str) -> None:
    """Choose a terminal status without inventing an exit code."""

    payload = load_job(workspace, run_id)
    if payload is None or payload.get("status") != "started":
        return
    log_text, _truncated = _read_log(workspace, run_id, payload.get("log_path"))
    engine_error = _engine_error(log_text)
    stage_name, stage_message = _failed_stage(payload.get("output_dir"))
    if engine_error:
        status = "failed"
        error = engine_error
    elif stage_name is not None:
        status = "failed"
        error = _stage_failure(stage_name, stage_message)
    elif _manifest_readable(payload.get("output_dir")):
        status = "succeeded"
        error = None
    else:
        status = "failed"
        error = "分析进程已经不在运行，并且没有写出 run_manifest.json。"
    _commit(workspace, run_id, status=status, exit_code=None, error=error, observed=False)


def _commit(
    workspace: Path,
    run_id: str,
    *,
    status: str,
    exit_code: int | None,
    error: str | None,
    observed: bool,
) -> None:
    path = workspace / JOBS_DIR_NAME / f"{run_id}.json"
    with JOB_WRITE_LOCK:
        payload = _read_payload(path)
        if payload is None or payload.get("run_id") != run_id:
            return
        if payload.get("status") == "error":
            return
        current = payload.get("status")
        if not observed and current != "started":
            return
        if observed and current not in {"started", "succeeded", "failed"}:
            return
        clean_error = error if isinstance(error, str) and error.strip() else None
        stored_code: int | None
        if observed and isinstance(exit_code, int) and not isinstance(exit_code, bool):
            stored_code = exit_code
        else:
            stored_code = None
        same_status = current == status
        same_code = payload.get("exit_code") == stored_code
        same_error = (payload.get("error") or None) == clean_error
        if same_status and same_code and same_error and isinstance(payload.get("finished_at"), str):
            return
        if same_status and same_code and same_error and not observed:
            return
        payload["status"] = status
        payload["exit_code"] = stored_code
        payload["error"] = clean_error
        if not isinstance(payload.get("finished_at"), str) or not str(payload.get("finished_at")).strip():
            payload["finished_at"] = format_timestamp(utcnow())
        write_job_payload(path, payload)


def _failure_text(workspace: Path, run_id: str, exit_code: int) -> str:
    payload = load_job(workspace, run_id) or {}
    log_text, _truncated = _read_log(workspace, run_id, payload.get("log_path"))
    engine_error = _engine_error(log_text)
    if engine_error:
        return engine_error
    stage_name, stage_message = _failed_stage(payload.get("output_dir"))
    if stage_name is not None:
        return _stage_failure(stage_name, stage_message)
    return f"分析进程已退出，退出码为 {exit_code}。"


def _stage_failure(name: str, message: str | None) -> str:
    if message:
        return _limit(f"阶段 {name} 失败：{message}")
    return f"阶段 {name} 失败。"


def _view(workspace: Path, payload: Mapping[str, object], *, include_log: bool) -> dict[str, object]:
    view = started_view(payload)
    status = payload.get("status") if isinstance(payload.get("status"), str) else ""
    run_id = payload.get("run_id") if isinstance(payload.get("run_id"), str) else ""
    started_raw = payload.get("started_at") if isinstance(payload.get("started_at"), str) else ""
    finished_raw = payload.get("finished_at") if isinstance(payload.get("finished_at"), str) else ""
    if status == "started":
        finished_label = "尚未结束"
    elif finished_raw.strip():
        finished_label = finished_raw
    else:
        finished_label = "—"
    exit_code = payload.get("exit_code")
    if isinstance(exit_code, bool) or not isinstance(exit_code, int):
        exit_code = None
    error = payload.get("error") if isinstance(payload.get("error"), str) and payload.get("error") else None
    directory_state, progress = _progress(payload.get("output_dir"))
    stages, manifest_state = _stages(payload.get("output_dir"))
    log_text = ""
    log_truncated = False
    log_missing = True
    if include_log and run_id:
        log_missing = _log_file(workspace, run_id, payload.get("log_path")) is None
        if not log_missing:
            log_text, log_truncated = _read_log(workspace, run_id, payload.get("log_path"))
    view.update(
        {
            "href": view.get("jobs_href") or "",
            "status": status or "未知",
            "status_label": _STATUS_LABELS.get(status, "未知"),
            "status_kind": _STATUS_KIND.get(status, "no"),
            "started_at": started_raw.strip() or "未知",
            "started_at_raw": started_raw.strip(),
            "finished_at": finished_label,
            "exit_code": exit_code,
            "error": error,
            "error_brief": _limit(error, 160) if error else None,
            "video_filename": video_filename(payload.get("video_path")) or view.get("video_filename") or "未知",
            "directory_state": directory_state,
            "progress": progress,
            "stages": stages,
            "manifest_state": manifest_state,
            "log": log_text,
            "log_truncated": log_truncated,
            "log_missing": log_missing,
        }
    )
    return view


def _progress(raw_dir: object) -> tuple[str, tuple[dict[str, str], ...]]:
    directory = _output_dir(raw_dir)
    if directory is None:
        return "unknown", ()
    try:
        exists = directory.exists()
        is_dir = directory.is_dir()
    except OSError:
        return "unreadable", ()
    if not exists:
        return "missing", ()
    if not is_dir:
        return "not_directory", ()
    rows: list[dict[str, str]] = []
    for name in PROGRESS_FILES:
        marker = _marker(directory, name)
        present = False
        if marker is not None:
            try:
                present = marker.is_file()
            except OSError:
                present = False
        rows.append(
            {
                "name": name,
                "label": "已写出" if present else "还没有",
                "kind": "ok" if present else "no",
            }
        )
    return "ready", tuple(rows)


def _stages(raw_dir: object) -> tuple[tuple[dict[str, str], ...], str]:
    manifest, state = _load_manifest(raw_dir)
    if manifest is None:
        return (), state
    raw_stages = manifest.get("stages")
    if not isinstance(raw_stages, list):
        return (), "readable"
    rows: list[dict[str, str]] = []
    for item in raw_stages:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        status = item.get("status")
        if not isinstance(name, str) or not name.strip():
            continue
        status_text = status if isinstance(status, str) and status.strip() else "未知"
        rows.append({"name": name, "status": stage_status_label(status_text)})
    return tuple(rows), "readable"


def _failed_stage(raw_dir: object) -> tuple[str | None, str | None]:
    manifest, _state = _load_manifest(raw_dir)
    if manifest is None:
        return None, None
    raw_stages = manifest.get("stages")
    if not isinstance(raw_stages, list):
        return None, None
    for item in raw_stages:
        if not isinstance(item, dict) or item.get("status") != "failed":
            continue
        name = item.get("name") if isinstance(item.get("name"), str) and item.get("name") else "未知阶段"
        message = item.get("message") if isinstance(item.get("message"), str) and item.get("message").strip() else None
        return name, _limit(message) if message else None
    return None, None


def _manifest_readable(raw_dir: object) -> bool:
    manifest, _state = _load_manifest(raw_dir)
    return manifest is not None


def _load_manifest(raw_dir: object) -> tuple[dict[str, object] | None, str]:
    directory = _output_dir(raw_dir)
    if directory is None:
        return None, "unknown"
    path = _marker(directory, "run_manifest.json")
    if path is None:
        return None, "unknown"
    try:
        if not path.is_file():
            return None, "absent"
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None, "unreadable"
    if not isinstance(payload, dict):
        return None, "unreadable"
    return payload, "readable"


def _read_log(workspace: Path, run_id: str, raw_path: object) -> tuple[str, bool]:
    path = _log_file(workspace, run_id, raw_path)
    if path is None:
        return "", False
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            truncated = size > _LOG_TAIL_BYTES
            if truncated:
                handle.seek(size - _LOG_TAIL_BYTES)
            raw = handle.read(_LOG_TAIL_BYTES)
    except OSError:
        return "", False
    text = raw.decode("utf-8", errors="replace")
    if truncated:
        # Drop a partial first line left by seeking into the middle of the file.
        _prefix, separator, rest = text.partition("\n")
        text = rest if separator else text
    lines = text.splitlines()
    if len(lines) > _LOG_TAIL_LINES:
        lines = lines[-_LOG_TAIL_LINES:]
        truncated = True
    return "\n".join(lines), truncated


def _log_file(workspace: Path, run_id: str, raw_path: object) -> Path | None:
    try:
        expected = (workspace / JOBS_DIR_NAME / f"{run_id}.log").resolve()
        root = (workspace / JOBS_DIR_NAME).resolve()
    except OSError:
        return None
    if expected.parent != root or expected.suffix != ".log":
        return None
    if isinstance(raw_path, str) and raw_path.strip():
        try:
            candidate = Path(raw_path).resolve()
        except OSError:
            return None
        if candidate != expected:
            return None
    try:
        if not expected.is_file():
            return None
    except OSError:
        return None
    return expected


def _engine_error(log_text: str) -> str | None:
    found: str | None = None
    for line in log_text.splitlines():
        match = _ERROR_LINE.match(line.strip())
        if match is None:
            continue
        message = match.group(1).strip()
        if message:
            found = message
    if found is None:
        return None
    return _limit(found)


def _iter_payloads(workspace: Path) -> tuple[dict[str, object], ...]:
    directory = workspace / JOBS_DIR_NAME
    try:
        if not directory.is_dir():
            return ()
        paths = sorted(directory.glob("*.json"), key=lambda item: item.name)
    except OSError:
        return ()
    found: list[dict[str, object]] = []
    for path in paths:
        if not _RUN_ID_RE.fullmatch(path.stem):
            continue
        payload = _read_payload(path)
        if payload is None or payload.get("run_id") != path.stem:
            continue
        found.append(payload)
    return tuple(found)


def _read_payload(path: Path) -> dict[str, object] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def _output_dir(raw: object) -> Path | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    if "\x00" in raw:
        return None
    return Path(raw)


def _marker(directory: Path, name: str) -> Path | None:
    parts = Path(name).parts
    if not parts or any(part in {"", ".", ".."} for part in parts):
        return None
    return directory.joinpath(*parts)


def _limit(text: str | None, bound: int = _MESSAGE_LIMIT) -> str:
    if text is None:
        return ""
    clean = text.replace("\x00", "").strip()
    if len(clean) <= bound:
        return clean
    return clean[:bound].rstrip() + "…"


def _observed_exit_code(runner: object | None, run_id: str) -> int | str:
    if runner is None:
        return "unknown"
    method = getattr(runner, "observed_exit_code", None)
    if not callable(method):
        return "unknown"
    try:
        observed = method(run_id)
    except Exception:
        return "unknown"
    if isinstance(observed, bool):
        return "unknown"
    if isinstance(observed, int) or observed in {"running", "unknown"}:
        return observed
    return "unknown"


def _linux_engine_alive(proc_root: Path) -> bool | None:
    try:
        stat = (proc_root / "stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    end = stat.rfind(")")
    if end < 0 or end + 2 >= len(stat):
        return None
    state = stat[end + 2 :].split(" ", 1)[0]
    if state in {"Z", "X", "x"}:
        return False
    try:
        raw = (proc_root / "cmdline").read_bytes()
    except OSError:
        return None
    if not raw.strip(b"\x00"):
        return None
    parts = [part.decode("utf-8", errors="replace") for part in raw.split(b"\x00") if part]
    return _command_is_engine(parts)


def _posix_alive_without_cmdline(pid: int) -> bool | None:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return None
    except OSError:
        return None
    # Alive, but the command line cannot be checked. Do not call it finished.
    return None


# Windows reports this value from GetExitCodeProcess while the process is
# still running. A real exit code of 259 cannot be told apart from it. The
# engine exits 0 or 1, so that collision does not decide a job.
_WINDOWS_STILL_ACTIVE = 259
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_PROCESS_COMMAND_LINE_INFORMATION = 60


def _command_is_engine(parts: list[str]) -> bool:
    """True when argv contains the module name and the ``run`` subcommand."""

    return "football_ai" in parts and "run" in parts


def _exit_code_is_still_running(code: int) -> bool:
    """Whether a Windows exit code means the process has not exited."""

    return code == _WINDOWS_STILL_ACTIVE


def _command_line_from_process_buffer(raw: bytes, *, pointer_size: int, buffer_base: int) -> str | None:
    """Read the UTF-16 command line from a ``ProcessCommandLineInformation`` buffer.

    ``Buffer`` may be an offset from the start of ``raw`` (Windows 8.1 and
    later) or an absolute address inside the buffer we allocated.
    """

    if pointer_size not in {4, 8}:
        return None
    pointer_at = 8 if pointer_size == 8 else 4
    if len(raw) < pointer_at + pointer_size:
        return None
    length = int.from_bytes(raw[0:2], "little")
    if length % 2 != 0:
        return None
    pointer = int.from_bytes(raw[pointer_at : pointer_at + pointer_size], "little")
    header = pointer_at + pointer_size
    if buffer_base <= pointer < buffer_base + len(raw):
        start = pointer - buffer_base
    elif pointer < len(raw):
        start = pointer
    else:
        return None
    # The text follows the UNICODE_STRING header. A pointer into the header
    # itself is not a command line we can trust.
    if start < header or length == 0:
        return None
    end = start + length
    if end > len(raw):
        return None
    text = raw[start:end].decode("utf-16-le", errors="replace").rstrip("\x00")
    return text or None


def _windows_process_matches_engine(pid: int) -> bool | None:
    """Windows half of :func:`process_matches_engine`.

    Opening the process is not enough. After ``wait`` or ``kill`` the process
    object can remain until every handle is closed, and ``OpenProcess`` still
    succeeds. ``GetExitCodeProcess`` returns the real exit code in that case.
    """

    try:
        return _windows_process_matches_engine_checked(pid)
    except Exception:
        return None


def _windows_process_matches_engine_checked(pid: int) -> bool | None:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        err = ctypes.get_last_error()
        if err == 87:  # ERROR_INVALID_PARAMETER: no such process.
            return False
        return None
    try:
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return None
        if not _exit_code_is_still_running(int(code.value)):
            return False
        argv = _windows_argv(handle)
        if not argv:
            return None
        return _command_is_engine(argv)
    finally:
        kernel32.CloseHandle(handle)


def _windows_argv(handle: object) -> list[str] | None:
    import ctypes
    from ctypes import wintypes

    ntdll = ctypes.WinDLL("ntdll")
    query = ntdll.NtQueryInformationProcess
    query.argtypes = [
        wintypes.HANDLE,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_ulong),
    ]
    query.restype = ctypes.c_ulong

    # STATUS_INFO_LENGTH_MISMATCH, STATUS_BUFFER_TOO_SMALL, STATUS_BUFFER_OVERFLOW.
    too_small = {0xC0000004, 0xC0000023, 0x80000005}
    size = 512
    for _ in range(8):
        buf = ctypes.create_string_buffer(size)
        returned = ctypes.c_ulong(0)
        status = int(query(handle, _PROCESS_COMMAND_LINE_INFORMATION, buf, size, ctypes.byref(returned)))
        status &= 0xFFFFFFFF
        if status == 0:
            text = _command_line_from_process_buffer(
                buf.raw[:size],
                pointer_size=ctypes.sizeof(ctypes.c_void_p),
                buffer_base=ctypes.addressof(buf),
            )
            if text is None:
                return None
            return _split_windows_command_line(text)
        if status not in too_small:
            return None
        needed = int(returned.value)
        size = needed if needed > size else size * 2
        if size > 1024 * 1024:
            return None
    return None


def _split_windows_command_line(command: str) -> list[str] | None:
    import ctypes
    from ctypes import wintypes

    if command == "":
        return []
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    shell32.CommandLineToArgvW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_int)]
    shell32.CommandLineToArgvW.restype = ctypes.POINTER(wintypes.LPWSTR)
    kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
    kernel32.LocalFree.restype = wintypes.HLOCAL
    argc = ctypes.c_int(0)
    argv = shell32.CommandLineToArgvW(command, ctypes.byref(argc))
    if not argv:
        return None
    try:
        count = int(argc.value)
        if count < 0:
            return None
        return [argv[index] for index in range(count)]
    finally:
        kernel32.LocalFree(ctypes.cast(argv, wintypes.HLOCAL))
