"""Start the existing analysis CLI from the local workbench.

The browser submits a path and the flags ``football-ai run`` already accepts.
Empty optional numbers stay unset. They are never stored or forwarded as 0.
This module does not import Starlette and does not run detection itself.
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import string
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, quote, urlencode

from football_ai.config import ConfigError, load_config, resolve_config_path
from football_ai.errors import VideoNotFoundError, VideoUnreadableError
from football_ai.pipeline import format_timestamp, new_run_id, utcnow
from football_ai.video.files import ensure_readable_video
from football_ai.web.discovery import video_filename

JOBS_DIR_NAME = ".jobs"
JOB_SCHEMA_VERSION = 1
VIDEO_SUFFIXES = frozenset(
    {".mp4", ".mov", ".mkv", ".avi", ".ts", ".m2ts", ".m4v", ".mpeg", ".mpg", ".webm"}
)
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}\Z")
# One lock for every rewrite of a ``.jobs/*.json`` file. Analysis artifacts
# are never written under this lock.
JOB_WRITE_LOCK = threading.Lock()
_FLOAT_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z")
_INT_RE = re.compile(r"\d+\Z")
_TRUTHY = frozenset({"1", "true", "yes", "on"})
_DEVICES = frozenset({"auto", "cpu", "cuda"})
_BROWSE_LIST_LIMIT = 400
_BROWSE_SCAN_LIMIT = 5000
MAX_FORM_BYTES = 64 * 1024


class WorkbenchStartError(Exception):
    """The engine process was not started. The message is safe to show."""


@dataclass(frozen=True)
class FormValues:
    """Raw form text, used to redraw the page. Blank stays blank."""

    video: str = ""
    config: str = ""
    output: str = ""
    start: str = ""
    duration: str = ""
    model: str = ""
    frame_stride: str = ""
    max_frames: str = ""
    save_annotated: bool = False
    device: str = ""
    browse: str = ""


@dataclass(frozen=True)
class StartSpec:
    """Validated inputs. ``None`` means the CLI flag is omitted."""

    video_path: Path
    config_path: Path | None
    output_workspace: Path
    start_sec: float | None
    duration_sec: float | None
    model: str | None
    frame_stride: int | None
    max_frames: int | None
    save_annotated: bool | None
    device: str | None


@dataclass(frozen=True)
class RunLaunch:
    """One start of ``python -m football_ai run``."""

    run_id: str
    video_path: Path
    config_path: Path | None
    output_workspace: Path
    output_dir: Path
    start_sec: float | None
    duration_sec: float | None
    model: str | None
    frame_stride: int | None
    max_frames: int | None
    save_annotated: bool | None
    device: str | None
    cwd: Path
    argv: tuple[str, ...]
    log_path: Path


@dataclass(frozen=True)
class BrowseEntry:
    name: str
    kind: str
    href: str
    hint: str


@dataclass(frozen=True)
class BrowseView:
    requested: str
    path: str | None
    error: str | None
    parent_href: str | None
    entries: tuple[BrowseEntry, ...]
    truncated: bool
    use_as_video: str | None = None


def parse_start_form(
    fields: Mapping[str, object],
    *,
    workspace: Path,
    cwd: Path,
) -> tuple[StartSpec | None, FormValues, tuple[str, ...]]:
    """Validate a posted form.

    A blank optional field becomes ``None`` on the spec and stays ``""`` on
    the values used to redraw the form. It does not become 0.
    """

    if any(not isinstance(value, str) for value in fields.values()):
        return None, FormValues(), ("不能通过浏览器上传视频。请填写这台电脑上的文件路径。",)

    texts = {key: value for key, value in fields.items() if isinstance(value, str)}
    values = _form_values(texts)
    errors: list[str] = []

    video_path = _parse_video(values.video, cwd, errors)
    config_path = _parse_config(values.config, cwd, errors)
    output_workspace = _parse_output(values.output, workspace, cwd, errors)
    start_sec = _parse_start(values.start, errors)
    duration_sec = _parse_duration(values.duration, errors)
    model = _parse_model(values.model, errors)
    frame_stride = _parse_positive_int(values.frame_stride, "抽帧间隔", errors)
    max_frames = _parse_positive_int(values.max_frames, "最大帧数", errors)
    save_annotated = _parse_save_annotated(texts, errors)
    device = _parse_device(values.device, errors)

    if errors or video_path is None or output_workspace is None:
        return None, values, tuple(errors)
    spec = StartSpec(
        video_path=video_path,
        config_path=config_path,
        output_workspace=output_workspace,
        start_sec=start_sec,
        duration_sec=duration_sec,
        model=model,
        frame_stride=frame_stride,
        max_frames=max_frames,
        save_annotated=save_annotated,
        device=device,
    )
    return spec, values, ()


def prepare_launch(spec: StartSpec, *, workspace: Path, cwd: Path) -> RunLaunch:
    """Choose a run id and the argv the existing CLI understands."""

    site = _absolute_dir(workspace, cwd)
    for _ in range(8):
        run_id = new_run_id(utcnow())
        output_dir = spec.output_workspace / run_id
        if output_dir.exists() or job_file(site, run_id).exists():
            continue
        launch = RunLaunch(
            run_id=run_id,
            video_path=spec.video_path,
            config_path=spec.config_path,
            output_workspace=spec.output_workspace,
            output_dir=output_dir,
            start_sec=spec.start_sec,
            duration_sec=spec.duration_sec,
            model=spec.model,
            frame_stride=spec.frame_stride,
            max_frames=spec.max_frames,
            save_annotated=spec.save_annotated,
            device=spec.device,
            cwd=cwd,
            argv=(),
            log_path=site / JOBS_DIR_NAME / f"{run_id}.log",
        )
        return RunLaunch(
            run_id=launch.run_id,
            video_path=launch.video_path,
            config_path=launch.config_path,
            output_workspace=launch.output_workspace,
            output_dir=launch.output_dir,
            start_sec=launch.start_sec,
            duration_sec=launch.duration_sec,
            model=launch.model,
            frame_stride=launch.frame_stride,
            max_frames=launch.max_frames,
            save_annotated=launch.save_annotated,
            device=launch.device,
            cwd=launch.cwd,
            argv=tuple(build_cli_argv(launch)),
            log_path=launch.log_path,
        )
    raise WorkbenchStartError("无法分配新的运行编号。请再试一次。")


def build_cli_argv(launch: RunLaunch) -> list[str]:
    """Argv for the current interpreter. Omitted options are left off the list."""

    argv = [
        sys.executable,
        "-m",
        "football_ai",
        "run",
        "--video",
        str(launch.video_path),
        "--output",
        str(launch.output_dir),
        "--run-id",
        launch.run_id,
    ]
    if launch.config_path is not None:
        argv.extend(["--config", str(launch.config_path)])
    if launch.start_sec is not None:
        argv.extend(["--start", _cli_number(launch.start_sec)])
    if launch.duration_sec is not None:
        argv.extend(["--duration", _cli_number(launch.duration_sec)])
    if launch.model is not None:
        argv.extend(["--model", launch.model])
    if launch.frame_stride is not None:
        argv.extend(["--frame-stride", str(launch.frame_stride)])
    if launch.max_frames is not None:
        argv.extend(["--max-frames", str(launch.max_frames)])
    if launch.save_annotated is True:
        argv.append("--save-annotated")
    if launch.device is not None:
        argv.extend(["--device", launch.device])
    return argv


class CliRunner:
    """Spawn ``football-ai run`` and return once the process exists.

    The run directory is created by that process, not by this runner.
    Stdout and stderr go to the hidden job log. ``watch`` reaps the child
    and reports the exit code so the job record can leave ``started``.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._processes: dict[str, object] = {}
        self._exit_codes: dict[str, int] = {}
        self._watched: set[str] = set()

    def start(self, launch: RunLaunch) -> int:
        launch.log_path.parent.mkdir(parents=True, exist_ok=True)
        header = (shlex.join(launch.argv) + "\n").encode("utf-8")
        flags = _process_flags()
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        try:
            with launch.log_path.open("ab") as handle:
                handle.write(header)
                handle.flush()
                process = subprocess.Popen(
                    list(launch.argv),
                    cwd=str(launch.cwd),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    **flags,
                )
        except OSError as exc:
            raise WorkbenchStartError(f"无法启动分析进程：{exc}") from exc
        if isinstance(process.pid, bool) or not isinstance(process.pid, int) or process.pid < 1:
            raise WorkbenchStartError("分析进程没有返回有效的进程号，不能把它记成已经启动。")
        with self._lock:
            self._processes[launch.run_id] = process
        return process.pid

    def watch(self, run_id: str, on_exit: Callable[[str, int], None]) -> None:
        """Reap ``run_id`` after its job file exists. Call this after ``write_job``."""

        with self._lock:
            if run_id in self._watched:
                return
            self._watched.add(run_id)
            process = self._processes.get(run_id)
        if process is None:
            return
        thread = threading.Thread(
            target=self._reap,
            args=(run_id, process, on_exit),
            name=f"football-ai-job-{run_id}",
            daemon=True,
        )
        thread.start()

    def observed_exit_code(self, run_id: str) -> int | str:
        """Return an exit code, ``running``, or ``unknown``.

        An integer is the code this runner saw, including 0. ``unknown`` means
        this process did not start the job, so the caller must not invent a code.
        """

        with self._lock:
            if run_id in self._exit_codes:
                return self._exit_codes[run_id]
            process = self._processes.get(run_id)
        if process is None:
            return "unknown"
        poll = getattr(process, "poll", None)
        if not callable(poll):
            return "unknown"
        try:
            code = poll()
        except Exception:
            return "unknown"
        if code is None:
            return "running"
        if isinstance(code, bool) or not isinstance(code, int):
            return "unknown"
        with self._lock:
            self._exit_codes[run_id] = code
        return code

    def _reap(self, run_id: str, process: object, on_exit: Callable[[str, int], None]) -> None:
        wait = getattr(process, "wait", None)
        if not callable(wait):
            return
        try:
            code = wait()
        except Exception:
            return
        if isinstance(code, bool) or not isinstance(code, int):
            return
        with self._lock:
            self._exit_codes[run_id] = code
        try:
            on_exit(run_id, code)
        except Exception:
            return


def write_job(
    workspace: Path,
    launch: RunLaunch,
    *,
    status: str,
    pid: int | None,
    error: str | None,
) -> Path:
    """Write ``.jobs/<run_id>.json`` under the site workspace.

    The file is hidden from the match library. It is not a ``run_manifest.json``.
    """

    if status not in {"started", "error"}:
        raise WorkbenchStartError(f"未知的启动状态 {status!r}。")
    if isinstance(pid, bool) or (pid is not None and pid < 1):
        raise WorkbenchStartError("进程号必须大于 0，空着就保持为空。")
    payload = {
        "schema_version": JOB_SCHEMA_VERSION,
        "kind": "analysis_start",
        "status": status,
        "run_id": launch.run_id,
        "output_dir": str(launch.output_dir),
        "output_workspace": str(launch.output_workspace),
        "video_path": str(launch.video_path),
        "config_path": _json_path(launch.config_path),
        "start_sec": launch.start_sec,
        "duration_sec": launch.duration_sec,
        "model": launch.model,
        "frame_stride": launch.frame_stride,
        "max_frames": launch.max_frames,
        "save_annotated": True if launch.save_annotated is True else None,
        "device": launch.device,
        "pid": pid,
        "started_at": format_timestamp(utcnow()),
        "finished_at": None,
        "exit_code": None,
        "cwd": str(launch.cwd),
        "argv": list(launch.argv),
        "log_path": str(launch.log_path),
        "error": error,
    }
    path = job_file(workspace, launch.run_id)
    with JOB_WRITE_LOCK:
        write_job_payload(path, payload)
    return path


def write_job_payload(path: Path, payload: Mapping[str, object]) -> None:
    """Atomically replace one job JSON file. Does not touch a run directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def job_file(workspace: Path, run_id: str) -> Path:
    if not isinstance(run_id, str) or _RUN_ID_RE.fullmatch(run_id) is None:
        raise WorkbenchStartError("运行编号不能作为文件名。")
    return workspace / JOBS_DIR_NAME / f"{run_id}.json"


def load_job(workspace: Path, raw_id: object) -> dict[str, object] | None:
    """Read one start record. Reject ids that could leave ``.jobs``."""

    if not isinstance(raw_id, str) or _RUN_ID_RE.fullmatch(raw_id) is None:
        return None
    path = workspace / JOBS_DIR_NAME / f"{raw_id}.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("run_id") != raw_id:
        return None
    return payload


def started_view(payload: Mapping[str, object]) -> dict[str, object]:
    """Template fields. Missing optional numbers stay descriptive, not 0."""

    status = payload.get("status") if isinstance(payload.get("status"), str) else ""
    started = status == "started"
    if status == "succeeded":
        status_label = "已完成"
    elif status == "failed":
        status_label = "失败"
    elif status == "started":
        status_label = "已启动"
    else:
        status_label = "未能启动"
    pid = payload.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid < 1:
        pid_value = None
    else:
        pid_value = pid
    config_path = payload.get("config_path")
    run_id = payload.get("run_id")
    jobs_href = None
    if isinstance(run_id, str) and _RUN_ID_RE.fullmatch(run_id):
        jobs_href = "/jobs/view?id=" + quote(run_id, safe="")
    return {
        "run_id": run_id if isinstance(run_id, str) else "未知",
        "jobs_href": jobs_href,
        "output_dir": payload.get("output_dir") if isinstance(payload.get("output_dir"), str) else "未知",
        "video_filename": video_filename(payload.get("video_path")) or "未知",
        "status": status or "未知",
        "started": started,
        "status_label": status_label,
        "error": payload.get("error") if isinstance(payload.get("error"), str) and payload.get("error") else None,
        "pid": pid_value,
        "start": _seconds_label(payload.get("start_sec"), omitted="沿用配置"),
        "duration": _seconds_label(payload.get("duration_sec"), omitted="沿用配置（默认一直到视频结束）"),
        "max_frames": _count_label(payload.get("max_frames"), omitted="不限制"),
        "frame_stride": _count_label(payload.get("frame_stride"), omitted="沿用配置"),
        "model": payload.get("model") if isinstance(payload.get("model"), str) and payload.get("model") else "沿用配置",
        "device": payload.get("device") if isinstance(payload.get("device"), str) and payload.get("device") else "沿用配置",
        "save_annotated": "写出标注视频" if payload.get("save_annotated") is True else "沿用配置",
        "config": config_path if isinstance(config_path, str) and config_path else "与命令行相同的默认配置",
    }


def list_directory(raw: str, *, cwd: Path, values: FormValues) -> BrowseView:
    """List one local folder. This does not start a run or upload a file."""

    text = _strip_quotes(raw.strip())
    if not text:
        return BrowseView(
            requested="",
            path=None,
            error="请先填写要浏览的文件夹。",
            parent_href=None,
            entries=(),
            truncated=False,
        )
    if "://" in text or "\x00" in text:
        return BrowseView(
            requested=text,
            path=None,
            error="请填写这台电脑上的文件夹，而不是网址。",
            parent_href=None,
            entries=(),
            truncated=False,
        )
    path = _resolve_path(text, cwd)
    if not path.exists():
        return BrowseView(
            requested=text,
            path=None,
            error="找不到这个文件夹。",
            parent_href=None,
            entries=(),
            truncated=False,
        )
    if path.is_file():
        parent = path.parent
        listing = _list_children(parent, values=values, video=str(path))
        return BrowseView(
            requested=str(path),
            path=str(parent),
            error="这是文件，不是文件夹。可以把它用作视频路径。",
            parent_href=listing.parent_href,
            entries=listing.entries,
            truncated=listing.truncated,
            use_as_video=str(path),
        )
    if not path.is_dir():
        return BrowseView(
            requested=text,
            path=None,
            error="这个路径不是文件夹。",
            parent_href=None,
            entries=(),
            truncated=False,
        )
    return _list_children(path, values=values, video=values.video)


def browse_shortcuts(values: FormValues) -> tuple[tuple[str, str], ...]:
    """Links that open a local folder. No account name is built in."""

    items: list[tuple[str, str]] = [("用户主目录", str(Path.home()))]
    if os.name == "nt":
        for letter in string.ascii_uppercase:
            root = f"{letter}:\\"
            if Path(root).exists():
                items.append((f"{letter}:", root))
    else:
        items.append(("根目录", "/"))
    return tuple(
        (label, analyze_href(values, browse=path, video=values.video or None)) for label, path in items
    )


def analyze_href(
    values: FormValues,
    *,
    browse: str | None = None,
    video: str | None = None,
) -> str:
    """GET URL that only redisplays the form."""

    video_text = values.video if video is None else video
    browse_text = values.browse if browse is None else browse
    data = {
        "video": video_text,
        "browse": browse_text,
        "config": values.config,
        "output": values.output,
        "start": values.start,
        "duration": values.duration,
        "model": values.model,
        "frame_stride": values.frame_stride,
        "max_frames": values.max_frames,
        "device": values.device,
    }
    if values.save_annotated:
        data["save_annotated"] = "yes"
    pairs = [(key, value) for key, value in data.items() if value]
    if not pairs:
        return "/analyze"
    return "/analyze?" + urlencode(pairs)


def fields_from_urlencoded(text: str) -> dict[str, str]:
    """Read one application/x-www-form-urlencoded body. No file parts exist."""

    parsed = parse_qs(text, keep_blank_values=True, strict_parsing=False)
    fields: dict[str, str] = {}
    for key, values in parsed.items():
        if not isinstance(key, str) or not values:
            continue
        value = values[0]
        if isinstance(value, str):
            fields[key] = value
    return fields


def values_from_mapping(fields: Mapping[str, object]) -> FormValues:
    texts = {key: value for key, value in fields.items() if isinstance(value, str)}
    return _form_values(texts)


def _list_children(path: Path, *, values: FormValues, video: str) -> BrowseView:
    parent_href = None
    if path.parent != path:
        parent_href = analyze_href(values, browse=str(path.parent), video=video or None)
    entries: list[BrowseEntry] = []
    truncated = False
    try:
        children = path.iterdir()
    except OSError:
        return BrowseView(
            requested=str(path),
            path=str(path),
            error="无法读取这个文件夹。",
            parent_href=parent_href,
            entries=(),
            truncated=False,
        )
    for index, child in enumerate(children):
        if index >= _BROWSE_SCAN_LIMIT:
            truncated = True
            break
        if not child.name or child.name.startswith("."):
            continue
        try:
            if child.is_dir():
                kind = "dir"
            elif child.is_file():
                kind = "file"
            else:
                continue
        except OSError:
            continue
        hint = "文件夹" if kind == "dir" else _file_hint(child)
        target_video = str(child) if kind == "file" else video
        target_browse = str(child) if kind == "dir" else str(path)
        entries.append(
            BrowseEntry(
                name=child.name + ("/" if kind == "dir" else ""),
                kind=kind,
                href=analyze_href(values, browse=target_browse, video=target_video or None),
                hint=hint,
            )
        )
    entries.sort(key=lambda item: (item.kind != "dir", item.name.casefold()))
    if len(entries) > _BROWSE_LIST_LIMIT:
        entries = entries[:_BROWSE_LIST_LIMIT]
        truncated = True
    return BrowseView(
        requested=str(path),
        path=str(path),
        error=None,
        parent_href=parent_href,
        entries=tuple(entries),
        truncated=truncated,
    )


def _file_hint(path: Path) -> str:
    if path.suffix.lower() in VIDEO_SUFFIXES:
        return "常见转播格式"
    return "文件"


def _form_values(fields: Mapping[str, str]) -> FormValues:
    def text(name: str) -> str:
        value = fields.get(name, "")
        return value if isinstance(value, str) else ""

    return FormValues(
        video=text("video"),
        config=text("config"),
        output=text("output"),
        start=text("start"),
        duration=text("duration"),
        model=text("model"),
        frame_stride=text("frame_stride"),
        max_frames=text("max_frames"),
        save_annotated=_is_truthy(text("save_annotated")),
        device=text("device"),
        browse=text("browse"),
    )


def _parse_video(raw: str, cwd: Path, errors: list[str]) -> Path | None:
    text = _strip_quotes(raw.strip())
    if not text:
        errors.append("请填写本机视频路径。不要通过浏览器上传视频。")
        return None
    if "://" in text or "\x00" in text:
        errors.append("请填写这台电脑上的文件路径，而不是网址。")
        return None
    candidate = _resolve_path(text, cwd)
    try:
        return ensure_readable_video(candidate)
    except VideoNotFoundError:
        errors.append("找不到这个视频文件。请确认路径是这台电脑上的文件。")
    except VideoUnreadableError:
        errors.append("这个路径不是可读的视频文件。请填写文件本身，而不是文件夹。")
    return None


def _parse_config(raw: str, cwd: Path, errors: list[str]) -> Path | None:
    text = _strip_quotes(raw.strip())
    if text:
        if "://" in text or "\x00" in text:
            errors.append("配置必须是本机 YAML 文件路径。")
            return None
        path = _resolve_path(text, cwd)
        if not path.is_file():
            errors.append("找不到这个配置文件。")
            return None
        try:
            load_config(path)
        except ConfigError as exc:
            errors.append(f"配置文件不能用：{exc}")
            return None
        return path
    try:
        found = resolve_config_path(None, cwd=cwd)
    except ConfigError as exc:
        errors.append(f"配置文件不能用：{exc}")
        return None
    if found is None:
        return None
    try:
        load_config(found)
    except ConfigError as exc:
        errors.append(f"配置文件不能用：{exc}")
    return None


def _parse_output(raw: str, workspace: Path, cwd: Path, errors: list[str]) -> Path | None:
    text = _strip_quotes(raw.strip())
    if not text:
        destination = _absolute_dir(workspace, cwd)
    else:
        if "://" in text or "\x00" in text:
            errors.append("输出工作区必须是本机文件夹路径。")
            return None
        destination = _resolve_path(text, cwd)
    try:
        is_file = destination.exists() and not destination.is_dir()
    except OSError:
        errors.append("无法确认输出工作区是不是文件夹。")
        return None
    if is_file:
        errors.append("输出工作区必须是文件夹。当前路径是一个文件。")
        return None
    return destination


def _parse_start(raw: str, errors: list[str]) -> float | None:
    number, error = _optional_float(raw, "起点")
    if error is not None:
        errors.append(error + "留空则使用配置，不会改成 0。")
        return None
    if number is not None and number < 0:
        errors.append("起点必须大于等于 0 秒。留空则使用配置。")
        return None
    return number


def _parse_duration(raw: str, errors: list[str]) -> float | None:
    number, error = _optional_float(raw, "时长")
    if error is not None:
        errors.append(error + "留空表示一直分析到视频结束，不会写成 0。")
        return None
    if number is not None and not number > 0:
        errors.append("时长必须大于 0 秒。留空表示一直分析到视频结束，不要填 0。")
        return None
    return number


def _parse_model(raw: str, errors: list[str]) -> str | None:
    text = raw.strip()
    if not text:
        return None
    if any(char in text for char in "\r\n\x00"):
        errors.append("模型名不能换行。留空则使用配置。")
        return None
    return text


def _parse_positive_int(raw: str, label: str, errors: list[str]) -> int | None:
    text = raw.strip()
    if not text:
        return None
    if _INT_RE.fullmatch(text) is None:
        errors.append(f"{label}必须是整数。留空不会被当成 0。")
        return None
    number = int(text)
    if number < 1:
        errors.append(f"{label}必须大于等于 1。留空表示使用配置或不限制，不能填 0。")
        return None
    return number


def _parse_save_annotated(fields: Mapping[str, str], errors: list[str]) -> bool | None:
    if "save_annotated" not in fields:
        return None
    text = fields.get("save_annotated", "").strip().lower()
    if text == "":
        return None
    if text in _TRUTHY:
        return True
    errors.append("保存标注视频只能勾选。不勾选则沿用配置，不能填成 0。")
    return None


def _parse_device(raw: str, errors: list[str]) -> str | None:
    text = raw.strip()
    if not text:
        return None
    if text not in _DEVICES:
        errors.append("设备只能是 auto、cpu 或 cuda。留空则使用配置，不会改成 auto。")
        return None
    return text


def _optional_float(raw: str, label: str) -> tuple[float | None, str | None]:
    text = raw.strip()
    if not text:
        return None, None
    if _FLOAT_RE.fullmatch(text) is None:
        return None, f"{label}不是有效数字。"
    number = float(text)
    if not math.isfinite(number):
        return None, f"{label}必须是有限数字。"
    return number, None


def _is_truthy(raw: str) -> bool:
    return raw.strip().lower() in _TRUTHY


def _strip_quotes(text: str) -> str:
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        return text[1:-1].strip()
    return text


def _resolve_path(text: str, cwd: Path) -> Path:
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = cwd / path
    try:
        return path.resolve()
    except OSError:
        return path.absolute()


def _absolute_dir(path: Path, cwd: Path) -> Path:
    candidate = path.expanduser()
    if not candidate.is_absolute():
        candidate = cwd / candidate
    try:
        return candidate.resolve()
    except OSError:
        return candidate.absolute()


def _cli_number(value: float) -> str:
    text = format(value, ".12g")
    if text.lower() in {"nan", "inf", "-inf"}:
        raise WorkbenchStartError("参数不是有限数字，已取消启动。")
    return text


def _json_path(path: Path | None) -> str | None:
    if path is None:
        return None
    return str(path)


def _process_flags() -> dict[str, object]:
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP
        no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return {"creationflags": flags | no_window}
    return {"start_new_session": True}


def _seconds_label(value: object, *, omitted: str) -> str:
    if value is None:
        return omitted
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return "未知"
    return f"{format(float(value), '.12g')} 秒"


def _count_label(value: object, *, omitted: str) -> str:
    if value is None:
        return omitted
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return "未知"
    return str(value)
