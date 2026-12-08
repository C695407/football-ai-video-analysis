"""Read-only runtime check for the local workbench.

This reports whether a basic ``football-ai`` analysis can start on this
computer. It does not install packages, change ``PATH``, download a model,
start a run, or accept a command from the request.

Basic analysis is the CLI (``football-ai run`` / probe / clip / frames).
That path needs Python 3.11+, the ``football_ai`` package, the ``ml`` extra
(torch, ultralytics, cv2), ffmpeg, ffprobe, and a writable workspace.
The ``ocr`` extra, the ``web`` extra, and a visible CUDA device are reported
and are not required for ``ready``. The workbench can be serving this page
and the check still imports starlette, jinja2, and uvicorn on their own;
``football-ai run`` does not import them.

``passed`` on the GPU check means torch listed a CUDA device. It does not
mean the analysis engine will succeed on that GPU, and it does not change
the device chosen on the analysis page.

``not_applicable`` is a valid status for an optional check that does not
apply. These nine checks always apply, so a live report uses ``passed``,
``failed``, or ``warning``.

The only write is an empty temporary file in the workspace, created and
deleted to prove the directory can accept a run. A failed check is data.
It must not escape this module.
"""

from __future__ import annotations

import importlib
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from football_ai.errors import MissingDependencyError, MissingOCRDependencyError
from football_ai.pipeline import format_timestamp, utcnow
from football_ai.video.process import run_command
from football_ai.web.gpu import GpuStatus, probe_local_gpu, unavailable_gpu

# Video probing waits up to PROBE_TIMEOUT_SEC because ffprobe reads a file.
# ``-version`` is a fixed argv and must not hold a settings request that long.
VERSION_TIMEOUT_SEC = 10.0
_MIN_PYTHON = (3, 11, 0)
_STAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_STATUSES = frozenset({"passed", "failed", "warning", "not_applicable"})
_REQUIRED_STATUSES = frozenset({"passed", "failed"})
_WORKSPACE_PROBE_PREFIX = ".football-ai-envcheck-"
_GPU_NOTE = "visible_cuda_is_not_engine_success"
_GPU_CAVEAT = "看见 CUDA 不表示分析引擎会在 GPU 上成功，也不改变分析工作台里的设备选项。"

LIVE_CHECK_IDS: tuple[str, ...] = (
    "python",
    "football_ai",
    "ml",
    "ocr",
    "web",
    "ffmpeg",
    "ffprobe",
    "workspace",
    "gpu",
)
REQUIRED_CHECK_IDS = frozenset({"python", "football_ai", "ml", "ffmpeg", "ffprobe", "workspace"})
_ITEM_IDS = frozenset(LIVE_CHECK_IDS) | {"environment"}
_ML_IMPORTS = ("torch", "cv2", "ultralytics")
_ML_LABELS = {
    "torch": "PyTorch（torch）",
    "cv2": "OpenCV（cv2）",
    "ultralytics": "Ultralytics",
}
_WEB_MODULES = ("starlette", "jinja2", "uvicorn")
_VERSION_ARGV = {
    "ffmpeg": ("ffmpeg", "-version"),
    "ffprobe": ("ffprobe", "-version"),
}
_VERSION_ARGV_SET = frozenset(_VERSION_ARGV.values())
_IMPORT_FAILURES = (ImportError, MissingDependencyError, MissingOCRDependencyError)
_WORKSPACE_MESSAGES = {
    "missing": "工作区不存在。基础分析需要一个可写目录。",
    "not_directory": "工作区不是目录。基础分析需要一个可写目录。",
    "not_writable": "工作区不可写。基础分析需要把运行结果写到这里。",
}
_GUARD_MESSAGES = {
    "python": "Python 检查失败。基础分析需要 Python 3.11 或更高版本。",
    "football_ai": "无法确认 football_ai 是否可导入。没有把它当成可用。",
    "ml": "检测依赖检查失败。基础分析需要 torch、ultralytics 和 cv2。",
    "ocr": "球衣 OCR 检查失败。这不影响基础分析是否就绪。",
    "web": "工作台依赖检查失败。这不影响命令行基础分析是否就绪。",
    "ffmpeg": "ffmpeg 检查失败。没有把它当成可用。",
    "ffprobe": "ffprobe 检查失败。没有把它当成可用。",
    "workspace": "工作区检查失败。没有把它当成可写。",
    "gpu": "显卡探测失败。没有写成有显卡。GPU 不是基础分析的必要条件。",
    "environment": "环境检查没有完成。没有把它当成已就绪。",
}


@dataclass(frozen=True)
class CheckItem:
    """One runtime fact. ``required`` is about basic analysis, not the workbench shell."""

    id: str
    status: str
    required: bool
    message: str
    detail: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.id not in _ITEM_IDS:
            raise ValueError("unknown environment check")
        if self.status not in _STATUSES:
            raise ValueError("unknown environment check status")
        if self.required and self.status not in _REQUIRED_STATUSES:
            raise ValueError("a required check is passed or failed")
        if not isinstance(self.message, str) or not self.message.strip():
            raise ValueError("environment check message is required")
        if len(self.message) > 500:
            raise ValueError("environment check message is too long")
        if not isinstance(self.detail, dict):
            raise ValueError("environment check detail must be a dict")

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "status": self.status,
            "required": self.required,
            "message": self.message,
            "detail": _public_detail(self.detail),
        }


@dataclass(frozen=True)
class EnvironmentReport:
    """Result of one read-only pass. ``ready`` follows the required checks."""

    checks: tuple[CheckItem, ...]
    checked_at: str
    ready: bool = field(init=False)

    def __post_init__(self) -> None:
        if _STAMP.fullmatch(self.checked_at) is None:
            raise ValueError("checked_at must be a UTC timestamp")
        if not self.checks:
            raise ValueError("environment report needs checks")
        seen: set[str] = set()
        for item in self.checks:
            if not isinstance(item, CheckItem):
                raise ValueError("checks must be CheckItem values")
            if item.id in seen:
                raise ValueError("duplicate environment check")
            seen.add(item.id)
        object.__setattr__(
            self,
            "ready",
            all(item.status == "passed" for item in self.checks if item.required),
        )

    @property
    def required_failures(self) -> tuple[CheckItem, ...]:
        return tuple(item for item in self.checks if item.required and item.status != "passed")

    def as_dict(self) -> dict[str, object]:
        return {
            "ok": True,
            "ready": self.ready,
            "checked_at": self.checked_at,
            "checks": [item.as_dict() for item in self.checks],
        }


def unavailable_environment(now: Callable[[], datetime] | None = None) -> EnvironmentReport:
    """A report used when the check itself could not finish."""

    moment = utcnow() if now is None else now()
    return EnvironmentReport(
        checks=(
            CheckItem(
                id="environment",
                status="failed",
                required=True,
                message=_GUARD_MESSAGES["environment"],
                detail={"reason": "error"},
            ),
        ),
        checked_at=format_timestamp(moment),
    )


def check_environment(
    workspace: str | Path,
    *,
    version_info: object | None = None,
    version_text: str | None = None,
    executable: str | None = None,
    import_module: Callable[[str], object] | None = None,
    run_tool: Callable[[tuple[str, ...], float], object] | None = None,
    gpu_probe: Callable[[], object] | None = None,
    workspace_problem: Callable[[Path], object] | None = None,
    now: Callable[[], datetime] | None = None,
) -> EnvironmentReport:
    """Check this interpreter, imports, ffmpeg/ffprobe, workspace, and GPU.

    Optional callables are for tests. The HTTP handler does not pass them
    and does not take a command, a package name, or a path from the client.
    ``AssertionError`` is re-raised so a test fails in the open. Any other
    error becomes a report and does not escape to the web process.
    """

    try:
        return _build(
            Path(workspace),
            version_info=version_info,
            version_text=version_text,
            executable=executable,
            import_module=import_module,
            run_tool=run_tool,
            gpu_probe=gpu_probe,
            workspace_problem=workspace_problem,
            now=now,
        )
    except AssertionError:
        raise
    except Exception:
        return _fallback(now)


def execute_version_command(argv: Sequence[str], timeout: float) -> subprocess.CompletedProcess[str]:
    """Run ``ffmpeg -version`` or ``ffprobe -version`` and nothing else.

    The argument list is fixed. A shell string, a media path, or a timeout
    above :data:`VERSION_TIMEOUT_SEC` is refused before a process starts.
    """

    fixed = tuple(argv)
    if fixed not in _VERSION_ARGV_SET:
        raise ValueError("environment check refuses this command")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ValueError("environment check refuses this timeout")
    if timeout <= 0 or float(timeout) > VERSION_TIMEOUT_SEC:
        raise ValueError("environment check refuses this timeout")
    return run_command(fixed, float(timeout))


def _fallback(now: Callable[[], datetime] | None) -> EnvironmentReport:
    try:
        return unavailable_environment(now=now)
    except Exception:
        return unavailable_environment()


def _build(
    workspace: Path,
    *,
    version_info: object | None,
    version_text: str | None,
    executable: str | None,
    import_module: Callable[[str], object] | None,
    run_tool: Callable[[tuple[str, ...], float], object] | None,
    gpu_probe: Callable[[], object] | None,
    workspace_problem: Callable[[Path], object] | None,
    now: Callable[[], datetime] | None,
) -> EnvironmentReport:
    moment = utcnow() if now is None else now()
    stamp = format_timestamp(moment)
    importer = _import_distribution if import_module is None else import_module
    runner = execute_version_command if run_tool is None else run_tool
    probe = _default_gpu if gpu_probe is None else gpu_probe
    problem = _workspace_problem if workspace_problem is None else workspace_problem
    checks = (
        _guard("python", lambda: _python_check(version_info, version_text, executable)),
        _guard("football_ai", lambda: _football_ai_check(importer)),
        _guard("ml", lambda: _ml_check(importer)),
        _guard("ocr", lambda: _ocr_check(importer)),
        _guard("web", lambda: _web_check(importer)),
        _guard("ffmpeg", lambda: _tool_check("ffmpeg", runner)),
        _guard("ffprobe", lambda: _tool_check("ffprobe", runner)),
        _guard("workspace", lambda: _workspace_check(workspace, problem)),
        _guard("gpu", lambda: _gpu_check(probe)),
    )
    return EnvironmentReport(checks=checks, checked_at=stamp)


def _guard(check_id: str, fn: Callable[[], CheckItem]) -> CheckItem:
    required = check_id in REQUIRED_CHECK_IDS
    try:
        item = fn()
    except AssertionError:
        raise
    except Exception:
        return _fallback_item(check_id, required)
    if item.id != check_id or item.required is not required:
        return _fallback_item(check_id, required)
    return item


def _fallback_item(check_id: str, required: bool) -> CheckItem:
    status = "failed" if required else "warning"
    return CheckItem(
        id=check_id,
        status=status,
        required=required,
        message=_GUARD_MESSAGES[check_id],
        detail={"reason": "error"},
    )


def _item(
    check_id: str,
    status: str,
    required: bool,
    message: str,
    detail: dict[str, object],
) -> CheckItem:
    return CheckItem(
        id=check_id,
        status=status,
        required=required,
        message=message,
        detail=detail,
    )


def _python_check(
    version_info: object | None,
    version_text: str | None,
    executable: str | None,
) -> CheckItem:
    source = sys.version_info if version_info is None else version_info
    numbers = _python_numbers(source)
    if version_text is not None:
        version = _plain(version_text, 500)
    elif version_info is not None and numbers is not None:
        version = ".".join(str(part) for part in numbers)
    else:
        version = _plain(" ".join(sys.version.split()), 500)
    raw_executable = sys.executable if executable is None else executable
    exe = _plain(raw_executable, 240)
    detail: dict[str, object] = {
        "version": version,
        "version_info": "" if numbers is None else ".".join(str(part) for part in numbers),
        "executable": _plain(raw_executable, 4096),
    }
    if numbers is None:
        detail["reason"] = "unknown"
        return _item(
            "python",
            "failed",
            True,
            "无法确认 Python 版本。基础分析需要 Python 3.11 或更高版本。",
            detail,
        )
    label = ".".join(str(part) for part in numbers)
    where = f"解释器 {exe}。" if exe else "解释器路径未知。"
    if numbers < _MIN_PYTHON:
        detail["reason"] = "old"
        return _item(
            "python",
            "failed",
            True,
            f"需要 Python 3.11 或更高版本才能开始基础分析。当前是 Python {label}，{where}",
            detail,
        )
    detail["reason"] = "ok"
    return _item("python", "passed", True, f"Python {label}，{where}", detail)


def _python_numbers(info: object) -> tuple[int, int, int] | None:
    if isinstance(info, (bool, int, str)) or info is None:
        return None
    try:
        count = len(info)  # type: ignore[arg-type]
    except TypeError:
        return None
    if isinstance(count, bool) or not isinstance(count, int) or count < 2:
        return None
    parts: list[int] = []
    for index in range(3):
        if index >= count:
            parts.append(0)
            continue
        try:
            part = info[index]  # type: ignore[index]
        except Exception:
            return None
        if isinstance(part, bool) or not isinstance(part, int) or part < 0:
            return None
        parts.append(part)
    return parts[0], parts[1], parts[2]


def _football_ai_check(importer: Callable[[str], object]) -> CheckItem:
    module = _load(importer, "football_ai")
    if module is None:
        return _item(
            "football_ai",
            "failed",
            True,
            "无法导入 football_ai。基础分析不能启动。",
            {"reason": "missing"},
        )
    version = _plain(getattr(module, "__version__", ""), 40)
    message = f"可以导入 football_ai {version}。" if version else "可以导入 football_ai。"
    detail: dict[str, object] = {"reason": "ok"}
    if version:
        detail["version"] = version
    return _item("football_ai", "passed", True, message, detail)


def _ml_check(importer: Callable[[str], object]) -> CheckItem:
    missing = [name for name in _ML_IMPORTS if _load(importer, name) is None]
    detail: dict[str, object] = {"missing": missing, "imports": list(_ML_IMPORTS)}
    if missing:
        labels = "、".join(_ML_LABELS[name] for name in missing)
        detail["reason"] = "missing"
        return _item(
            "ml",
            "failed",
            True,
            (
                f"检测依赖不可用：{labels}。"
                "基础分析需要安装 ml 额外依赖（ultralytics、torch、opencv-python-headless）。"
            ),
            detail,
        )
    detail["reason"] = "ok"
    return _item(
        "ml",
        "passed",
        True,
        "检测依赖可用：torch、ultralytics、cv2。",
        detail,
    )


def _ocr_check(importer: Callable[[str], object]) -> CheckItem:
    module = _load(importer, "rapidocr_onnxruntime")
    detail: dict[str, object] = {
        "import": "rapidocr_onnxruntime",
        "distribution": "rapidocr-onnxruntime",
    }
    if module is None:
        detail["reason"] = "missing"
        return _item(
            "ocr",
            "warning",
            False,
            (
                "未安装 rapidocr-onnxruntime。球衣号码识别不可用。"
                "这不影响基础分析是否就绪。"
            ),
            detail,
        )
    detail["reason"] = "ok"
    return _item(
        "ocr",
        "passed",
        False,
        "球衣 OCR 依赖可用（rapidocr-onnxruntime）。这不是基础分析的必要条件。",
        detail,
    )


def _web_check(importer: Callable[[str], object]) -> CheckItem:
    missing = [name for name in _WEB_MODULES if _load(importer, name) is None]
    detail: dict[str, object] = {"missing": missing, "packages": list(_WEB_MODULES)}
    if missing:
        detail["reason"] = "missing"
        return _item(
            "web",
            "warning",
            False,
            (
                f"工作台依赖不完整：{'、'.join(missing)}。"
                "这只影响本机网页，不影响命令行基础分析是否就绪。"
            ),
            detail,
        )
    detail["reason"] = "ok"
    return _item(
        "web",
        "passed",
        False,
        "工作台依赖可用：starlette、jinja2、uvicorn。命令行基础分析不需要这些包。",
        detail,
    )


def _tool_check(tool: str, runner: Callable[[tuple[str, ...], float], object]) -> CheckItem:
    argv = _VERSION_ARGV[tool]
    try:
        completed = runner(argv, VERSION_TIMEOUT_SEC)
    except (FileNotFoundError, PermissionError):
        return _tool_item(tool, "missing", argv, "")
    except subprocess.TimeoutExpired:
        return _tool_item(tool, "timeout", argv, "")
    except Exception as exc:
        if isinstance(exc, AssertionError):
            raise
        return _tool_item(tool, "error", argv, "")
    code = _returncode(completed)
    if code is None:
        return _tool_item(tool, "error", argv, "")
    if code != 0:
        return _tool_item(tool, "exit", argv, "")
    stdout = completed.stdout if isinstance(completed, subprocess.CompletedProcess) else ""
    return _tool_item(tool, "ok", argv, _version_line(stdout))


def _tool_item(tool: str, reason: str, argv: tuple[str, ...], version_line: str) -> CheckItem:
    status = "passed" if reason == "ok" else "failed"
    return _item(
        tool,
        status,
        True,
        _tool_message(tool, reason, version_line),
        {"argv": list(argv), "reason": reason, "version_line": version_line},
    )


def _tool_message(tool: str, reason: str, version_line: str) -> str:
    if reason == "ok":
        if version_line:
            return f"{tool} 可以运行。{version_line}"
        return f"{tool} 可以运行。"
    if reason == "missing":
        purpose = "裁剪和抽帧需要它。" if tool == "ffmpeg" else "读取视频信息需要它。"
        return f"找不到 {tool}，或它无法启动。{purpose}"
    if reason == "timeout":
        seconds = int(VERSION_TIMEOUT_SEC)
        return f"{tool} -version 在 {seconds} 秒内没有结束。没有把它当成可用。"
    if reason == "exit":
        return f"{tool} 已启动但没有成功结束。没有把它当成可用。"
    return f"{tool} 检查失败。没有把它当成可用。"


def _workspace_check(workspace: Path, problem: Callable[[Path], object]) -> CheckItem:
    try:
        shown = str(workspace.expanduser().resolve())
    except OSError:
        shown = str(workspace)
    raw = problem(workspace)
    if raw is None:
        reason = "ok"
    elif isinstance(raw, str) and raw in _WORKSPACE_MESSAGES:
        reason = raw
    else:
        reason = "not_writable"
    if reason == "ok":
        message = "工作区存在且可写。"
        status = "passed"
    else:
        message = _WORKSPACE_MESSAGES[reason]
        status = "failed"
    return _item(
        "workspace",
        status,
        True,
        message,
        {"reason": reason, "writable": reason == "ok", "path": _plain(shown, 1024)},
    )


def _workspace_problem(path: Path) -> str | None:
    try:
        resolved = path.expanduser().resolve()
    except OSError:
        return "not_writable"
    try:
        exists = resolved.exists()
        is_dir = resolved.is_dir() if exists else False
    except OSError:
        return "not_writable"
    if not exists:
        return "missing"
    if not is_dir:
        return "not_directory"
    try:
        writable = os.access(resolved, os.W_OK)
    except OSError:
        return "not_writable"
    if not writable:
        return "not_writable"
    try:
        with tempfile.NamedTemporaryFile(prefix=_WORKSPACE_PROBE_PREFIX, dir=resolved, delete=True):
            return None
    except OSError:
        return "not_writable"


def _gpu_check(probe: Callable[[], object]) -> CheckItem:
    try:
        found = probe()
    except Exception as exc:
        if isinstance(exc, AssertionError):
            raise
        found = unavailable_gpu("probe_failed")
    if not isinstance(found, GpuStatus):
        found = unavailable_gpu("probe_failed")
    detail: dict[str, object] = {
        "available": found.available,
        "device_count": found.device_count,
        "reason": found.reason,
        "cuda_version": found.cuda_version,
        "note": _GPU_NOTE,
    }
    if found.available:
        return _item(
            "gpu",
            "passed",
            False,
            (
                f"本机 PyTorch 看得到 {found.device_count} 块 CUDA 设备。"
                f"{_GPU_CAVEAT}GPU 不是基础分析的必要条件。"
            ),
            detail,
        )
    base = found.message or unavailable_gpu("probe_failed").message
    return _item(
        "gpu",
        "warning",
        False,
        f"{base}GPU 不是基础分析的必要条件。{_GPU_CAVEAT}",
        detail,
    )


def _default_gpu() -> GpuStatus:
    return probe_local_gpu()


def _load(importer: Callable[[str], object], name: str) -> object | None:
    try:
        module = importer(name)
    except _IMPORT_FAILURES:
        return None
    if module is None:
        return None
    if name == "rapidocr_onnxruntime" and not _rapidocr_module_usable(module):
        return None
    return module


def _import_distribution(name: str) -> object:
    """Import one runtime piece the way the project already loads it.

    Torch, cv2, and YOLO are loaded through the detection helpers. RapidOCR
    is imported and not constructed: calling ``RapidOCR()`` can download
    model files. YOLO is not constructed either.
    """

    if name == "football_ai":
        import football_ai

        return football_ai
    if name == "torch":
        from football_ai.detection.dependencies import import_torch

        return import_torch()
    if name == "cv2":
        from football_ai.detection.dependencies import import_cv2

        return import_cv2()
    if name == "ultralytics":
        from football_ai.detection.dependencies import import_yolo

        return import_yolo()
    if name == "rapidocr_onnxruntime":
        module = importlib.import_module("rapidocr_onnxruntime")
        if not _rapidocr_module_usable(module):
            raise ImportError("rapidocr_onnxruntime.RapidOCR")
        return module
    if name in _WEB_MODULES:
        return importlib.import_module(name)
    raise KeyError(name)


def _rapidocr_module_usable(module: object) -> bool:
    # Presence only. Do not call the class.
    return callable(getattr(module, "RapidOCR", None))


def _returncode(completed: object) -> int | None:
    if not isinstance(completed, subprocess.CompletedProcess):
        return None
    code = completed.returncode
    if isinstance(code, bool) or not isinstance(code, int):
        return None
    return code


def _version_line(stdout: object) -> str:
    if not isinstance(stdout, str) or not stdout.strip():
        return ""
    return _plain(stdout.splitlines()[0], 160)


def _plain(value: object, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    if value and len(value) <= limit and all(char.isprintable() and char not in "\n\r\t" for char in value):
        return value
    cleaned: list[str] = []
    for char in value:
        if char in "\n\r\t":
            cleaned.append(" ")
        elif char.isprintable():
            cleaned.append(char)
    text = " ".join("".join(cleaned).split())
    if len(text) > limit:
        return text[: limit - 3].rstrip() + "..."
    return text


def _public_detail(detail: dict[str, object]) -> dict[str, object]:
    cleaned: dict[str, object] = {}
    for key, value in detail.items():
        if not isinstance(key, str) or not key:
            continue
        copied = _public_value(value)
        if copied is _DROP:
            continue
        cleaned[key] = copied
    return cleaned


_DROP = object()


def _public_value(value: object) -> object:
    if value is None or isinstance(value, str) or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return list(value)
    return _DROP
