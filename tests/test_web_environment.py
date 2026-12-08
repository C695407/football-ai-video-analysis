"""Read-only runtime check. Fakes stand in for optional packages and ffmpeg."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from football_ai.web.environment import (
    LIVE_CHECK_IDS,
    REQUIRED_CHECK_IDS,
    VERSION_TIMEOUT_SEC,
    CheckItem,
    EnvironmentReport,
    check_environment,
    execute_version_command,
)
from football_ai.web.gpu import GpuDevice, GpuStatus, unavailable_gpu

STAMP = "2026-12-08T08:52:00Z"
FIXED_NOW = datetime(2026, 12, 8, 8, 52, 0, tzinfo=timezone.utc)
SECRET = "super-secret-token-value"


class _YOLO:
    def __init__(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("YOLO was constructed")


class _RapidOCR:
    def __init__(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("RapidOCR was constructed")


def _gpu_ready() -> GpuStatus:
    return GpuStatus(
        available=True,
        device_count=1,
        devices=(GpuDevice(index=0, name="Test GPU", total_vram_bytes=8 * 1024**3),),
        cuda_version="12.8",
        selected_device="cuda",
        selected_index=0,
        reason=None,
    )


def _importer(missing: set[str] | None = None, *, explode: str | None = None):
    absent = set() if missing is None else set(missing)

    def import_module(name: str) -> object:
        if explode is not None and name == explode:
            raise RuntimeError(name)
        if name in absent:
            raise ImportError(name)
        if name == "rapidocr_onnxruntime":
            return SimpleNamespace(RapidOCR=_RapidOCR)
        if name == "ultralytics":
            return _YOLO
        if name == "football_ai":
            return SimpleNamespace(__version__="0.1.0")
        return SimpleNamespace()

    return import_module


def _runner(problems: dict[str, BaseException] | None = None, record: list | None = None):
    found = {} if problems is None else problems

    def run_tool(argv: tuple[str, ...], timeout: float) -> subprocess.CompletedProcess[str]:
        if record is not None:
            record.append((tuple(argv), timeout))
        problem = found.get(argv[0])
        if problem is not None:
            raise problem
        return subprocess.CompletedProcess(list(argv), 0, stdout=f"{argv[0]} version test\n", stderr="")

    return run_tool


def _checked(path: Path, *, real_workspace: bool = False, **overrides) -> EnvironmentReport:
    values: dict[str, object] = {
        "version_info": (3, 12, 1),
        "version_text": "3.12.1 test",
        "executable": "/usr/bin/python3",
        "import_module": _importer(),
        "run_tool": _runner(),
        "gpu_probe": _gpu_ready,
        "now": lambda: FIXED_NOW,
    }
    if not real_workspace:
        values["workspace_problem"] = lambda workspace: None
    values.update(overrides)
    return check_environment(path, **values)  # type: ignore[arg-type]


def _by_id(report: EnvironmentReport, check_id: str) -> CheckItem:
    for item in report.checks:
        if item.id == check_id:
            return item
    raise AssertionError(check_id)


def _assert_shape(report: EnvironmentReport) -> None:
    assert [item.id for item in report.checks] == list(LIVE_CHECK_IDS)
    assert report.ready is all(item.status == "passed" for item in report.checks if item.required)
    for item in report.checks:
        assert item.required is (item.id in REQUIRED_CHECK_IDS)
        assert item.status in {"passed", "failed", "warning", "not_applicable"}


def test_all_dependencies_ok_is_ready(tmp_path: Path):
    calls: list[tuple[tuple[str, ...], float]] = []
    report = _checked(tmp_path, run_tool=_runner(record=calls))
    _assert_shape(report)
    assert report.ready is True
    assert report.checked_at == STAMP
    assert report.required_failures == ()
    assert report.as_dict()["ok"] is True
    python = _by_id(report, "python")
    assert python.status == "passed"
    assert python.detail["version_info"] == "3.12.1"
    assert python.detail["executable"] == "/usr/bin/python3"
    assert "/usr/bin/python3" in python.message
    assert _by_id(report, "football_ai").detail["version"] == "0.1.0"
    assert _by_id(report, "ml").status == "passed"
    assert _by_id(report, "ocr").required is False
    assert _by_id(report, "web").required is False
    assert "不需要这些包" in _by_id(report, "web").message
    assert calls == [
        (("ffmpeg", "-version"), VERSION_TIMEOUT_SEC),
        (("ffprobe", "-version"), VERSION_TIMEOUT_SEC),
    ]
    gpu = _by_id(report, "gpu")
    assert gpu.status == "passed"
    assert gpu.required is False
    assert gpu.detail["note"] == "visible_cuda_is_not_engine_success"
    assert "不表示分析引擎会在 GPU 上成功" in gpu.message
    assert "将使用" not in gpu.message
    assert "Test GPU" not in gpu.message
    assert "name" not in gpu.detail
    assert "selected_device" not in gpu.detail


def test_python_older_than_3_11_is_not_ready(tmp_path: Path):
    report = _checked(tmp_path, version_info=(3, 10, 5))
    _assert_shape(report)
    python = _by_id(report, "python")
    assert python.status == "failed"
    assert python.required is True
    assert python.detail["reason"] == "old"
    assert python.detail["version_info"] == "3.10.5"
    assert "3.10.5" in python.message
    assert "3.11" in python.message
    assert report.ready is False
    assert _by_id(report, "ml").status == "passed"
    assert _by_id(report, "ffmpeg").status == "passed"


def test_python_3_11_is_ready(tmp_path: Path):
    report = _checked(tmp_path, version_info=(3, 11, 0), version_text="3.11.0")
    assert _by_id(report, "python").status == "passed"
    assert _by_id(report, "python").detail["version_info"] == "3.11.0"
    assert report.ready is True


def test_unreadable_python_version_fails_closed(tmp_path: Path):
    report = _checked(tmp_path, version_info=object())
    _assert_shape(report)
    python = _by_id(report, "python")
    assert python.status == "failed"
    assert python.detail["reason"] == "unknown"
    assert report.ready is False


def test_football_ai_import_failure_blocks_ready(tmp_path: Path):
    report = _checked(tmp_path, import_module=_importer(missing={"football_ai"}))
    _assert_shape(report)
    item = _by_id(report, "football_ai")
    assert item.status == "failed"
    assert item.required is True
    assert item.detail["reason"] == "missing"
    assert "football_ai" in item.message
    assert report.ready is False
    assert _by_id(report, "ml").status == "passed"


def test_import_runtime_error_does_not_abort_the_report(tmp_path: Path):
    report = _checked(tmp_path, import_module=_importer(explode="football_ai"))
    _assert_shape(report)
    item = _by_id(report, "football_ai")
    assert item.status == "failed"
    assert item.detail["reason"] == "error"
    assert report.ready is False
    assert _by_id(report, "python").status == "passed"


@pytest.mark.parametrize("module_name", ["torch", "cv2", "ultralytics"])
def test_ml_missing_blocks_ready(tmp_path: Path, module_name: str):
    report = _checked(tmp_path, import_module=_importer(missing={module_name}))
    _assert_shape(report)
    item = _by_id(report, "ml")
    assert item.status == "failed"
    assert item.required is True
    assert item.detail["missing"] == [module_name]
    assert report.ready is False
    assert _by_id(report, "ocr").status == "passed"
    assert _by_id(report, "web").status == "passed"


def test_ocr_missing_does_not_block_ready(tmp_path: Path):
    report = _checked(tmp_path, import_module=_importer(missing={"rapidocr_onnxruntime"}))
    _assert_shape(report)
    item = _by_id(report, "ocr")
    assert item.status == "warning"
    assert item.required is False
    assert item.detail["reason"] == "missing"
    assert "rapidocr-onnxruntime" in item.message
    assert report.ready is True
    assert _by_id(report, "ml").status == "passed"


@pytest.mark.parametrize("module_name", ["starlette", "jinja2", "uvicorn"])
def test_web_missing_does_not_block_ready(tmp_path: Path, module_name: str):
    report = _checked(tmp_path, import_module=_importer(missing={module_name}))
    _assert_shape(report)
    item = _by_id(report, "web")
    assert item.status == "warning"
    assert item.required is False
    assert item.detail["missing"] == [module_name]
    assert "不影响命令行基础分析" in item.message
    assert report.ready is True
    assert _by_id(report, "ml").status == "passed"


@pytest.mark.parametrize("tool", ["ffmpeg", "ffprobe"])
@pytest.mark.parametrize("error", [FileNotFoundError, PermissionError])
def test_missing_executable_blocks_ready(tmp_path: Path, tool: str, error: type[Exception]):
    report = _checked(tmp_path, run_tool=_runner({tool: error(tool)}))
    _assert_shape(report)
    item = _by_id(report, tool)
    assert item.status == "failed"
    assert item.required is True
    assert item.detail["reason"] == "missing"
    assert item.detail["argv"] == [tool, "-version"]
    assert report.ready is False
    other = "ffprobe" if tool == "ffmpeg" else "ffmpeg"
    assert _by_id(report, other).status == "passed"


@pytest.mark.parametrize("tool", ["ffmpeg", "ffprobe"])
def test_version_command_timeout_blocks_ready(tmp_path: Path, tool: str):
    expired = subprocess.TimeoutExpired(cmd=[tool, "-version"], timeout=VERSION_TIMEOUT_SEC)
    report = _checked(tmp_path, run_tool=_runner({tool: expired}))
    _assert_shape(report)
    item = _by_id(report, tool)
    assert item.status == "failed"
    assert item.detail["reason"] == "timeout"
    assert "没有把它当成可用" in item.message
    assert report.ready is False


def test_nonzero_version_command_hides_stderr(tmp_path: Path):
    def run_tool(argv: tuple[str, ...], timeout: float) -> subprocess.CompletedProcess[str]:
        del timeout
        if argv[0] == "ffmpeg":
            return subprocess.CompletedProcess(list(argv), 1, stdout="", stderr="secret-stderr-token")
        return subprocess.CompletedProcess(list(argv), 0, stdout="ffprobe version test\n", stderr="")

    report = _checked(tmp_path, run_tool=run_tool)
    item = _by_id(report, "ffmpeg")
    assert item.status == "failed"
    assert item.detail["reason"] == "exit"
    assert "secret-stderr-token" not in str(item.as_dict())
    assert report.ready is False


def test_version_output_keeps_the_first_line_only(tmp_path: Path):
    def run_tool(argv: tuple[str, ...], timeout: float) -> subprocess.CompletedProcess[str]:
        del timeout
        stdout = f"{argv[0]} version 6.1\nconfiguration: --secret-flag\n"
        return subprocess.CompletedProcess(list(argv), 0, stdout=stdout, stderr="secret-stderr-token")

    report = _checked(tmp_path, run_tool=run_tool)
    item = _by_id(report, "ffmpeg")
    assert item.status == "passed"
    assert item.detail["version_line"] == "ffmpeg version 6.1"
    assert "secret-flag" not in str(item.as_dict())
    assert "secret-stderr-token" not in str(item.as_dict())


def test_workspace_not_writable_blocks_ready(tmp_path: Path):
    report = _checked(tmp_path, workspace_problem=lambda path: "not_writable")
    _assert_shape(report)
    item = _by_id(report, "workspace")
    assert item.status == "failed"
    assert item.required is True
    assert item.detail["writable"] is False
    assert item.detail["reason"] == "not_writable"
    assert report.ready is False


def test_unknown_workspace_problem_fails_closed(tmp_path: Path):
    report = _checked(tmp_path, workspace_problem=lambda path: "other")
    assert _by_id(report, "workspace").status == "failed"
    assert _by_id(report, "workspace").detail["reason"] == "not_writable"


def test_missing_workspace_is_required_failure(tmp_path: Path):
    report = _checked(tmp_path / "no-such-workspace", real_workspace=True)
    item = _by_id(report, "workspace")
    assert item.status == "failed"
    assert item.detail["reason"] == "missing"
    assert report.ready is False


def test_workspace_file_is_not_a_directory(tmp_path: Path):
    target = tmp_path / "not-dir"
    target.write_text("x", encoding="utf-8")
    report = _checked(target, real_workspace=True)
    assert _by_id(report, "workspace").detail["reason"] == "not_directory"
    assert report.ready is False


def test_workspace_access_failure_does_not_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("football_ai.web.environment.os.access", lambda path, mode: False)
    report = _checked(tmp_path, real_workspace=True)
    assert _by_id(report, "workspace").detail["reason"] == "not_writable"
    assert list(tmp_path.glob(".football-ai-envcheck-*")) == []


def test_workspace_probe_file_error_is_not_writable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def boom(*args: object, **kwargs: object) -> object:
        raise OSError("read-only")

    monkeypatch.setattr("football_ai.web.environment.tempfile.NamedTemporaryFile", boom)
    report = _checked(tmp_path, real_workspace=True)
    assert _by_id(report, "workspace").detail["reason"] == "not_writable"
    assert report.ready is False


def test_real_workspace_probe_deletes_its_file(tmp_path: Path):
    report = _checked(tmp_path, real_workspace=True)
    assert _by_id(report, "workspace").status == "passed"
    assert _by_id(report, "workspace").detail["writable"] is True
    assert list(tmp_path.glob(".football-ai-envcheck-*")) == []
    assert report.ready is True


def test_mode_without_write_permission_is_not_writable(tmp_path: Path):
    geteuid = getattr(os, "geteuid", None)
    if os.name != "posix" or geteuid is None or geteuid() == 0:
        pytest.skip("permission bits are not a reliable write check here")
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o555)
    try:
        report = _checked(locked, real_workspace=True)
        assert _by_id(report, "workspace").status == "failed"
        assert _by_id(report, "workspace").detail["reason"] == "not_writable"
        assert list(locked.glob(".football-ai-envcheck-*")) == []
    finally:
        locked.chmod(0o755)


@pytest.mark.parametrize("reason", ["cuda_unavailable", "torch_missing"])
def test_gpu_unavailable_is_a_warning_and_ready_stays_true(tmp_path: Path, reason: str):
    report = _checked(
        tmp_path,
        gpu_probe=lambda: unavailable_gpu(reason, cuda_version="12.4" if reason == "cuda_unavailable" else None),
    )
    _assert_shape(report)
    gpu = _by_id(report, "gpu")
    assert gpu.status == "warning"
    assert gpu.required is False
    assert gpu.detail["available"] is False
    assert gpu.detail["note"] == "visible_cuda_is_not_engine_success"
    assert "没有写成有显卡" in gpu.message
    assert "不表示分析引擎会在 GPU 上成功" in gpu.message
    assert "将使用" not in gpu.message
    assert report.ready is True


def test_gpu_probe_exception_stays_inside_the_report(tmp_path: Path):
    def boom() -> object:
        raise RuntimeError("cuda init")

    report = _checked(tmp_path, gpu_probe=boom)
    _assert_shape(report)
    gpu = _by_id(report, "gpu")
    assert gpu.status == "warning"
    assert gpu.required is False
    assert gpu.detail["reason"] == "probe_failed"
    assert "显卡探测失败" in gpu.message
    assert "没有写成有显卡" in gpu.message
    assert report.ready is True


def test_gpu_probe_with_a_bad_payload_is_a_warning(tmp_path: Path):
    report = _checked(tmp_path, gpu_probe=lambda: {"available": True})
    gpu = _by_id(report, "gpu")
    assert gpu.status == "warning"
    assert gpu.detail["reason"] == "probe_failed"
    assert report.ready is True
    assert len(report.checks) == len(LIVE_CHECK_IDS)


def test_clock_failure_returns_a_report(tmp_path: Path):
    def bad_now() -> datetime:
        raise RuntimeError("clock")

    report = _checked(tmp_path, now=bad_now)
    assert report.ready is False
    assert report.checks[0].id == "environment"
    assert report.checks[0].status == "failed"
    payload = report.as_dict()
    assert payload["ok"] is True
    assert payload["ready"] is False


def test_not_applicable_optional_check_does_not_block_ready():
    item = CheckItem(
        id="ocr",
        status="not_applicable",
        required=False,
        message="这次不检查球衣 OCR。",
        detail={},
    )
    report = EnvironmentReport(checks=(item,), checked_at=STAMP)
    assert report.ready is True
    assert report.as_dict()["checks"][0]["status"] == "not_applicable"


def test_required_check_cannot_be_a_warning_or_skipped():
    with pytest.raises(ValueError):
        CheckItem(id="python", status="warning", required=True, message="不行。", detail={})
    with pytest.raises(ValueError):
        CheckItem(id="python", status="not_applicable", required=True, message="不行。", detail={})


def test_version_command_rejects_anything_except_fixed_argv(monkeypatch: pytest.MonkeyPatch):
    def boom(*args: object, **kwargs: object) -> object:
        raise AssertionError("subprocess ran")

    monkeypatch.setattr("football_ai.web.environment.run_command", boom)
    with pytest.raises(ValueError):
        execute_version_command(("ffmpeg", "-i", "clip.mp4"), VERSION_TIMEOUT_SEC)
    with pytest.raises(ValueError):
        execute_version_command(("ffprobe", "-version", "-show_format"), VERSION_TIMEOUT_SEC)
    with pytest.raises(ValueError):
        execute_version_command(("bash", "-lc", "echo hi"), 1)
    with pytest.raises(ValueError):
        execute_version_command(("ffmpeg", "-version"), VERSION_TIMEOUT_SEC + 1)


def test_default_imports_do_not_construct_models(monkeypatch: pytest.MonkeyPatch):
    from football_ai.web.environment import _import_distribution

    class RapidOCR:
        def __init__(self) -> None:
            raise AssertionError("RapidOCR was constructed")

    class YOLO:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("YOLO was constructed")

    rapid = SimpleNamespace(RapidOCR=RapidOCR)
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", rapid)
    monkeypatch.setattr("football_ai.detection.dependencies.import_yolo", lambda: YOLO)
    assert _import_distribution("rapidocr_onnxruntime") is rapid
    assert _import_distribution("ultralytics") is YOLO


def test_settings_shows_a_ready_summary_and_keeps_pairing(tmp_path: Path):
    pytest.importorskip("starlette")
    pytest.importorskip("httpx2")
    from football_ai.web.server import create_app
    from tests.local_client import open_client

    report = _checked(tmp_path)
    app = create_app(tmp_path, environment=report)
    with open_client(app) as client:
        page = client.get("/settings")
        body = client.get("/api/local/environment").json()
        status = client.get("/api/local/status").json()
    assert body["ok"] is True
    assert body["ready"] is True
    assert body["checked_at"] == STAMP
    assert [item["id"] for item in body["checks"]] == list(LIVE_CHECK_IDS)
    assert "Test GPU" not in str(body)
    assert "token" not in body
    assert "csrf" not in body
    assert page.status_code == 200
    assert 'data-env-ready="true"' in page.text
    assert 'data-env-failures="0"' in page.text
    assert "基础分析所需项目都已通过" in page.text
    assert f"data-env-checked-at>{STAMP}<" in page.text
    assert "开始配对" in page.text
    assert 'data-pairing="unpaired"' in page.text
    assert "data-gpu-available=" in page.text
    assert "不是云端账号" in page.text
    assert "Test GPU" not in page.text
    assert set(status) == {
        "ok",
        "listen_host",
        "listen_port",
        "workspace",
        "pairing_state",
        "session",
        "gpu",
        "runtime",
    }


def test_settings_lists_a_required_failure_and_keeps_pairing(tmp_path: Path):
    pytest.importorskip("starlette")
    pytest.importorskip("httpx2")
    from football_ai.web.server import create_app
    from tests.local_client import open_client

    report = _checked(tmp_path, version_info=(3, 10, 5), version_text="3.10.5 test")
    app = create_app(tmp_path, environment=report)
    with open_client(app) as client:
        page = client.get("/settings")
        body = client.get("/api/local/environment").json()
    assert body["ready"] is False
    assert page.status_code == 200
    assert 'data-env-ready="false"' in page.text
    assert 'data-env-check="python"' in page.text
    assert 'data-env-status="failed"' in page.text
    assert "需要 Python 3.11" in page.text
    assert "还不能开始基础分析" in page.text
    assert "开始配对" in page.text
    assert 'action="/settings/pair/start"' in page.text
    assert "data-gpu-available=" in page.text
    assert "data-token" not in page.text


def test_environment_route_survives_a_probe_exception(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("starlette")
    pytest.importorskip("httpx2")
    import football_ai.web.server as server
    from tests.local_client import open_client

    def boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("probe")

    monkeypatch.setattr(server, "check_environment", boom)
    app = server.create_app(tmp_path)
    with open_client(app) as client:
        env = client.get("/api/local/environment")
        page = client.get("/settings")
        status = client.get("/api/local/status")
    assert env.status_code == 200
    assert env.headers["cache-control"] == "no-store"
    payload = env.json()
    assert payload["ok"] is True
    assert payload["ready"] is False
    assert payload["checks"][0]["id"] == "environment"
    assert payload["checks"][0]["status"] == "failed"
    assert payload["checks"][0]["required"] is True
    assert page.status_code == 200
    assert "环境检查没有完成" in page.text
    assert 'data-env-ready="false"' in page.text
    assert "开始配对" in page.text
    assert "data-gpu-available=" in page.text
    assert status.status_code == 200
    assert status.json()["pairing_state"] == "unpaired"
    assert "gpu" in status.json()
    assert "checks" not in status.json()
    assert "ready" not in status.json()


def test_real_environment_route_is_read_only_and_hides_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    pytest.importorskip("starlette")
    pytest.importorskip("httpx2")
    from football_ai.web.server import create_app
    from tests.local_client import LOCAL_ORIGIN, open_client

    monkeypatch.setenv("FOOTBALL_AI_SECRET_TOKEN", SECRET)
    marker = "env-workspace-marker"
    workspace = tmp_path / marker
    workspace.mkdir()
    app = create_app(workspace)
    with open_client(app) as client:
        response = client.get(
            "/api/local/environment",
            params={"command": "curl http://evil", "argv": "bash"},
        )
        page = client.get("/settings")
        status = client.get("/api/local/status")
        rejected_method = client.post("/api/local/environment")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert body["ok"] is True
    assert isinstance(body["ready"], bool)
    assert body["checked_at"].endswith("Z")
    checks = {item["id"]: item for item in body["checks"]}
    assert list(checks) == list(LIVE_CHECK_IDS)
    python = checks["python"]
    assert python["status"] == "passed"
    assert python["required"] is True
    assert python["detail"]["executable"] == sys.executable
    assert python["detail"]["version"] == " ".join(sys.version.split())
    assert checks["football_ai"]["status"] == "passed"
    assert checks["workspace"]["status"] == "passed"
    assert checks["workspace"]["detail"]["writable"] is True
    for check_id, item in checks.items():
        assert item["required"] is (check_id in REQUIRED_CHECK_IDS)
        argv = item["detail"].get("argv")
        if argv is not None:
            assert argv in (["ffmpeg", "-version"], ["ffprobe", "-version"])
    assert body["ready"] is all(item["status"] == "passed" for item in checks.values() if item["required"])
    gpu = checks["gpu"]
    assert gpu["required"] is False
    assert gpu["status"] in {"passed", "warning"}
    assert "不表示分析引擎会在 GPU 上成功" in gpu["message"]
    assert gpu["detail"]["note"] == "visible_cuda_is_not_engine_success"
    assert "selected_device" not in gpu["detail"]
    text = response.text
    assert SECRET not in text
    assert "curl http://evil" not in text
    assert "token" not in body
    assert "csrf" not in body
    assert page.status_code == 200
    assert "运行环境" in page.text
    assert "data-env-ready=" in page.text
    assert "开始配对" in page.text
    assert "data-gpu-available=" in page.text
    assert 'data-pairing="unpaired"' in page.text
    assert "尚未实现" not in page.text
    assert SECRET not in page.text
    assert status.status_code == 200
    assert "checks" not in status.json()
    assert rejected_method.status_code == 405
    assert list(workspace.glob(".football-ai-envcheck-*")) == []
    assert not (workspace / ".football-ai").exists()
    with open_client(app, base_url="http://evil.example:8765") as client:
        rejected = client.get("/api/local/environment")
    assert rejected.status_code == 400
    assert rejected.json()["error"] == "bad_host"
    assert marker not in rejected.text
    assert LOCAL_ORIGIN.startswith("http://127.0.0.1")
