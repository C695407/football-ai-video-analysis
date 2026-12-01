"""Jobs list, detail, and terminal status. No GPU and no real broadcast video."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("starlette")
pytest.importorskip("httpx2")

from starlette.testclient import TestClient

from football_ai.web.jobs import process_matches_engine
from football_ai.web.server import create_app
from football_ai.web.workbench import parse_start_form, prepare_launch, write_job

ARTIFACTS = {
    "run_manifest.json": '{"run_id":"kept","stages":[{"name":"track","status":"succeeded"}]}\n',
    "tracks.jsonl": '{"frame_idx": 1, "sentinel": "TRACK-SENTINEL"}\n',
    "report.json": '{"players": [], "sentinel": "report-sentinel"}\n',
    "report.html": "<p>report-sentinel</p>\n",
    "quality_report.json": '{"sentinel": "quality-sentinel"}\n',
    "quality_report.html": "<p>quality-sentinel</p>\n",
    "standard_tracks.jsonl": '{"objects": []}\n',
    "standard_tracks.csv": "frame\n",
    "video_meta.json": '{"fps": null}\n',
    "annotated_detections.mp4": "video-sentinel",
}


def _video(tmp_path: Path) -> Path:
    folder = tmp_path / "inbox"
    folder.mkdir()
    path = folder / "broadcast.mp4"
    path.write_bytes(b"fake-video")
    return path


def _workspace(tmp_path: Path) -> Path:
    path = tmp_path / "runs"
    path.mkdir()
    return path


def _launch(tmp_path: Path, workspace: Path, video: Path):
    spec, _values, errors = parse_start_form(
        {"video": str(video), "duration": "", "start": "", "max_frames": ""},
        workspace=workspace,
        cwd=tmp_path,
    )
    assert errors == ()
    assert spec is not None
    return prepare_launch(spec, workspace=workspace, cwd=tmp_path)


def _write_started(tmp_path: Path, workspace: Path, video: Path, *, pid: int):
    launch = _launch(tmp_path, workspace, video)
    path = write_job(workspace, launch, status="started", pid=pid, error=None)
    return launch, path


def _seed_run(directory: Path, manifest: str | None = None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, body in ARTIFACTS.items():
        if name == "run_manifest.json" and manifest is not None:
            body = manifest
        (directory / name).write_text(body, encoding="utf-8")


def _snapshot(root: Path) -> dict[str, tuple[int, bytes]]:
    found: dict[str, tuple[int, bytes]] = {}
    if not root.exists():
        return found
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        stat = path.stat()
        found[str(path.relative_to(root))] = (stat.st_mtime_ns, path.read_bytes())
    return found


def _readonly(root: Path) -> None:
    for path in root.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue
        path.chmod(0o444)


def _client(workspace: Path, cwd: Path) -> TestClient:
    return TestClient(create_app(workspace, cwd=cwd))


def _wait_status(path: Path, expected: str) -> dict[str, object]:
    deadline = time.monotonic() + 5
    last: object = None
    while time.monotonic() < deadline:
        last = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(last, dict) and last.get("status") == expected:
            return last
        time.sleep(0.02)
    raise AssertionError(last)


def _popen_script(code: int, line: str | None):
    real_popen = subprocess.Popen

    def fake_popen(args, **kwargs):
        script = "import sys\n"
        if line:
            script += f"sys.stdout.write({line!r})\n"
            script += "sys.stdout.flush()\n"
        script += f"raise SystemExit({code})\n"
        forwarded = {
            key: kwargs[key]
            for key in ("start_new_session", "creationflags")
            if key in kwargs
        }
        return real_popen(
            [sys.executable, "-c", script],
            cwd=kwargs.get("cwd"),
            env=kwargs.get("env"),
            stdin=kwargs.get("stdin"),
            stdout=kwargs.get("stdout"),
            stderr=kwargs.get("stderr"),
            **forwarded,
        )

    return fake_popen


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "import sys; raise SystemExit(0)"])
    pid = proc.pid
    proc.wait(timeout=5)
    assert process_matches_engine(pid) is False
    return pid


def test_process_check_ignores_unrelated_and_invalid_pids():
    """A live unrelated command is not the engine on Linux or Windows.

    Windows can still open a process after it has exited. That used to count
    as a match. The command line has to be read, so an unrelated sleeper is
    False while it is alive and again after it exits.
    """

    assert process_matches_engine(None) is False
    assert process_matches_engine(True) is False
    assert process_matches_engine(0) is False
    unrelated = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        seen = None
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            seen = process_matches_engine(unrelated.pid)
            if seen is False:
                break
            time.sleep(0.02)
        assert seen is False
    finally:
        unrelated.kill()
        unrelated.wait(timeout=5)
    assert process_matches_engine(unrelated.pid) is False


def test_jobs_list_and_detail_show_progress_and_the_log_tail(monkeypatch, tmp_path: Path):
    monkeypatch.setattr("football_ai.web.jobs.process_matches_engine", lambda pid: True)
    workspace = _workspace(tmp_path)
    video = _video(tmp_path)
    older, older_path = _write_started(tmp_path, workspace, video, pid=4242)
    newer, newer_path = _write_started(tmp_path, workspace, video, pid=4243)
    older_payload = json.loads(older_path.read_text(encoding="utf-8"))
    newer_payload = json.loads(newer_path.read_text(encoding="utf-8"))
    older_payload["started_at"] = "2026-01-01T00:00:00Z"
    newer_payload["started_at"] = "2026-06-01T00:00:00Z"
    older_path.write_text(json.dumps(older_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    newer_path.write_text(json.dumps(newer_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _seed_run(newer.output_dir)
    lines = ["HEAD-SENTINEL", *[f"line-{index}" for index in range(400)], "TAIL-SENTINEL"]
    Path(str(newer_payload["log_path"])).write_text("\n".join(lines) + "\n", encoding="utf-8")
    _readonly(newer.output_dir)
    before_run = _snapshot(newer.output_dir)
    before_jobs = {
        older_path.name: older_path.read_bytes(),
        newer_path.name: newer_path.read_bytes(),
    }
    with _client(workspace, tmp_path) as client:
        listing = client.get("/jobs")
        detail = client.get("/jobs/view", params={"id": newer.run_id})
        library = client.get("/library")
        missing = client.get("/jobs/view", params={"id": "../secret"})
        blank = client.get("/jobs/view")
        rejected = client.post("/jobs")
    assert listing.status_code == 200
    assert listing.text.index(f'data-job="{newer.run_id}"') < listing.text.index(f'data-job="{older.run_id}"')
    assert "broadcast.mp4" in listing.text
    assert "inbox" not in listing.text
    assert "进行中" in listing.text
    assert "<form" not in listing.text.lower()
    assert "开始分析" not in listing.text
    assert "检测到" not in listing.text
    assert detail.status_code == 200
    assert 'data-progress="tracks.jsonl">已写出<' in detail.text
    assert 'data-progress="identities.json">还没有<' in detail.text
    assert 'data-stage="track">已完成<' in detail.text
    assert 'data-field="status">进行中<' in detail.text
    assert 'data-field="duration">沿用配置' in detail.text
    assert "0 秒" not in detail.text
    assert 'data-field="exit_code"' not in detail.text
    assert "退出码还没有记录" in detail.text
    assert "TAIL-SENTINEL" in detail.text
    assert "HEAD-SENTINEL" not in detail.text
    assert "只显示日志末尾" in detail.text
    assert "TRACK-SENTINEL" not in detail.text
    assert "report-sentinel" not in detail.text
    assert "quality-sentinel" not in detail.text
    assert "video-sentinel" not in detail.text
    assert "inbox" not in detail.text
    assert "检测到" not in detail.text
    assert newer.run_id in library.text
    assert ".jobs" not in library.text
    assert missing.status_code == 404
    assert blank.status_code == 404
    assert rejected.status_code == 405
    assert _snapshot(newer.output_dir) == before_run
    assert older_path.read_bytes() == before_jobs[older_path.name]
    assert newer_path.read_bytes() == before_jobs[newer_path.name]
    kept = json.loads(newer_path.read_text(encoding="utf-8"))
    assert kept["status"] == "started"
    assert kept["exit_code"] is None
    assert kept["duration_sec"] is None
    assert kept["max_frames"] is None


def test_browsing_updates_a_finished_job_without_rewriting_artifacts(tmp_path: Path):
    workspace = _workspace(tmp_path)
    video = _video(tmp_path)
    launch, path = _write_started(tmp_path, workspace, video, pid=_dead_pid())
    _seed_run(launch.output_dir)
    kept = workspace / "kept"
    _seed_run(kept, manifest='{"run_id":"kept"}\n')
    _readonly(launch.output_dir)
    _readonly(kept)
    before = {launch.output_dir: _snapshot(launch.output_dir), kept: _snapshot(kept)}
    with _client(workspace, tmp_path) as client:
        assert client.get("/").status_code == 200
        assert client.get("/library").status_code == 200
        assert client.get("/library/view", params={"path": launch.run_id}).status_code == 200
        assert client.get("/results").status_code == 200
        assert client.get("/quality").status_code == 200
        assert client.get("/export").status_code == 200
        assert client.get("/clubs").status_code == 200
        listing = client.get("/jobs")
        detail = client.get("/jobs/view", params={"id": launch.run_id})
    assert listing.status_code == 200
    assert f'data-status="succeeded"' in listing.text
    assert "inbox" not in listing.text
    assert detail.status_code == 200
    assert 'data-field="status">已完成<' in detail.text
    assert "退出码还没有记录" in detail.text
    assert 'data-field="exit_code"' not in detail.text
    assert "失败原因" not in detail.text
    assert "TRACK-SENTINEL" not in detail.text
    assert "quality-sentinel" not in detail.text
    assert "video-sentinel" not in detail.text
    assert 'data-field="duration">沿用配置' in detail.text
    assert "0 秒" not in detail.text
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["status"] == "succeeded"
    assert record["exit_code"] is None
    assert record["error"] is None
    assert isinstance(record["finished_at"], str) and record["finished_at"]
    assert record["duration_sec"] is None
    assert record["start_sec"] is None
    assert record["max_frames"] is None
    assert _snapshot(launch.output_dir) == before[launch.output_dir]
    assert _snapshot(kept) == before[kept]


def test_a_dead_process_failure_uses_the_log_and_leaves_the_exit_code_empty(tmp_path: Path):
    workspace = _workspace(tmp_path)
    video = _video(tmp_path)
    launch, path = _write_started(tmp_path, workspace, video, pid=_dead_pid())
    manifest = json.dumps(
        {"stages": [{"name": "detect", "status": "failed", "message": "阶段原文"}]},
        ensure_ascii=False,
    )
    _seed_run(launch.output_dir, manifest=manifest + "\n")
    record = json.loads(path.read_text(encoding="utf-8"))
    Path(str(record["log_path"])).write_text("preparing\nerror: 无法读取视频\n", encoding="utf-8")
    _readonly(launch.output_dir)
    before = _snapshot(launch.output_dir)
    with _client(workspace, tmp_path) as client:
        detail = client.get("/jobs/view", params={"id": launch.run_id})
        library = client.get("/library")
    assert detail.status_code == 200
    assert 'data-field="status">失败<' in detail.text
    assert 'data-failure>无法读取视频<' in detail.text
    assert "阶段原文" not in detail.text
    assert 'data-stage="detect">失败<' in detail.text
    assert "退出码还没有记录" in detail.text
    assert 'data-field="exit_code"' not in detail.text
    assert "TRACK-SENTINEL" not in detail.text
    assert ".jobs" not in library.text
    updated = json.loads(path.read_text(encoding="utf-8"))
    assert updated["status"] == "failed"
    assert updated["exit_code"] is None
    assert updated["error"] == "无法读取视频"
    assert updated["duration_sec"] is None
    assert "0" not in str(updated["error"])
    assert _snapshot(launch.output_dir) == before


def test_a_dead_process_without_a_manifest_is_failed(tmp_path: Path):
    workspace = _workspace(tmp_path)
    video = _video(tmp_path)
    launch, path = _write_started(tmp_path, workspace, video, pid=_dead_pid())
    assert not launch.output_dir.exists()
    with _client(workspace, tmp_path) as client:
        detail = client.get("/jobs/view", params={"id": launch.run_id})
    assert detail.status_code == 200
    assert "运行目录还没有出现" in detail.text
    assert "没有写出 run_manifest.json" in detail.text
    assert 'data-field="exit_code"' not in detail.text
    updated = json.loads(path.read_text(encoding="utf-8"))
    assert updated["status"] == "failed"
    assert updated["exit_code"] is None
    assert updated["error"] == "分析进程已经不在运行，并且没有写出 run_manifest.json。"
    assert not launch.output_dir.exists()


def test_an_outside_log_path_is_not_read(tmp_path: Path):
    workspace = _workspace(tmp_path)
    video = _video(tmp_path)
    launch, path = _write_started(tmp_path, workspace, video, pid=_dead_pid())
    secret = tmp_path / "secret.log"
    secret.write_text("do-not-show-secret-log\n", encoding="utf-8")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["log_path"] = str(secret)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with _client(workspace, tmp_path) as client:
        detail = client.get("/jobs/view", params={"id": launch.run_id})
    assert detail.status_code == 200
    assert "do-not-show-secret-log" not in detail.text
    assert secret.read_text(encoding="utf-8") == "do-not-show-secret-log\n"


def test_child_exit_zero_marks_the_job_succeeded(monkeypatch, tmp_path: Path):
    monkeypatch.setattr("football_ai.web.workbench.subprocess.Popen", _popen_script(0, None))
    workspace = _workspace(tmp_path)
    video = _video(tmp_path)
    kept = workspace / "kept"
    _seed_run(kept)
    _readonly(kept)
    before = _snapshot(kept)
    with _client(workspace, tmp_path) as client:
        response = client.post("/analyze", data={"video": str(video)}, follow_redirects=False)
        assert response.status_code == 303
        path = next((workspace / ".jobs").glob("*.json"))
        record = _wait_status(path, "succeeded")
        detail = client.get("/jobs/view", params={"id": record["run_id"]})
        library = client.get("/library")
    assert record["exit_code"] == 0
    assert record["error"] is None
    assert record["duration_sec"] is None
    assert record["start_sec"] is None
    assert record["max_frames"] is None
    assert isinstance(record["finished_at"], str)
    assert not Path(str(record["output_dir"])).exists()
    assert detail.status_code == 200
    assert 'data-field="status">已完成<' in detail.text
    assert 'data-field="exit_code">0<' in detail.text
    assert "失败原因" not in detail.text
    assert "运行目录还没有出现" in detail.text
    assert "0 秒" not in detail.text
    assert ".jobs" not in library.text
    assert _snapshot(kept) == before


def test_child_exit_nonzero_marks_the_job_failed(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(
        "football_ai.web.workbench.subprocess.Popen",
        _popen_script(1, "error: 无法读取视频\n"),
    )
    workspace = _workspace(tmp_path)
    video = _video(tmp_path)
    kept = workspace / "kept"
    _seed_run(kept)
    _readonly(kept)
    before = _snapshot(kept)
    with _client(workspace, tmp_path) as client:
        response = client.post("/analyze", data={"video": str(video)}, follow_redirects=False)
        assert response.status_code == 303
        path = next((workspace / ".jobs").glob("*.json"))
        record = _wait_status(path, "failed")
        detail = client.get("/jobs/view", params={"id": record["run_id"]})
    assert record["exit_code"] == 1
    assert record["error"] == "无法读取视频"
    assert record["duration_sec"] is None
    assert not Path(str(record["output_dir"])).exists()
    assert detail.status_code == 200
    assert 'data-field="status">失败<' in detail.text
    assert 'data-failure>无法读取视频<' in detail.text
    assert 'data-field="exit_code">1<' in detail.text
    assert "无法读取视频" in detail.text
    assert _snapshot(kept) == before


def test_a_live_engine_stays_started_until_the_process_exits(tmp_path: Path):
    workspace = _workspace(tmp_path)
    video = _video(tmp_path)
    launch, path = _write_started(tmp_path, workspace, video, pid=1)
    _seed_run(launch.output_dir)
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)", "football_ai", "run"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["pid"] = proc.pid
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _readonly(launch.output_dir)
    before_job = path.read_bytes()
    before_run = _snapshot(launch.output_dir)
    try:
        seen = None
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            seen = process_matches_engine(proc.pid)
            if seen is True:
                break
            time.sleep(0.02)
        assert seen is True
        with _client(workspace, tmp_path) as client:
            detail = client.get("/jobs/view", params={"id": launch.run_id})
            assert client.get("/library").status_code == 200
        assert detail.status_code == 200
        assert 'data-field="status">进行中<' in detail.text
        assert path.read_bytes() == before_job
        assert _snapshot(launch.output_dir) == before_run
    finally:
        proc.kill()
        proc.wait(timeout=5)
    with _client(workspace, tmp_path) as client:
        detail = client.get("/jobs/view", params={"id": launch.run_id})
    assert detail.status_code == 200
    assert 'data-field="status">已完成<' in detail.text
    assert "退出码还没有记录" in detail.text
    updated = json.loads(path.read_text(encoding="utf-8"))
    assert updated["status"] == "succeeded"
    assert updated["exit_code"] is None
    assert updated["duration_sec"] is None
    assert _snapshot(launch.output_dir) == before_run


def test_engine_command_requires_the_module_and_run_as_arguments():
    from football_ai.web.jobs import _command_is_engine, _exit_code_is_still_running

    assert _command_is_engine(["python", "-m", "football_ai", "run", "--video", "clip.mp4"])
    assert _command_is_engine([sys.executable, "-c", "import time; time.sleep(30)", "football_ai", "run"])
    assert not _command_is_engine([sys.executable, "-c", "import time; time.sleep(30)"])
    assert not _command_is_engine(["python", "-c", "print('football_ai run')"])
    assert _exit_code_is_still_running(259)
    assert not _exit_code_is_still_running(0)
    assert not _exit_code_is_still_running(1)


def _windows_command_buffer(text: str, *, pointer_size: int, base: int, absolute: bool) -> bytes:
    encoded = text.encode("utf-16-le")
    pointer_at = 8 if pointer_size == 8 else 4
    header = pointer_at + pointer_size
    raw = bytearray(header + len(encoded))
    raw[0:2] = len(encoded).to_bytes(2, "little")
    raw[2:4] = (len(encoded) + 2).to_bytes(2, "little")
    pointer = base + header if absolute else header
    raw[pointer_at : pointer_at + pointer_size] = pointer.to_bytes(pointer_size, "little")
    raw[header:] = encoded
    return bytes(raw)


def test_windows_command_line_buffer_accepts_an_absolute_pointer_or_an_offset():
    from football_ai.web.jobs import _command_line_from_process_buffer

    text = "python -m football_ai run --video clip.mp4"
    base = 0x200000
    for pointer_size in (8, 4):
        absolute = _windows_command_buffer(text, pointer_size=pointer_size, base=base, absolute=True)
        offset = _windows_command_buffer(text, pointer_size=pointer_size, base=base, absolute=False)
        assert _command_line_from_process_buffer(absolute, pointer_size=pointer_size, buffer_base=base) == text
        assert _command_line_from_process_buffer(offset, pointer_size=pointer_size, buffer_base=base) == text
    truncated = _windows_command_buffer(text, pointer_size=8, base=base, absolute=True)[:12]
    assert _command_line_from_process_buffer(truncated, pointer_size=8, buffer_base=base) is None
    assert _command_line_from_process_buffer(b"", pointer_size=8, buffer_base=base) is None


def test_empty_jobs_page_does_not_create_a_jobs_directory(tmp_path: Path):
    workspace = _workspace(tmp_path)
    with _client(workspace, tmp_path) as client:
        page = client.get("/jobs")
        assert client.post("/jobs/view").status_code == 405
    assert page.status_code == 200
    assert "还没有任务" in page.text
    assert not (workspace / ".jobs").exists()
