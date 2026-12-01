"""Analysis workbench routes. The runner is stubbed: no GPU and no real video."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("starlette")
pytest.importorskip("httpx2")

from starlette.testclient import TestClient

from football_ai.cli import main
from football_ai.web.server import create_app
from football_ai.web.workbench import WorkbenchStartError
from tests.conftest import ffprobe_document, install_ffprobe_json, use_placeholder_stages


class FakeRunner:
    def __init__(self, error: str | None = None):
        self.launches = []
        self.error = error

    def start(self, launch):
        self.launches.append(launch)
        if self.error:
            raise WorkbenchStartError(self.error)
        return 4242


def _video(tmp_path: Path, name: str = "broadcast.mp4") -> Path:
    path = tmp_path / name
    path.write_bytes(b"fake-video")
    return path


def _client(tmp_path: Path, runner: FakeRunner | None = None, *, workspace: Path | None = None):
    return TestClient(
        create_app(tmp_path / "runs" if workspace is None else workspace, runner=runner, cwd=tmp_path)
    )


def test_analyze_form_is_empty_and_has_no_upload(tmp_path: Path):
    runner = FakeRunner()
    with _client(tmp_path, runner) as client:
        page = client.get("/analyze")
        home = client.get("/")
    assert page.status_code == 200
    assert "分析工作台" in page.text
    assert "开始分析" in page.text
    assert 'type="file"' not in page.text
    assert 'enctype="application/x-www-form-urlencoded"' in page.text
    assert 'name="duration" value=""' in page.text
    assert 'name="start" value=""' in page.text
    assert 'name="max_frames" value=""' in page.text
    assert 'value="0"' not in page.text
    assert "这一页还没有接到本机网站" not in page.text
    head, _, tail = page.text.partition("即将推出")
    assert 'href="/analyze"' in head
    assert 'href="/jobs"' in head
    assert 'href="/results"' in head
    assert 'href="/quality"' in head
    assert 'href="/export"' in tail
    assert 'href="/clubs"' in tail
    assert runner.launches == []
    assert "打开分析工作台" in home.text
    assert "<form" not in home.text.lower()


def test_get_with_parameters_does_not_start(tmp_path: Path):
    runner = FakeRunner()
    video = _video(tmp_path)
    with _client(tmp_path, runner) as client:
        page = client.get("/analyze", params={"video": str(video), "duration": "0"})
    assert page.status_code == 200
    assert runner.launches == []
    assert 'name="duration" value="0"' in page.text
    assert not (tmp_path / "runs" / ".jobs").exists()


def test_missing_path_rejected_upload_and_bad_parameters_do_not_start(tmp_path: Path):
    runner = FakeRunner()
    video = _video(tmp_path)
    with _client(tmp_path, runner) as client:
        missing = client.post("/analyze", data={"video": str(tmp_path / "missing.mp4")})
        upload = client.post(
            "/analyze",
            files={"video": ("broadcast.mp4", b"not-a-path", "video/mp4")},
        )
        octet = client.post(
            "/analyze",
            content=b"video-bytes",
            headers={"content-type": "application/octet-stream"},
        )
        zero = client.post(
            "/analyze",
            data={"video": str(video), "duration": "0", "max_frames": "0", "device": "gpu"},
        )
        blank = client.post("/analyze", data={"video": "   "})
    assert missing.status_code == 400
    assert "找不到" in missing.text
    assert upload.status_code == 400
    assert "上传" in upload.text
    assert 'type="file"' not in upload.text
    assert octet.status_code == 400
    assert "上传" in octet.text
    assert zero.status_code == 400
    assert "不要填 0" in zero.text
    assert 'name="duration" value="0"' in zero.text
    assert "设备只能是" in zero.text
    assert blank.status_code == 400
    assert runner.launches == []
    assert not (tmp_path / "runs" / ".jobs").exists()


def test_start_keeps_blank_numbers_null_and_reports_the_run(tmp_path: Path):
    runner = FakeRunner()
    video = _video(tmp_path, "比赛.mp4")
    before = {
        "run_manifest.json": b'{"run_id":"kept"}\n',
        "tracks.jsonl": b'{"frame_idx": 1}\n',
        "quality_report.json": b'{"sentinel":"quality"}\n',
    }
    existing = tmp_path / "runs" / "kept"
    existing.mkdir(parents=True)
    for name, body in before.items():
        (existing / name).write_bytes(body)
    with _client(tmp_path, runner) as client:
        response = client.post(
            "/analyze",
            data={"video": "比赛.mp4", "duration": "   ", "start": "", "max_frames": ""},
            follow_redirects=False,
        )
        assert response.status_code == 303
        page = client.get(response.headers["location"])
        library_before = client.get("/library")
    assert page.status_code == 200
    assert "分析已启动" in page.text
    assert "已启动" in page.text
    assert 'data-field="duration">沿用配置（默认一直到视频结束）<' in page.text
    assert 'data-field="max_frames">不限制<' in page.text
    assert 'data-field="start">沿用配置<' in page.text
    assert "比赛.mp4" in page.text
    assert str(video.resolve()) not in page.text
    assert len(runner.launches) == 1
    launch = runner.launches[0]
    assert f'/jobs/view?id={launch.run_id}' in page.text
    assert "查看任务" in page.text
    assert launch.video_path == video.resolve()
    assert launch.duration_sec is None
    assert launch.start_sec is None
    assert launch.max_frames is None
    assert "--duration" not in launch.argv
    assert "--start" not in launch.argv
    assert "--max-frames" not in launch.argv
    assert not launch.output_dir.exists()
    record = json.loads(next((tmp_path / "runs" / ".jobs").glob("*.json")).read_text(encoding="utf-8"))
    assert record["status"] == "started"
    assert record["pid"] == 4242
    assert record["duration_sec"] is None
    assert record["start_sec"] is None
    assert record["max_frames"] is None
    assert record["run_id"] == launch.run_id
    assert record["run_id"] not in library_before.text
    assert ".jobs" not in library_before.text
    for name, body in before.items():
        assert (existing / name).read_bytes() == body

    launch.output_dir.mkdir(parents=True)
    (launch.output_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "run_id": launch.run_id,
                "created_at": "2026-12-01T00:00:00Z",
                "video_path": str(video),
                "window": {"start_sec": 0, "duration_sec": None},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    with _client(tmp_path, runner) as client:
        library = client.get("/library")
    assert launch.run_id in library.text
    assert "比赛.mp4" in library.text
    assert ".jobs" not in library.text


def test_explicit_options_and_a_failed_start(tmp_path: Path):
    config = tmp_path / "custom.yaml"
    config.write_text("input:\n  start_sec: 30\n  duration_sec: null\n", encoding="utf-8")
    video = _video(tmp_path)
    other = tmp_path / "elsewhere"
    runner = FakeRunner()
    with _client(tmp_path, runner) as client:
        kept = client.post(
            "/analyze",
            data={"video": str(video), "config": str(config)},
            follow_redirects=False,
        )
        full = client.post(
            "/analyze",
            data={
                "video": str(video),
                "config": str(config),
                "output": str(other),
                "start": "12.5",
                "duration": "30",
                "model": "yolo11n.pt",
                "frame_stride": "4",
                "max_frames": "3",
                "device": "cpu",
                "save_annotated": "yes",
                "algorithm": "unused",
            },
            follow_redirects=False,
        )
    assert kept.status_code == 303
    assert full.status_code == 303
    plain, chosen = runner.launches
    assert plain.start_sec is None
    assert "--start" not in plain.argv
    assert plain.config_path == config.resolve()
    assert chosen.output_dir.parent == other.resolve()
    assert not chosen.output_dir.exists()
    assert not other.exists()
    argv = list(chosen.argv)
    assert argv[argv.index("--start") + 1] == "12.5"
    assert argv[argv.index("--duration") + 1] == "30"
    assert argv[argv.index("--device") + 1] == "cpu"
    assert "--save-annotated" in argv
    assert "unused" not in argv

    failing = FakeRunner(error="分析进程没有拉起来")
    with _client(tmp_path, failing) as client:
        failed = client.post("/analyze", data={"video": str(video)})
    assert failed.status_code == 400
    assert "没有拉起来" in failed.text
    assert "分析已启动" not in failed.text
    assert "已启动" not in failed.text
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (tmp_path / "runs" / ".jobs").glob("*.json")
    ]
    errors = [item for item in records if item["status"] == "error"]
    assert len(errors) == 1
    assert errors[0]["pid"] is None
    assert errors[0]["error"] == "分析进程没有拉起来"


def test_folder_browser_fills_a_path_without_starting(tmp_path: Path):
    runner = FakeRunner()
    folder = tmp_path / "inbox"
    (folder / "nested").mkdir(parents=True)
    (folder / "match-a.mp4").write_bytes(b"x")
    (folder / ".hidden").mkdir()
    (folder / ".hidden" / "secret.mp4").write_bytes(b"x")
    with _client(tmp_path, runner) as client:
        page = client.get("/analyze", params={"browse": str(folder)})
        missing = client.get("/analyze", params={"browse": str(tmp_path / "absent")})
        chosen = client.get(
            "/analyze",
            params={"browse": str(folder), "video": str(folder / "match-a.mp4")},
        )
    assert page.status_code == 200
    assert "match-a.mp4" in page.text
    assert "nested/" in page.text
    assert "secret.mp4" not in page.text
    assert "常见转播格式" in page.text
    assert "找不到这个文件夹" in missing.text
    assert f'value="{folder / "match-a.mp4"}"' in chosen.text
    assert runner.launches == []
    assert not (tmp_path / "runs" / ".jobs").exists()


def test_unknown_start_record_is_not_found(tmp_path: Path):
    outside = tmp_path / "secret.txt"
    outside.write_text("do-not-show", encoding="utf-8")
    with _client(tmp_path, FakeRunner()) as client:
        missing = client.get("/analyze/started", params={"id": "../secret"})
        blank = client.get("/analyze/started")
        jobs = client.get("/jobs")
    assert missing.status_code == 404
    assert "没有这次启动记录" in missing.text
    assert "do-not-show" not in missing.text
    assert blank.status_code == 404
    assert jobs.status_code == 200
    assert "即将推出" in jobs.text
    assert "查看分析进度" in jobs.text
    assert "<form" not in jobs.text.lower()


def test_real_cli_run_is_discovered_by_the_library(monkeypatch, tmp_path: Path):
    use_placeholder_stages(monkeypatch)
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document())
    workspace = tmp_path / "runs"
    output = workspace / "batch-2026"
    with pytest.raises(SystemExit) as caught:
        main(
            [
                "run",
                "--video",
                str(video),
                "--output",
                str(output),
                "--run-id",
                "batch-2026",
            ]
        )
    assert caught.value.code == 0
    with TestClient(create_app(workspace, cwd=tmp_path)) as client:
        page = client.get("/library")
    assert page.status_code == 200
    assert "batch-2026" in page.text
    assert "broadcast.mp4" in page.text


def test_default_runner_is_used_for_post_and_not_for_get(monkeypatch, tmp_path: Path):
    calls: list[list[str]] = []

    class _Proc:
        pid = 5150

    def fake_popen(args, **kwargs):
        calls.append(list(args))
        return _Proc()

    monkeypatch.setattr("football_ai.web.workbench.subprocess.Popen", fake_popen)
    video = _video(tmp_path)
    with TestClient(create_app(tmp_path / "runs", cwd=tmp_path)) as client:
        assert client.get("/analyze").status_code == 200
        assert client.get("/library").status_code == 200
        assert calls == []
        response = client.post("/analyze", data={"video": str(video)}, follow_redirects=False)
    assert response.status_code == 303
    assert calls and calls[0][1:4] == ["-m", "football_ai", "run"]
    assert "--duration" not in calls[0]
    output = Path(calls[0][calls[0].index("--output") + 1])
    assert not output.exists()
    record = json.loads(next((tmp_path / "runs" / ".jobs").glob("*.json")).read_text(encoding="utf-8"))
    assert record["pid"] == 5150
    assert record["duration_sec"] is None
    assert record["status"] == "started"
