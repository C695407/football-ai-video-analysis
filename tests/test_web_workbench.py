"""Workbench form rules. No GPU, no video decode, no Starlette."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from football_ai.web.workbench import (
    CliRunner,
    build_cli_argv,
    fields_from_urlencoded,
    list_directory,
    parse_start_form,
    prepare_launch,
    started_view,
    values_from_mapping,
    write_job,
)


def _video(tmp_path: Path, name: str = "broadcast.mp4") -> Path:
    path = tmp_path / name
    path.write_bytes(b"fake-video")
    return path


def _parse(tmp_path: Path, fields: dict[str, str], *, workspace: Path | None = None):
    return parse_start_form(
        fields,
        workspace=tmp_path / "runs" if workspace is None else workspace,
        cwd=tmp_path,
    )


def test_blank_optional_numbers_stay_unset(tmp_path: Path):
    video = _video(tmp_path)
    spec, values, errors = _parse(
        tmp_path,
        {"video": str(video), "start": "  ", "duration": "", "max_frames": "", "frame_stride": " "},
    )
    assert errors == ()
    assert spec is not None
    assert spec.start_sec is None
    assert spec.duration_sec is None
    assert spec.max_frames is None
    assert spec.frame_stride is None
    assert spec.save_annotated is None
    assert spec.device is None
    assert spec.model is None
    assert spec.config_path is None
    assert values.start == "  "
    assert values.duration == ""
    launch = prepare_launch(spec, workspace=tmp_path / "runs", cwd=tmp_path)
    argv = list(launch.argv)
    for flag in ("--start", "--duration", "--max-frames", "--frame-stride", "--model", "--device", "--config"):
        assert flag not in argv
    assert "--save-annotated" not in argv
    assert argv[argv.index("--run-id") + 1] == launch.run_id
    assert argv[argv.index("--output") + 1] == str(launch.output_dir)
    assert not launch.output_dir.exists()
    assert not (tmp_path / "runs").exists()


def test_explicit_zero_start_is_kept_and_zero_duration_is_rejected(tmp_path: Path):
    video = _video(tmp_path)
    spec, _, errors = _parse(tmp_path, {"video": str(video), "start": "0", "duration": ""})
    assert errors == ()
    assert spec is not None
    assert spec.start_sec == 0
    argv = build_cli_argv(prepare_launch(spec, workspace=tmp_path / "runs", cwd=tmp_path))
    assert argv[argv.index("--start") + 1] == "0"
    assert "--duration" not in argv

    spec, values, errors = _parse(tmp_path, {"video": str(video), "duration": "0", "max_frames": "0"})
    assert spec is None
    assert values.duration == "0"
    assert any("不要填 0" in error for error in errors)
    assert any("最大帧数" in error for error in errors)


def test_blank_start_does_not_override_a_config_start(tmp_path: Path):
    video = _video(tmp_path)
    config = tmp_path / "custom.yaml"
    config.write_text("input:\n  start_sec: 30\n  duration_sec: null\n", encoding="utf-8")
    spec, _, errors = _parse(tmp_path, {"video": str(video), "config": str(config)})
    assert errors == ()
    assert spec is not None
    assert spec.start_sec is None
    assert spec.duration_sec is None
    assert spec.config_path == config.resolve()
    argv = build_cli_argv(prepare_launch(spec, workspace=tmp_path / "runs", cwd=tmp_path))
    assert argv[argv.index("--config") + 1] == str(config.resolve())
    assert "--start" not in argv
    assert "--duration" not in argv


def test_real_flags_are_forwarded_and_unknown_fields_are_ignored(tmp_path: Path):
    video = _video(tmp_path, "比赛.mp4")
    other = tmp_path / "elsewhere"
    spec, _, errors = _parse(
        tmp_path,
        {
            "video": f'"{video}"',
            "output": str(other),
            "start": "12.5",
            "duration": "30",
            "model": " yolo11n.pt ",
            "frame_stride": "4",
            "max_frames": "3",
            "device": "cpu",
            "save_annotated": "yes",
            "algorithm": "not-a-real-flag",
        },
    )
    assert errors == ()
    assert spec is not None
    assert spec.video_path == video.resolve()
    assert spec.output_workspace == other.resolve()
    assert spec.start_sec == 12.5
    assert spec.duration_sec == 30.0
    assert spec.model == "yolo11n.pt"
    assert spec.frame_stride == 4
    assert spec.max_frames == 3
    assert spec.device == "cpu"
    assert spec.save_annotated is True
    launch = prepare_launch(spec, workspace=tmp_path / "runs", cwd=tmp_path)
    argv = list(launch.argv)
    assert argv[argv.index("--start") + 1] == "12.5"
    assert argv[argv.index("--duration") + 1] == "30"
    assert argv[argv.index("--model") + 1] == "yolo11n.pt"
    assert argv[argv.index("--frame-stride") + 1] == "4"
    assert argv[argv.index("--max-frames") + 1] == "3"
    assert argv[argv.index("--device") + 1] == "cpu"
    assert "--save-annotated" in argv
    assert "not-a-real-flag" not in argv
    assert "algorithm" not in argv
    assert not other.exists()


def test_relative_video_uses_the_cwd_and_a_missing_path_is_an_error(tmp_path: Path):
    video = _video(tmp_path, "clip.mp4")
    spec, _, errors = _parse(tmp_path, {"video": "clip.mp4"})
    assert errors == ()
    assert spec is not None
    assert spec.video_path == video.resolve()

    spec, _, errors = _parse(tmp_path, {"video": ""})
    assert spec is None
    assert any("不要通过浏览器上传" in error for error in errors)

    spec, _, errors = _parse(tmp_path, {"video": str(tmp_path / "missing.mp4")})
    assert spec is None
    assert any("找不到" in error for error in errors)

    spec, _, errors = _parse(tmp_path, {"video": str(tmp_path)})
    assert spec is None
    assert any("不是可读的视频文件" in error for error in errors)

    spec, _, errors = _parse(tmp_path, {"video": "http://example.com/watch"})
    assert spec is None
    assert any("网址" in error for error in errors)


def test_invalid_numbers_devices_and_uploads_do_not_become_zero(tmp_path: Path):
    video = _video(tmp_path)
    cases = [
        {"duration": "abc"},
        {"duration": "1,5"},
        {"duration": "0.0"},
        {"duration": "0e0"},
        {"start": "-1"},
        {"start": "nan"},
        {"frame_stride": "1.5"},
        {"frame_stride": "0"},
        {"max_frames": "nope"},
        {"device": "gpu"},
        {"device": "cuda:0"},
        {"save_annotated": "false"},
        {"save_annotated": "0"},
    ]
    for extra in cases:
        spec, _, errors = _parse(tmp_path, {"video": str(video), **extra})
        assert spec is None, extra
        assert errors, extra
        assert all("写成 0" not in error or "不会" in error or "不要" in error or "不能" in error for error in errors)

    spec, _, errors = _parse(tmp_path, {"video": str(video), "file": object()})  # type: ignore[dict-item]
    assert spec is None
    assert any("上传" in error for error in errors)


def test_broken_or_missing_config_is_reported(tmp_path: Path):
    video = _video(tmp_path)
    spec, _, errors = _parse(tmp_path, {"video": str(video), "config": str(tmp_path / "missing.yaml")})
    assert spec is None
    assert any("找不到这个配置文件" in error for error in errors)

    broken = tmp_path / "broken.yaml"
    broken.write_text(":\n  broken: [", encoding="utf-8")
    spec, _, errors = _parse(tmp_path, {"video": str(video), "config": str(broken)})
    assert spec is None
    assert any("配置文件不能用" in error for error in errors)

    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "default.yaml").write_text("input:\n  duration_sec: 0\n", encoding="utf-8")
    spec, _, errors = _parse(tmp_path, {"video": str(video)})
    assert spec is None
    assert any("配置文件不能用" in error for error in errors)


def test_output_workspace_must_be_a_directory_and_defaults_to_the_site(tmp_path: Path):
    video = _video(tmp_path)
    blocked = tmp_path / "not-a-dir"
    blocked.write_text("x", encoding="utf-8")
    spec, _, errors = _parse(tmp_path, {"video": str(video), "output": str(blocked)})
    assert spec is None
    assert any("文件夹" in error for error in errors)

    workspace = tmp_path / "site"
    spec, _, errors = _parse(tmp_path, {"video": str(video), "output": "  "}, workspace=workspace)
    assert errors == ()
    assert spec is not None
    assert spec.output_workspace == workspace.resolve()


def test_job_record_keeps_nulls_and_the_view_does_not_print_zero(tmp_path: Path):
    video = _video(tmp_path)
    spec, _, errors = _parse(tmp_path, {"video": str(video), "start": "0"})
    assert errors == ()
    assert spec is not None
    launch = prepare_launch(spec, workspace=tmp_path / "runs", cwd=tmp_path)
    path = write_job(tmp_path / "runs", launch, status="started", pid=4242, error=None)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["start_sec"] == 0
    assert payload["duration_sec"] is None
    assert payload["max_frames"] is None
    assert payload["frame_stride"] is None
    assert payload["model"] is None
    assert payload["device"] is None
    assert payload["save_annotated"] is None
    assert payload["config_path"] is None
    assert payload["pid"] == 4242
    assert payload["status"] == "started"
    assert payload["finished_at"] is None
    assert payload["exit_code"] is None
    assert not launch.output_dir.exists()
    view = started_view(payload)
    assert view["start"] == "0 秒"
    assert view["duration"].startswith("沿用配置")
    assert view["max_frames"] == "不限制"
    assert "0" not in str(view["duration"])
    assert "0" not in str(view["max_frames"])
    assert view["video_filename"] == video.name
    assert str(video) not in str(view["video_filename"])


def test_cli_runner_spawns_without_creating_the_run_directory(monkeypatch, tmp_path: Path):
    video = _video(tmp_path)
    spec, _, errors = _parse(tmp_path, {"video": str(video)})
    assert errors == ()
    assert spec is not None
    launch = prepare_launch(spec, workspace=tmp_path / "runs", cwd=tmp_path)
    seen: dict[str, object] = {}

    class _Proc:
        pid = 5150

    def fake_popen(args, **kwargs):
        seen["args"] = list(args)
        seen["kwargs"] = kwargs
        return _Proc()

    monkeypatch.setattr("football_ai.web.workbench.subprocess.Popen", fake_popen)
    pid = CliRunner().start(launch)
    assert pid == 5150
    assert seen["args"] == list(launch.argv)
    assert seen["args"][0] == sys.executable
    kwargs = seen["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["cwd"] == str(tmp_path.resolve())
    assert kwargs["stdin"] is subprocess.DEVNULL
    assert kwargs["stderr"] is subprocess.STDOUT
    assert kwargs["env"]["PYTHONUNBUFFERED"] == "1"
    if os.name == "nt":
        assert kwargs["creationflags"] & subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        assert kwargs["start_new_session"] is True
    assert not launch.output_dir.exists()
    assert "football_ai" in launch.log_path.read_text(encoding="utf-8")


def test_directory_browser_lists_files_and_skips_hidden_names(tmp_path: Path):
    folder = tmp_path / "inbox"
    (folder / "nested").mkdir(parents=True)
    (folder / "match-a.mp4").write_bytes(b"x")
    (folder / "notes.txt").write_text("hi", encoding="utf-8")
    hidden = folder / ".hidden"
    hidden.mkdir()
    (hidden / "secret.mp4").write_bytes(b"x")
    values = values_from_mapping({"browse": str(folder)})
    view = list_directory(str(folder), cwd=tmp_path, values=values)
    names = [entry.name for entry in view.entries]
    assert "nested/" in names
    assert "match-a.mp4" in names
    assert "notes.txt" in names
    assert all("secret" not in name for name in names)
    video_entry = next(entry for entry in view.entries if entry.name == "match-a.mp4")
    assert video_entry.hint == "常见转播格式"
    assert "video=" in video_entry.href
    assert view.error is None

    missing = list_directory(str(tmp_path / "no-such"), cwd=tmp_path, values=values)
    assert missing.error is not None
    assert missing.entries == ()

    chosen = list_directory(str(folder / "match-a.mp4"), cwd=tmp_path, values=values)
    assert chosen.use_as_video == str((folder / "match-a.mp4").resolve())


def test_urlencoded_body_keeps_an_empty_duration():
    fields = fields_from_urlencoded("video=%E6%AF%94%E8%B5%9B.mp4&duration=&start=12.5")
    assert fields["video"] == "比赛.mp4"
    assert fields["duration"] == ""
    assert fields["start"] == "12.5"
