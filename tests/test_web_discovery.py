"""Workspace scanning does not need a GPU, a video, or the web extra."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from football_ai.errors import WebError
from football_ai.web.discovery import (
    discover_runs,
    export_label,
    find_run,
    normalize_run_path,
    quality_label,
    sampling_label,
    video_filename,
    window_label,
)
from football_ai.web.settings import resolve_bind, resolve_workspace_path, workspace_from_config


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def test_video_filename_keeps_only_the_last_segment():
    assert video_filename(None) is None
    assert video_filename("   ") is None
    assert video_filename("broadcast-alpha.mp4") == "broadcast-alpha.mp4"
    assert video_filename("inbox/broadcast-alpha.mp4") == "broadcast-alpha.mp4"
    windows_path = "D:" + "\\matches\\broadcast-alpha.mp4"
    assert video_filename(windows_path) == "broadcast-alpha.mp4"
    assert "matches" not in (video_filename(windows_path) or "")


def test_normalize_run_path_rejects_escape():
    assert normalize_run_path(None) is None
    assert normalize_run_path(" . ") == "."
    assert normalize_run_path("season/match-a") == "season/match-a"
    assert normalize_run_path("season\\match-a") == "season/match-a"
    assert normalize_run_path("../secret") is None
    assert normalize_run_path("season/../secret") is None
    assert normalize_run_path("/tmp/secret") is None
    assert normalize_run_path("season//match-a") is None


def test_empty_workspace_has_no_runs(tmp_path: Path):
    scan = discover_runs(tmp_path)
    assert scan.exists is True
    assert scan.is_directory is True
    assert scan.empty is True
    assert scan.runs == ()


def test_missing_workspace_is_not_reported_as_zero_runs(tmp_path: Path):
    scan = discover_runs(tmp_path / "missing-workspace")
    assert scan.exists is False
    assert scan.is_directory is False
    assert scan.runs == ()
    assert scan.empty is False


def test_workspace_file_is_not_a_directory(tmp_path: Path):
    workspace = tmp_path / "not-a-folder"
    workspace.write_text("x", encoding="utf-8")
    scan = discover_runs(workspace)
    assert scan.exists is True
    assert scan.is_directory is False
    assert scan.runs == ()


def test_discover_reads_manifest_fields_and_leaves_unknowns_empty(tmp_path: Path):
    rich = tmp_path / "season" / "alpha"
    _write(
        rich / "run_manifest.json",
        {
            "run_id": "alpha",
            "created_at": "2024-05-01T03:04:05",
            "football_ai_version": "0.1.0",
            "video_path": "inbox/broadcast-alpha.mp4",
            "window": {
                "start_sec": 12.5,
                "duration_sec": None,
                "effective_start_sec": 12.5,
                "effective_duration_sec": 30,
            },
            "stages": [
                {"name": "detect", "status": "succeeded"},
                {"name": "track", "status": "skipped"},
                {"name": " ", "status": "succeeded"},
            ],
        },
    )
    (rich / "quality_report.json").write_text("{}\n", encoding="utf-8")
    (rich / "quality_report.html").write_text("<p></p>", encoding="utf-8")
    (rich / "standard_tracks.jsonl").write_text('{"sampling_rate": 10}\n', encoding="utf-8")
    _write(
        rich / "standard_tracks_meta.json",
        {
            "sampling_method": "actual_frames_only",
            "sampling_rate": 15,
            "sampling_rate_unit": "Hz",
        },
    )
    (rich / "standard_tracks.csv").write_text("x\n", encoding="utf-8")
    _write(rich / "video_meta.json", {"fps": 50})
    (rich / "annotated_pitch.mp4").write_bytes(b"not-a-video")
    (rich / "tracks.jsonl").write_text('{"fps": 10, "sampling_rate": 10}\n', encoding="utf-8")

    bare = tmp_path / "beta"
    _write(bare / "run_manifest.json", {"run_id": "beta"})

    broken = tmp_path / "gamma"
    broken.mkdir()
    (broken / "run_manifest.json").write_text("not-json", encoding="utf-8")

    scan = discover_runs(tmp_path)
    by_path = {run.relative_path: run for run in scan.runs}
    assert list(by_path) == ["season/alpha", "beta", "gamma"]

    alpha = by_path["season/alpha"]
    assert alpha.manifest_readable is True
    assert alpha.run_id == "alpha"
    assert alpha.video_filename == "broadcast-alpha.mp4"
    assert alpha.window_through_end is True
    assert alpha.window_duration_sec is None
    assert alpha.sampling_rate == 15
    assert alpha.sampling_method == "actual_frames_only"
    assert alpha.video_fps == 50
    assert alpha.stages == (("detect", "succeeded"), ("track", "skipped"))
    assert alpha.artifacts.annotated == ("annotated_pitch.mp4",)
    assert quality_label(alpha.artifacts) == "已有"
    assert export_label(alpha.artifacts) == "已有"
    assert window_label(alpha) == "从 12.5 秒起，直到视频结束；实际 12.5 秒起，30 秒"
    assert sampling_label(alpha) == "方式 actual_frames_only，采样率 15 Hz"
    assert "inbox" not in (alpha.video_filename or "")

    beta = by_path["beta"]
    assert beta.window_start_sec is None
    assert beta.window_through_end is False
    assert beta.sampling_rate is None
    assert beta.video_fps is None
    assert window_label(beta) == "未知"
    assert sampling_label(beta) == "未导出"
    assert quality_label(beta.artifacts) == "未生成"
    assert export_label(beta.artifacts) == "未生成"
    assert beta.video_filename is None

    gamma = by_path["gamma"]
    assert gamma.manifest_readable is False
    assert gamma.run_id is None
    assert window_label(gamma) == "未知"


def test_null_sampling_rate_stays_unknown(tmp_path: Path):
    run_dir = tmp_path / "delta"
    _write(run_dir / "run_manifest.json", {"run_id": "delta", "video_path": "clip.mp4"})
    (run_dir / "standard_tracks.jsonl").write_text("{}\n", encoding="utf-8")
    _write(
        run_dir / "standard_tracks_meta.json",
        {"sampling_method": "actual_frames_only", "sampling_rate": None, "sampling_rate_unit": "Hz"},
    )
    (run_dir / "quality_report.html").write_text("<p></p>", encoding="utf-8")
    run = discover_runs(tmp_path).runs[0]
    assert run.sampling_rate is None
    assert sampling_label(run) == "方式 actual_frames_only，采样率 未知"
    assert quality_label(run.artifacts) == "部分文件已有"
    assert export_label(run.artifacts) == "部分文件已有"


def _symlink_privilege_denied(exc: OSError) -> bool:
    """Windows refuses directory symlinks without the privilege (WinError 1314)."""

    if getattr(exc, "winerror", None) == 1314:
        return True
    return "WinError 1314" in str(exc)


def test_scan_depth_symlink_and_hidden_directories(tmp_path: Path):
    deep = tmp_path / "a" / "b" / "c"
    _write(deep / "run_manifest.json", {"run_id": "deep"})
    too_deep = tmp_path / "e" / "f" / "g" / "h"
    _write(too_deep / "run_manifest.json", {"run_id": "too-deep"})
    hidden = tmp_path / ".secret"
    _write(hidden / "run_manifest.json", {"run_id": "hidden"})
    outside = tmp_path.parent / f"outside-{tmp_path.name}"
    outside.mkdir()
    _write(outside / "run_manifest.json", {"run_id": "outside"})
    link = tmp_path / "linked"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        if not _symlink_privilege_denied(exc):
            raise
        link = None
    (tmp_path / "notes.txt").write_text("not a run", encoding="utf-8")

    found = {run.run_id for run in discover_runs(tmp_path).runs}
    assert "too-deep" not in found
    assert "hidden" not in found
    assert "outside" not in found
    assert found == {"deep"}
    if link is not None:
        assert link.is_symlink()


def test_workspace_that_is_itself_a_run_does_not_list_children(tmp_path: Path):
    _write(tmp_path / "run_manifest.json", {"run_id": "outer", "video_path": "match.mp4"})
    _write(tmp_path / "inner" / "run_manifest.json", {"run_id": "inner"})
    scan = discover_runs(tmp_path)
    assert [run.run_id for run in scan.runs] == ["outer"]
    assert scan.runs[0].relative_path == "."
    assert find_run(scan, ".") is scan.runs[0]
    assert find_run(scan, "inner") is None
    assert find_run(scan, "../secret") is None


def test_workspace_resolution_order(tmp_path: Path, monkeypatch):
    flag = tmp_path / "from-flag"
    env_dir = tmp_path / "from-env"
    configured = tmp_path / "from-config"
    monkeypatch.delenv("FOOTBALL_AI_WORKSPACE", raising=False)
    monkeypatch.delenv("FOOTBALL_AI_WEB_HOST", raising=False)
    monkeypatch.delenv("FOOTBALL_AI_WEB_PORT", raising=False)

    chosen = resolve_workspace_path(
        workspace=str(flag),
        config_directory=configured,
        env={"FOOTBALL_AI_WORKSPACE": str(env_dir)},
        cwd=tmp_path,
    )
    assert chosen == flag.resolve()

    from_env = resolve_workspace_path(
        workspace=None,
        config_directory=configured,
        env={"FOOTBALL_AI_WORKSPACE": str(env_dir)},
        cwd=tmp_path,
    )
    assert from_env == env_dir.resolve()

    from_config = resolve_workspace_path(
        workspace="  ",
        config_directory=configured.resolve(),
        env={},
        cwd=tmp_path,
    )
    assert from_config == configured.resolve()

    fallback = resolve_workspace_path(workspace=None, config_directory=None, env={}, cwd=tmp_path)
    assert fallback == (tmp_path / "outputs").resolve()

    config = tmp_path / "local.yaml"
    config.write_text("output:\n  directory: analysis-runs\n", encoding="utf-8")
    assert workspace_from_config(config, tmp_path) == (tmp_path / "analysis-runs").resolve()

    host, port = resolve_bind(host=None, port=None, env={})
    assert (host, port) == ("127.0.0.1", 8765)
    with pytest.raises(WebError):
        resolve_bind(host=None, port=None, env={"FOOTBALL_AI_WEB_HOST": "0.0.0.0", "FOOTBALL_AI_WEB_PORT": "9000"})
    host, port = resolve_bind(host=None, port=None, env={"FOOTBALL_AI_WEB_HOST": "localhost", "FOOTBALL_AI_WEB_PORT": "9000"})
    assert (host, port) == ("localhost", 9000)
