"""Pipeline status, timings, and the run directory written by execute_run."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

from football_ai.config import RunConfig, apply_cli_overrides
from football_ai.errors import StageFailedError
from football_ai.io import read_json
from football_ai.pipeline import (
    Pipeline,
    PlaceholderStage,
    StageOutcome,
    default_stages,
    execute_run,
)
from football_ai.schemas import (
    STAGE_NAMES,
    STATUS_FAILED,
    STATUS_NOT_IMPLEMENTED,
    STATUS_NOT_STARTED,
    STATUS_SKIPPED,
    STATUS_SUCCEEDED,
)
from tests.conftest import ffprobe_document, install_ffprobe_json


class _SuccessStage:
    name = "detect"

    def is_enabled(self, config) -> bool:
        return config.stages.detect

    def run(self, context) -> StageOutcome:
        return StageOutcome(status=STATUS_SUCCEEDED, message="recorded a placeholder hit")


class _FailStage:
    name = "detect"

    def is_enabled(self, config) -> bool:
        return True

    def run(self, context) -> StageOutcome:
        raise RuntimeError("detector exploded")


class _ShouldNotRun:
    name = "track"

    def is_enabled(self, config) -> bool:
        return True

    def run(self, context) -> StageOutcome:
        raise AssertionError("later stage should not start after a failure")


def _config(video: Path, *, detect: bool = True) -> RunConfig:
    config = apply_cli_overrides(RunConfig(), video_path=str(video))
    if detect:
        return config
    return replace(config, stages=replace(config.stages, detect=False))


def test_default_stages_follow_contract_order():
    assert [stage.name for stage in default_stages()] == list(STAGE_NAMES)


def test_execute_run_writes_manifest_and_initialized_artifacts(monkeypatch, tmp_path: Path):
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document())
    run_dir = tmp_path / "run"
    fixed = datetime(2026, 11, 27, 16, 20, 30, tzinfo=timezone.utc)
    manifest = execute_run(
        _config(video),
        run_dir=run_dir,
        config_path=None,
        run_id="unit-run",
        clock=lambda: fixed,
        stages=[PlaceholderStage(name) for name in STAGE_NAMES],
    )
    assert manifest.run_id == "unit-run"
    assert manifest.output_dir == str(run_dir.resolve())
    assert manifest.video_path == str(video.resolve())
    assert manifest.window.effective_duration_sec == 10.0
    assert [stage.name for stage in manifest.stages] == list(STAGE_NAMES)
    assert {stage.status for stage in manifest.stages} == {STATUS_NOT_IMPLEMENTED}
    assert all(stage.enabled for stage in manifest.stages)
    assert all(stage.elapsed_sec is not None and stage.elapsed_sec >= 0 for stage in manifest.stages)
    assert all(stage.started_at == "2026-11-27T16:20:30Z" for stage in manifest.stages)

    on_disk = read_json(run_dir / "run_manifest.json")
    assert on_disk["schema_version"] == 1
    assert on_disk["football_ai_version"] == "0.1.0"
    assert on_disk["runtime"] == {"device": "auto", "fp16": True, "max_vram_gb": 8.0}
    assert on_disk["artifacts"]["detections"] == "detections.jsonl"
    video_meta = json.loads((run_dir / "video_meta.json").read_text(encoding="utf-8"))
    assert video_meta["width"] == 1920
    assert video_meta["frame_count"] == 250
    assert (run_dir / "detections.jsonl").read_text(encoding="utf-8") == ""
    assert (run_dir / "tracks.jsonl").read_text(encoding="utf-8") == ""


def test_disabled_stage_is_skipped(monkeypatch, tmp_path: Path):
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document())
    manifest = execute_run(_config(video, detect=False), run_dir=tmp_path / "run", run_id="skip-run")
    detect = manifest.stages[0]
    assert detect.name == "detect"
    assert detect.status == STATUS_SKIPPED
    assert detect.enabled is False
    assert detect.elapsed_sec == 0.0
    roles = manifest.stages[1]
    assert roles.name == "roles"
    assert roles.status == STATUS_SUCCEEDED
    assert roles.metrics is not None
    assert roles.metrics["frames_processed"] == 0
    assert roles.metrics["relabeled"] == 0
    track = manifest.stages[2]
    assert track.name == "track"
    assert track.status == STATUS_SUCCEEDED
    assert track.metrics is not None
    assert track.metrics["frames_processed"] == 0
    assert track.metrics["total_tracks"] == 0
    assert track.metrics["unique_track_ids"] == 0
    assert track.metrics["unique_entity_ids"] == 0
    assert track.metrics["shot_cuts_detected"] == 0
    jersey = manifest.stages[3]
    assert jersey.name == "jersey_ocr"
    assert jersey.status == STATUS_SUCCEEDED
    assert jersey.metrics is not None
    assert jersey.metrics["tracks_evaluated"] == 0
    assert jersey.metrics["crops_evaluated"] == 0
    assert jersey.metrics["tracks_with_jersey"] == 0
    assert jersey.metrics["unique_players"] == 0
    assert jersey.metrics["merged_entities_count"] == 0
    assert jersey.metrics["backend_used"] == "rapidocr"
    assert jersey.metrics["elapsed_sec"] == jersey.elapsed_sec
    assert manifest.stages[4].name == "calibrate"
    assert manifest.stages[4].status == STATUS_SUCCEEDED
    assert manifest.stages[4].metrics["shots_evaluated"] == 0
    assert manifest.stages[4].metrics["points_projected"] == 0
    assert manifest.stages[5].name == "metrics"
    assert manifest.stages[5].status == STATUS_SUCCEEDED
    assert manifest.stages[5].metrics["players_scored"] == 0
    assert manifest.stages[5].metrics["heatmaps_written"] >= 1
    assert manifest.stages[6].name == "report"
    assert manifest.stages[6].status == STATUS_SUCCEEDED
    assert manifest.stages[7].name == "quality"
    assert manifest.stages[7].status == STATUS_SUCCEEDED
    assert manifest.stages[8].name == "export_tracks"
    assert manifest.stages[8].status == STATUS_SUCCEEDED
    assert manifest.stages[8].metrics is not None
    assert manifest.stages[8].metrics["sampling_method"] == "actual_frames_only"
    assert manifest.stages[8].metrics["frames"] == 0
    report_path = tmp_path / "run" / "report.json"
    html_path = tmp_path / "run" / "report.html"
    quality_path = tmp_path / "run" / "quality_report.json"
    quality_html = tmp_path / "run" / "quality_report.html"
    assert report_path.is_file()
    assert html_path.is_file()
    assert quality_path.is_file()
    assert quality_html.is_file()
    export_meta = read_json(tmp_path / "run" / "standard_tracks_meta.json")
    assert export_meta["sampling_method"] == "actual_frames_only"
    assert export_meta["match_id"] is None
    assert export_meta["run_id"] == "skip-run"
    assert export_meta["claimed_complete_10fps_sample"] is False
    assert (tmp_path / "run" / "standard_tracks.jsonl").is_file()
    assert (tmp_path / "run" / "standard_tracks.csv").is_file()
    quality = read_json(quality_path)
    assert quality["overview"]["calibration_validity"]["shot"]["ratio"] is None
    assert quality["overview"]["calibration_validity"]["frame"]["ratio"] is None
    assert quality["overview"]["calibration_validity"]["point"]["ratio"] is None
    assert quality["overview"]["jersey"]["average_confidence"] is None
    report = read_json(report_path)
    assert report["distance_unit"] == "m"
    assert report["speed_unit"] == "m/s"
    assert report["totals"]["distance_m"] is None
    assert report["totals"]["max_speed_mps"] is None
    assert report["players"] == []


def test_successful_custom_stage_is_recorded(monkeypatch, tmp_path: Path):
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document())
    manifest = execute_run(
        _config(video),
        run_dir=tmp_path / "run",
        stages=[_SuccessStage()],
        run_id="ok-run",
    )
    assert manifest.stages[0].status == STATUS_SUCCEEDED
    assert manifest.stages[0].message == "recorded a placeholder hit"


def test_failed_stage_stops_the_pipeline_and_still_writes_manifest(monkeypatch, tmp_path: Path):
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document())
    run_dir = tmp_path / "run"
    with pytest.raises(StageFailedError, match="detector exploded"):
        execute_run(
            _config(video),
            run_dir=run_dir,
            stages=[_FailStage(), _ShouldNotRun()],
            run_id="bad-run",
        )
    payload = read_json(run_dir / "run_manifest.json")
    assert payload["stages"][0]["status"] == STATUS_FAILED
    assert payload["stages"][0]["message"] == "detector exploded"
    assert payload["stages"][1]["status"] == STATUS_NOT_STARTED
    assert payload["stages"][1]["elapsed_sec"] is None
    assert (run_dir / "video_meta.json").is_file()


def test_duplicate_stage_names_are_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        Pipeline([_SuccessStage(), _FailStage()])


def test_window_is_clamped_to_video_duration(monkeypatch, tmp_path: Path):
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document(duration="10.0", nb_frames="250"))
    config = apply_cli_overrides(RunConfig(), video_path=str(video), start_sec=8, duration_sec=5)
    config = replace(config, stages=replace(config.stages, detect=False))
    manifest = execute_run(config, run_dir=tmp_path / "run", run_id="window-run")
    assert manifest.window.start_sec == 8
    assert manifest.window.duration_sec == 5
    assert manifest.window.effective_start_sec == 8
    assert manifest.window.effective_duration_sec == pytest.approx(2.0)
