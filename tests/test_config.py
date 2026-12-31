"""Configuration loading, defaults, and CLI overrides."""

from __future__ import annotations

from pathlib import Path

import pytest

from football_ai.config import (
    apply_cli_overrides,
    default_config,
    load_config,
    resolve_config_path,
    validate_config,
)
from football_ai.errors import ConfigError
from tests.conftest import REPO_ROOT


def test_builtin_defaults_match_hardware_budget():
    config = default_config()
    assert config.input.video_path is None
    assert config.input.start_sec == 0.0
    assert config.input.duration_sec is None
    assert config.output.directory == Path("outputs")
    assert config.runtime.device == "auto"
    assert config.runtime.fp16 is True
    assert config.runtime.max_vram_gb == 8.0
    assert config.detection.backend == "ultralytics"
    assert config.detection.model == "yolo11s.pt"
    assert config.detection.weights_dir == Path("weights")
    assert config.detection.conf_threshold == 0.25
    assert config.detection.iou_threshold == 0.45
    assert config.detection.imgsz == 960
    assert config.detection.batch_size == 8
    assert config.detection.frame_stride == 1
    assert config.detection.max_frames is None
    assert config.detection.save_annotated_video is False
    assert config.detection.class_map["person"] == "player"
    assert config.detection.class_map["sports ball"] == "ball"
    assert config.detection.class_map["player"] == "player"
    assert config.detection.class_map["goalkeeper"] == "goalkeeper"
    assert config.detection.class_map["referee"] == "referee"
    assert config.detection.class_map["ball"] == "ball"
    assert config.roles.team_similarity_thresh == 0.62
    assert config.roles.min_feature_boxes == 8
    assert config.roles.end_zone_fraction == 0.18
    assert config.roles.link_iou == 0.30
    assert config.tracking.track_high_thresh == 0.5
    assert config.tracking.track_low_thresh == 0.1
    assert config.tracking.new_track_thresh == 0.55
    assert config.tracking.ball_new_track_thresh == 0.25
    assert config.tracking.match_thresh == 0.3
    assert config.tracking.track_buffer == 30
    assert config.tracking.shot_cut_enabled is True
    assert config.tracking.shot_cut_hist_thresh == 0.45
    assert config.tracking.shot_cut_min_gap_frames == 10
    assert config.tracking.reid_enabled is True
    assert config.tracking.reid_similarity_thresh == 0.72
    assert config.tracking.team_clustering_enabled is True
    assert config.tracking.max_reid_gallery_per_track == 5
    assert config.tracking.save_annotated_video is False
    assert config.jersey_ocr.backend == "rapidocr"
    assert config.jersey_ocr.torso_y_start == 0.12
    assert config.jersey_ocr.torso_y_end == 0.58
    assert config.jersey_ocr.torso_x_margin == 0.12
    assert config.jersey_ocr.min_crop_width == 14
    assert config.jersey_ocr.min_crop_height == 20
    assert config.jersey_ocr.min_track_confidence == 0.35
    assert config.jersey_ocr.max_crops_per_track == 12
    assert config.jersey_ocr.upscale_min_height == 64
    assert config.jersey_ocr.min_number == 1
    assert config.jersey_ocr.max_number == 99
    assert config.jersey_ocr.min_ocr_confidence == 0.45
    assert config.jersey_ocr.min_votes == 2
    assert config.jersey_ocr.min_vote_ratio == 0.5
    assert config.jersey_ocr.merge_same_team_jersey is True
    assert config.jersey_ocr.save_annotated_video is False
    assert config.calibration.pitch_length_m == 105.0
    assert config.calibration.pitch_width_m == 68.0
    assert config.calibration.quality_threshold == 0.55
    assert config.calibration.save_annotated_video is False
    assert config.metrics.smooth_window == 7
    assert config.metrics.smooth_polyorder == 2
    assert config.metrics.max_step_speed_mps == 20.0
    assert config.metrics.sprint_speed_mps == 7.0
    assert config.metrics.sprint_min_duration_sec == 1.0
    assert config.metrics.save_annotated_video is False
    assert config.report.min_speed_samples == 4
    assert config.quality.short_visible_track_sec is None
    assert config.stages.detect is True
    assert config.stages.roles is True
    assert config.stages.track is True
    assert config.stages.jersey_ocr is True
    assert config.stages.calibrate is True
    assert config.stages.metrics is True
    assert config.stages.report is True
    assert config.stages.quality is True
    assert config.stages.export_tracks is True


def test_default_yaml_matches_builtin_defaults():
    loaded = load_config(REPO_ROOT / "configs" / "default.yaml")
    assert loaded == default_config()
    text = (REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8")
    assert "video_path: null" in text


def test_partial_yaml_keeps_defaults_and_cli_overrides_video(tmp_path: Path):
    path = tmp_path / "local.yaml"
    path.write_text(
        """
input:
  video_path: from-yaml.mp4
  start_sec: 4
  duration_sec: 9
output:
  directory: custom-out
runtime:
  device: cpu
  fp16: false
  max_vram_gb: 4
stages:
  detect: false
  track: true
""",
        encoding="utf-8",
    )
    loaded = load_config(path)
    assert loaded.input.video_path == Path("from-yaml.mp4")
    assert loaded.input.start_sec == 4.0
    assert loaded.input.duration_sec == 9.0
    assert loaded.output.directory == Path("custom-out")
    assert loaded.runtime.device == "cpu"
    assert loaded.runtime.fp16 is False
    assert loaded.runtime.max_vram_gb == 4.0
    assert loaded.stages.detect is False
    assert loaded.stages.track is True
    assert loaded.stages.report is True
    assert loaded.stages.quality is True
    assert loaded.stages.export_tracks is True
    assert loaded.detection.model == "yolo11s.pt"
    assert loaded.detection.class_map["sports ball"] == "ball"
    assert loaded.tracking.track_buffer == 30
    assert loaded.tracking.ball_new_track_thresh == 0.25
    assert loaded.tracking.reid_similarity_thresh == 0.72
    assert loaded.jersey_ocr.backend == "rapidocr"
    assert loaded.jersey_ocr.min_votes == 2

    updated = apply_cli_overrides(
        loaded,
        video_path="other.mp4",
        start_sec=0.5,
        duration_sec=1,
    )
    assert updated.input.video_path == Path("other.mp4")
    assert updated.input.start_sec == 0.5
    assert updated.input.duration_sec == 1.0
    assert updated.runtime == loaded.runtime
    assert updated.output == loaded.output
    validate_config(updated, require_video=True)


def test_omitted_override_keeps_yaml_value(tmp_path: Path):
    path = tmp_path / "local.yaml"
    path.write_text(
        "input:\n  video_path: kept.mp4\n  start_sec: 3\n  duration_sec: 5\n",
        encoding="utf-8",
    )
    updated = apply_cli_overrides(load_config(path))
    assert updated.input.video_path == Path("kept.mp4")
    assert updated.input.start_sec == 3.0
    assert updated.input.duration_sec == 5.0


def test_unknown_keys_are_rejected(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text("video: somewhere.mp4\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown config key"):
        load_config(path)


def test_unknown_stage_key_is_rejected(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text("stages:\n  detect: true\n  ocr: true\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown stages key"):
        load_config(path)


def test_invalid_runtime_values(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text("runtime:\n  device: CUDA\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="runtime.device"):
        load_config(path)

    path.write_text("runtime:\n  fp16: 'true'\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="runtime.fp16"):
        load_config(path)

    path.write_text("runtime:\n  max_vram_gb: 0\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="max_vram_gb"):
        load_config(path)


def test_invalid_window(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text("input:\n  start_sec: -1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="start_sec"):
        load_config(path)
    path.write_text("input:\n  duration_sec: 0\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="duration_sec"):
        load_config(path)
    path.write_text("input:\n  video_path: ''\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="empty"):
        load_config(path)


def test_detection_overrides_and_invalid_values(tmp_path: Path):
    updated = apply_cli_overrides(
        default_config(),
        model="yolo11n.pt",
        frame_stride=2,
        max_frames=12,
        save_annotated=True,
        device="cpu",
    )
    assert updated.detection.model == "yolo11n.pt"
    assert updated.detection.frame_stride == 2
    assert updated.detection.max_frames == 12
    assert updated.detection.save_annotated_video is True
    assert updated.tracking.save_annotated_video is True
    assert updated.jersey_ocr.save_annotated_video is True
    assert updated.calibration.save_annotated_video is True
    assert updated.metrics.save_annotated_video is True
    assert updated.detection.imgsz == 960
    assert updated.detection.batch_size == 8
    assert updated.runtime.device == "cpu"
    assert updated.runtime.fp16 is True
    assert updated.runtime.max_vram_gb == 8.0

    kept = apply_cli_overrides(updated, save_annotated=None, model=None, device=None)
    assert kept.detection.save_annotated_video is True
    assert kept.tracking.save_annotated_video is True
    assert kept.jersey_ocr.save_annotated_video is True
    assert kept.calibration.save_annotated_video is True
    assert kept.metrics.save_annotated_video is True
    assert kept.detection.model == "yolo11n.pt"
    assert kept.runtime.device == "cpu"

    path = tmp_path / "bad.yaml"
    path.write_text("detection:\n  frame_stride: 0\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="frame_stride"):
        load_config(path)
    path.write_text("detection:\n  conf_threshold: 1.5\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="conf_threshold"):
        load_config(path)
    path.write_text("detection:\n  backend: other\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="backend"):
        load_config(path)
    path.write_text("detection:\n  class_map:\n    Person: player\n    person: ball\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="more than once"):
        load_config(path)
    path.write_text("detection:\n  extra: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown detection key"):
        load_config(path)

    path.write_text(
        "tracking:\n  track_low_thresh: 0.8\n  track_high_thresh: 0.2\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="track_low_thresh"):
        load_config(path)
    path.write_text("tracking:\n  match_thresh: 0\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="match_thresh"):
        load_config(path)
    path.write_text("tracking:\n  track_buffer: -1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="track_buffer"):
        load_config(path)
    path.write_text("tracking:\n  shot_cut_enabled: 'yes'\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="shot_cut_enabled"):
        load_config(path)
    path.write_text("tracking:\n  extra: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown tracking key"):
        load_config(path)
    path.write_text("jersey_ocr:\n  backend: parseq\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="jersey_ocr.backend"):
        load_config(path)
    path.write_text("jersey_ocr:\n  torso_y_start: 0.8\n  torso_y_end: 0.2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="torso_y_start"):
        load_config(path)
    path.write_text("jersey_ocr:\n  min_vote_ratio: 0\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="min_vote_ratio"):
        load_config(path)
    path.write_text("jersey_ocr:\n  extra: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown jersey_ocr key"):
        load_config(path)
    path.write_text(
        "tracking:\n  ball_new_track_thresh: 0.05\n  track_low_thresh: 0.1\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="ball_new_track_thresh"):
        load_config(path)


def test_missing_config_file(tmp_path: Path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")


def test_require_video():
    with pytest.raises(ConfigError, match="No input video"):
        validate_config(default_config(), require_video=True)


def test_resolve_config_path(tmp_path: Path):
    assert resolve_config_path(None, cwd=REPO_ROOT) == REPO_ROOT / "configs" / "default.yaml"
    assert resolve_config_path(None, cwd=tmp_path) is None
    with pytest.raises(ConfigError, match="not found"):
        resolve_config_path("missing.yaml", cwd=tmp_path)
    explicit = resolve_config_path("configs/default.yaml", cwd=REPO_ROOT)
    assert explicit == REPO_ROOT / "configs" / "default.yaml"


def test_invalid_metrics_step_cap(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text("metrics:\n  max_step_speed_mps: 0\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="max_step_speed_mps"):
        load_config(path)
    path.write_text("metrics:\n  max_step_speed_mps: 7\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="sprint_speed_mps"):
        load_config(path)
    path.write_text("metrics:\n  extra: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown metrics key"):
        load_config(path)


def test_invalid_report_values(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text("report:\n  min_speed_samples: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="min_speed_samples"):
        load_config(path)
    path.write_text("report:\n  extra: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown report key"):
        load_config(path)
