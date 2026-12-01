"""CLI behaviour for probe and run, using a stubbed ffprobe."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from football_ai.cli import main
from tests.conftest import REPO_ROOT, ffprobe_document, install_ffprobe_json, use_placeholder_stages


def test_probe_text_and_json(monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    video = tmp_path / "match.mkv"
    video.write_bytes(b"abc")
    install_ffprobe_json(monkeypatch, ffprobe_document(include_audio=False))

    with pytest.raises(SystemExit) as caught:
        main(["probe", str(video)])
    assert caught.value.code == 0
    text = capsys.readouterr().out
    assert "width: 1920" in text
    assert "video_codec: h264" in text
    assert "has_audio: false" in text
    assert "audio_codec: null" in text

    with pytest.raises(SystemExit) as caught:
        main(["probe", str(video), "--json"])
    assert caught.value.code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["path"] == str(video.resolve())
    assert payload["frame_count"] == 250
    assert payload["has_audio"] is False


def test_probe_and_run_accept_non_ascii_filename(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    use_placeholder_stages(monkeypatch)
    video = tmp_path / "中文比赛.mp4"
    video.write_bytes(b"abc")
    install_ffprobe_json(monkeypatch, ffprobe_document())
    output = tmp_path / "run"

    with pytest.raises(SystemExit) as caught:
        main(["probe", str(video), "--json"])
    assert caught.value.code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["path"] == str(video.resolve())
    assert payload["path"].endswith("中文比赛.mp4")

    with pytest.raises(SystemExit) as caught:
        main(["run", "--video", str(video), "--output", str(output)])
    assert caught.value.code == 0
    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["video_path"] == str(video.resolve())
    video_meta = json.loads((output / "video_meta.json").read_text(encoding="utf-8"))
    assert video_meta["path"].endswith("中文比赛.mp4")


def test_probe_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    missing = tmp_path / "no-such-video.mp4"
    with pytest.raises(SystemExit) as caught:
        main(["probe", str(missing)])
    assert caught.value.code == 1
    assert "does not exist" in capsys.readouterr().err


def test_usage_error_without_a_command():
    with pytest.raises(SystemExit) as caught:
        main([])
    assert caught.value.code == 2


def test_run_writes_contract(monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    use_placeholder_stages(monkeypatch)
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document())
    output = tmp_path / "analysis"
    with pytest.raises(SystemExit) as caught:
        main(
            [
                "run",
                "--video",
                str(video),
                "--config",
                str(REPO_ROOT / "configs" / "default.yaml"),
                "--output",
                str(output),
                "--start",
                "1.5",
                "--duration",
                "2",
            ]
        )
    assert caught.value.code == 0
    summary = capsys.readouterr().out
    assert "not_implemented" in summary
    assert str(output.resolve()) in summary
    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["window"]["start_sec"] == 1.5
    assert manifest["window"]["duration_sec"] == 2
    assert manifest["window"]["effective_duration_sec"] == 2
    assert manifest["runtime"]["device"] == "auto"
    assert manifest["runtime"]["fp16"] is True
    assert manifest["runtime"]["max_vram_gb"] == 8.0
    assert Path(manifest["config_path"]) == (REPO_ROOT / "configs" / "default.yaml").resolve()
    assert (output / "detections.jsonl").read_text(encoding="utf-8") == ""
    assert (output / "video_meta.json").is_file()
    assert (output / "players_summary.csv").read_text(encoding="utf-8").startswith("track_id,")


def test_run_requires_a_video(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit) as caught:
        main(
            [
                "run",
                "--config",
                str(REPO_ROOT / "configs" / "default.yaml"),
                "--output",
                str(tmp_path / "out"),
            ]
        )
    assert caught.value.code == 1
    assert "No input video" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_run_rejects_start_outside_the_video(monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document())
    output = tmp_path / "out"
    with pytest.raises(SystemExit) as caught:
        main(["run", "--video", str(video), "--output", str(output), "--start", "20"])
    assert caught.value.code == 1
    assert "outside" in capsys.readouterr().err
    assert not output.exists()


def test_run_cli_overrides_detection_settings(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document())
    seen: dict[str, object] = {}

    class _CaptureDetect:
        name = "detect"

        def is_enabled(self, config) -> bool:
            return True

        def run(self, context):
            from football_ai.pipeline import StageOutcome
            from football_ai.schemas import STATUS_SUCCEEDED

            seen["model"] = context.config.detection.model
            seen["stride"] = context.config.detection.frame_stride
            seen["max_frames"] = context.config.detection.max_frames
            seen["annotated"] = context.config.detection.save_annotated_video
            seen["track_annotated"] = context.config.tracking.save_annotated_video
            seen["jersey_annotated"] = context.config.jersey_ocr.save_annotated_video
            seen["calibration_annotated"] = context.config.calibration.save_annotated_video
            seen["metrics_annotated"] = context.config.metrics.save_annotated_video
            seen["device"] = context.config.runtime.device
            return StageOutcome(STATUS_SUCCEEDED, "captured overrides")

    from football_ai.pipeline import PlaceholderStage
    from football_ai.schemas import STAGE_NAMES

    monkeypatch.setattr(
        "football_ai.pipeline.default_stages",
        lambda: [_CaptureDetect()] + [PlaceholderStage(name) for name in STAGE_NAMES if name != "detect"],
    )
    output = tmp_path / "analysis"
    with pytest.raises(SystemExit) as caught:
        main(
            [
                "run",
                "--video",
                str(video),
                "--output",
                str(output),
                "--model",
                "yolo11n.pt",
                "--frame-stride",
                "4",
                "--max-frames",
                "3",
                "--save-annotated",
                "--device",
                "cpu",
            ]
        )
    assert caught.value.code == 0
    assert seen == {
        "model": "yolo11n.pt",
        "stride": 4,
        "max_frames": 3,
        "annotated": True,
        "track_annotated": True,
        "jersey_annotated": True,
        "calibration_annotated": True,
        "metrics_annotated": True,
        "device": "cpu",
    }
    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["runtime"]["device"] == "cpu"
    assert manifest["runtime"]["fp16"] is True
    assert manifest["stages"][0]["status"] == "succeeded"
    capsys.readouterr()


def test_run_id_is_stored_and_must_be_one_directory_name(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    use_placeholder_stages(monkeypatch)
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document())
    output = tmp_path / "custom-dir"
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
    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_id"] == "batch-2026"
    capsys.readouterr()

    rejected = tmp_path / "rejected"
    with pytest.raises(SystemExit) as caught:
        main(
            [
                "run",
                "--video",
                str(video),
                "--output",
                str(rejected),
                "--run-id",
                "a/b",
            ]
        )
    assert caught.value.code == 1
    assert "run_id" in capsys.readouterr().err
    assert not rejected.exists()


def test_run_refuses_to_reuse_a_directory(monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    use_placeholder_stages(monkeypatch)
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document())
    output = tmp_path / "out"
    args = ["run", "--video", str(video), "--output", str(output)]
    with pytest.raises(SystemExit) as caught:
        main(args)
    assert caught.value.code == 0
    capsys.readouterr()
    with pytest.raises(SystemExit) as caught:
        main(args)
    assert caught.value.code == 1
    assert "not empty" in capsys.readouterr().err
