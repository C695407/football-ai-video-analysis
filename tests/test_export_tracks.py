"""Standard tracking export. Fixtures stand in for a finished run directory."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest

from football_ai.cli import main
from football_ai.config import RunConfig, apply_cli_overrides
from football_ai.export.stage import (
    SAMPLING_METHOD,
    build_standard_tracks,
    read_standard_tracks_csv,
)
from football_ai.io import read_json, read_jsonl
from football_ai.pipeline import execute_run
from football_ai.schemas import STATUS_SKIPPED, STATUS_SUCCEEDED
from tests.conftest import ffprobe_document, install_ffprobe_json

_UNCHANGED = (
    "report.json",
    "report.html",
    "tracks.jsonl",
    "identities.json",
    "calibration.json",
    "quality_report.json",
    "quality_report.html",
    "players_summary.csv",
    "run_manifest.json",
    "video_meta.json",
)


def _dump(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_run(
    root: Path,
    *,
    tracks: list[dict[str, object]],
    identities: list[dict[str, object]],
    calibration: dict[str, object],
    video_fps: float,
    run_id: str = "fixture-run",
    frame_stride: int = 1,
    report_fps: float = 10.0,
    csv_text: str = "track_id,jersey_number,distance_m\n",
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    body = "" if not tracks else "\n".join(json.dumps(row, ensure_ascii=False) for row in tracks) + "\n"
    (root / "tracks.jsonl").write_text(body, encoding="utf-8")
    _dump(root / "identities.json", identities)
    _dump(root / "calibration.json", calibration)
    _dump(
        root / "video_meta.json",
        {"path": "input.mp4", "width": 1280, "height": 720, "fps": video_fps, "duration_sec": 12.0},
    )
    _dump(
        root / "run_manifest.json",
        {
            "run_id": run_id,
            "video_path": "input.mp4",
            "stages": [
                {
                    "name": "detect",
                    "status": "succeeded",
                    "metrics": {"frame_stride": frame_stride},
                }
            ],
        },
    )
    _dump(
        root / "report.json",
        {
            "run_id": run_id,
            "video": {"path": "input.mp4", "fps": report_fps},
            "players": [],
        },
    )
    (root / "report.html").write_text("<p>report-sentinel</p>\n", encoding="utf-8")
    (root / "quality_report.json").write_text('{"sentinel":"quality"}\n', encoding="utf-8")
    (root / "quality_report.html").write_text("<p>quality-sentinel</p>\n", encoding="utf-8")
    (root / "players_summary.csv").write_text(csv_text, encoding="utf-8")


def _box(
    class_name: str,
    track_id: int,
    entity_id: int,
    x_m: object,
    y_m: object,
    *,
    confidence: float,
    player_key: str | None = None,
    include_player_key: bool = True,
) -> dict[str, object]:
    box: dict[str, object] = {
        "track_id": track_id,
        "entity_id": entity_id,
        "class_name": class_name,
        "bbox_xyxy": [0, 0, 10, 30],
        "confidence": confidence,
        "pitch_x_m": x_m,
        "pitch_y_m": y_m,
    }
    if include_player_key:
        box["player_key"] = player_key
        box["jersey_number"] = None
    return box


def _frame(
    index: int,
    timestamp: float,
    tracks: list[dict[str, object]],
    *,
    shot_id: int = 0,
) -> dict[str, object]:
    return {
        "frame_idx": index,
        "timestamp_sec": timestamp,
        "shot_id": shot_id,
        "tracks": tracks,
    }


def _fifteen_hertz_tracks() -> list[dict[str, object]]:
    """30 fps source, every second frame: six real analysis times at 15 Hz."""

    player = lambda x_m, y_m: _box("player", 4, 33, x_m, y_m, confidence=0.55, player_key="E33")
    frames = [
        _frame(0, 0 / 30, [player(None, None)]),
        _frame(2, 2 / 30, [player(10.0, None)]),
        _frame(
            4,
            4 / 30,
            [
                player(52.5, 34.0),
                _box("ball", 7, 70, 10.0, 80.0, confidence=0.33, include_player_key=False),
                _box("ball", 8, 71, 20.0, 12.0, confidence=0.31, include_player_key=False),
            ],
        ),
        _frame(6, 6 / 30, [player(52.5, 10.0)]),
        _frame(8, 8 / 30, [_box("ball", 9, 90, 0.0, 34.0, confidence=0.4, include_player_key=False)], shot_id=1),
        _frame(10, 10 / 30, []),
    ]
    return frames


def _identity(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "player_key": "E33",
        "team_id": 0,
        "jersey_number": 4,
        "jersey_confidence": 0.8,
        "jersey_votes": 3,
        "entity_ids": [33],
        "track_ids": [4],
    }
    row.update(overrides)
    return row


def _pitch(length: float | None = 105.0, width: float | None = 68.0) -> dict[str, object]:
    return {"pitch_length_m": length, "pitch_width_m": width, "shots": []}


def _write_fifteen(root: Path) -> list[dict[str, object]]:
    tracks = _fifteen_hertz_tracks()
    _write_run(
        root,
        tracks=tracks,
        identities=[_identity()],
        calibration=_pitch(),
        video_fps=30.0,
        frame_stride=1,
        report_fps=10.0,
    )
    return tracks


def _objects(frames: list[dict[str, object]]) -> list[dict[str, object]]:
    found: list[dict[str, object]] = []
    for frame in frames:
        found.extend(frame["objects"])  # type: ignore[arg-type]
    return found


def test_export_keeps_real_timestamps_and_converts_known_points(tmp_path: Path):
    root = tmp_path / "fifteen"
    source = _write_fifteen(root)
    frames, meta = build_standard_tracks(root)
    stored_source = read_jsonl(root / "tracks.jsonl")

    assert meta["sampling_method"] == SAMPLING_METHOD
    assert meta["sampling_rate"] == 15
    assert meta["analysis_rate"] == 15
    assert meta["video_fps"] == 30.0
    assert meta["observed_frame_step"] == 2
    assert meta["claimed_complete_10fps_sample"] is False
    assert meta["fills_missing_time_slots"] is False
    assert meta["nominal_rate_from_video_fps_and_frame_step"] == 15
    assert "frame_stride" in meta["sampling_rate_source"]
    assert meta["coordinate_system"]["y_axis_flipped"] is False
    assert meta["coordinate_system"]["conversion_formula"] == (
        "x = pitch_x_m - pitch_length_m/2; y = pitch_y_m - pitch_width_m/2"
    )
    assert meta["coordinate_system"]["applied_formula"] == "x = pitch_x_m - 52.5; y = pitch_y_m - 34"
    assert meta["coordinate_system"]["clips_out_of_bounds"] is False
    assert meta["confidence_fields"]["confidence"] == "detection confidence copied from tracks[].confidence"

    assert len(frames) == len(source) == 6
    assert [frame["timestamp"] for frame in frames] == [row["timestamp_sec"] for row in stored_source]
    assert all(abs(float(frame["timestamp"]) - 0.1) > 1e-9 for frame in frames)
    assert frames[5]["objects"] == []
    assert frames[4]["shot_id"] == 1

    players = [obj for obj in _objects(frames) if obj["class_name"] == "player"]
    balls = [obj for obj in _objects(frames) if obj["class_name"] == "ball"]
    assert len(players) == 4
    assert len(balls) == 3
    assert [obj["track_id"] for obj in balls] == [7, 8, 9]

    leading, one_sided, center, y_flip = players
    for player in players:
        assert player["player_id"] is None
        assert player["player_key"] == "E33"
        assert player["entity_id"] == 33
        assert player["track_id"] == 4
        assert player["jersey_number"] == 4
        assert player["jersey_confidence"] == 0.8
        assert player["detection_confidence"] == 0.55
        assert player["confidence"] == 0.55
        assert player["is_detected"] is True
        assert player["source"] == "detected"
    assert leading["x"] is None and leading["y"] is None
    assert one_sided["x"] is None and one_sided["y"] is None
    assert center["x"] == 0.0 and center["y"] == 0.0
    assert y_flip["x"] == 0.0 and y_flip["y"] == -24.0

    wide, other, goal_line = balls
    for ball in balls:
        assert ball["player_id"] is None
        assert ball["player_key"] is None
        assert ball["jersey_number"] is None
        assert ball["jersey_confidence"] is None
        assert ball["is_detected"] is True
        assert ball["source"] == "detected"
    assert wide["x"] == -42.5 and wide["y"] == 46.0
    assert wide["y"] > (68.0 / 2.0)
    assert other["track_id"] == 8 and other["player_id"] is None
    assert goal_line["x"] == -52.5 and goal_line["y"] == 0.0
    assert {ball["track_id"] for ball in balls} == {7, 8, 9}


def test_null_coordinates_stay_null_and_still_count_as_detections(tmp_path: Path):
    tracks = []
    confidences = (0.42, 0.77, 0.42, 0.77, 0.42)
    for index, confidence in enumerate(confidences):
        tracks.append(
            _frame(
                index * 2,
                (index * 2) / 30,
                [
                    _box(
                        "player",
                        4,
                        33,
                        None,
                        None,
                        confidence=confidence,
                        player_key="E33",
                    ),
                    _box("ball", 11, 80, None, None, confidence=0.2, include_player_key=False),
                ],
            )
        )
    root = tmp_path / "invalid-calibration"
    _write_run(
        root,
        tracks=tracks,
        identities=[
            _identity(jersey_number=None, jersey_confidence=None, jersey_votes=0),
        ],
        calibration=_pitch(),
        video_fps=30.0,
        csv_text="track_id,jersey_number,distance_m,max_speed_mps\n4,0,0,0\n",
    )
    frames, meta = build_standard_tracks(root)
    assert meta["sampling_rate"] == 15
    assert meta["sampling_method"] == "actual_frames_only"
    assert len(frames) == 5
    objects = _objects(frames)
    assert len(objects) == 10
    for obj in objects:
        assert obj["x"] is None
        assert obj["y"] is None
        assert obj["is_detected"] is True
        assert obj["source"] == "detected"
        assert obj["player_id"] is None
        assert obj["jersey_number"] is None
        assert obj["jersey_confidence"] is None
    players = [obj for obj in objects if obj["class_name"] == "player"]
    balls = [obj for obj in objects if obj["class_name"] == "ball"]
    assert [player["detection_confidence"] for player in players] == list(confidences)
    assert [player["confidence"] for player in players] == list(confidences)
    assert all(player["player_key"] == "E33" for player in players)
    assert all(ball["player_key"] is None for ball in balls)
    assert all(ball["detection_confidence"] == 0.2 for ball in balls)

    raw_rows = list(csv.DictReader((root / "players_summary.csv").open(encoding="utf-8")))
    assert raw_rows[0]["jersey_number"] == "0"
    parsed = read_standard_tracks_csv(
        _write_and_return_csv(root, frames, meta)
    )
    assert all(row["jersey_number"] is None for row in parsed)
    assert all(row["jersey_confidence"] is None for row in parsed)
    assert all(row["x"] is None and row["y"] is None for row in parsed)
    assert all(row["player_id"] is None for row in parsed)


def _write_and_return_csv(root: Path, frames: list[dict[str, object]], meta: dict[str, object]) -> Path:
    from football_ai.export.stage import write_standard_tracks

    _jsonl, _meta, csv_path = write_standard_tracks(root, frames, meta)
    return csv_path


def test_csv_empty_cells_are_not_zero_and_real_zero_coordinates_remain(tmp_path: Path):
    root = tmp_path / "csv"
    _write_fifteen(root)
    frames, meta = build_standard_tracks(root)
    from football_ai.export.stage import write_standard_tracks

    _jsonl, _meta, csv_path = write_standard_tracks(root, frames, meta)
    with csv_path.open(encoding="utf-8", newline="") as handle:
        raw = list(csv.DictReader(handle))
    parsed = read_standard_tracks_csv(csv_path)

    assert len(raw) == len(parsed) == 7
    leading = raw[0]
    assert leading["player_id"] == ""
    assert leading["player_key"] == "E33"
    assert leading["x"] == ""
    assert leading["y"] == ""
    assert leading["jersey_confidence"] != "0"
    assert leading["jersey_confidence"] == "" or leading["class_name"] == "player"
    player_raw = [row for row in raw if row["class_name"] == "player"]
    assert player_raw[0]["jersey_number"] == "4"
    assert player_raw[0]["jersey_confidence"] == "0.8"
    assert player_raw[0]["detection_confidence"] == "0.55"
    assert player_raw[0]["confidence"] == "0.55"
    assert player_raw[0]["x"] == ""
    assert player_raw[0]["y"] == ""
    assert player_raw[1]["x"] == ""
    assert player_raw[1]["y"] == ""
    assert parsed[0]["x"] is None
    assert parsed[0]["y"] is None
    assert parsed[0]["player_id"] is None
    assert parsed[0]["jersey_confidence"] == 0.8
    center = next(row for row in parsed if row["frame_idx"] == 4 and row["class_name"] == "player")
    assert center["x"] == 0.0
    assert center["y"] == 0.0
    assert center["x"] is not None
    goal_line = next(row for row in parsed if row["track_id"] == 9)
    assert goal_line["x"] == -52.5
    assert goal_line["y"] == 0.0
    assert goal_line["player_key"] is None
    assert goal_line["jersey_number"] is None
    wide = next(row for row in parsed if row["track_id"] == 7)
    assert wide["y"] == 46.0


def test_match_id_comes_only_from_the_caller(tmp_path: Path):
    root = tmp_path / "ids"
    _write_fifteen(root)
    frames, meta = build_standard_tracks(root)
    assert meta["match_id"] is None
    assert meta["match_id_source"] == "not_provided"
    assert meta["match_id_from_video_filename"] is False
    assert meta["run_id"] == "fixture-run"
    assert all(frame["match_id"] is None for frame in frames)
    assert all(frame["run_id"] == "fixture-run" for frame in frames)
    assert meta["video_fps"] == 30.0
    assert "input" not in {frame["match_id"] for frame in frames}

    named, named_meta = build_standard_tracks(root, match_id="fixture-match", match_id_source="cli")
    assert named_meta["match_id"] == "fixture-match"
    assert named_meta["match_id_source"] == "cli"
    assert all(frame["match_id"] == "fixture-match" for frame in named)
    assert all(frame["run_id"] == "fixture-run" for frame in named)


def test_pitch_size_comes_from_calibration_and_null_size_does_not_invent_a_center(tmp_path: Path):
    custom = tmp_path / "custom-pitch"
    _write_run(
        custom,
        tracks=[
            _frame(
                0,
                0.0,
                [
                    _box("player", 1, 1, 50.0, 32.0, confidence=0.5, player_key="E1"),
                    _box("player", 2, 2, 10.0, 70.0, confidence=0.5, player_key="E2"),
                ],
            )
        ],
        identities=[],
        calibration=_pitch(100.0, 64.0),
        video_fps=25.0,
    )
    frames, meta = build_standard_tracks(custom)
    assert meta["coordinate_system"]["pitch_length_m"] == 100.0
    assert meta["coordinate_system"]["pitch_width_m"] == 64.0
    assert meta["coordinate_system"]["center_m"] == [50.0, 32.0]
    assert meta["coordinate_system"]["applied_formula"] == "x = pitch_x_m - 50; y = pitch_y_m - 32"
    center, outside = frames[0]["objects"]
    assert center["x"] == 0.0 and center["y"] == 0.0
    assert outside["x"] == -40.0 and outside["y"] == 38.0
    assert outside["player_id"] is None

    missing = tmp_path / "missing-pitch"
    _write_run(
        missing,
        tracks=[_frame(0, 0.0, [_box("player", 1, 1, 10.0, 10.0, confidence=0.5, player_key="E1")])],
        identities=[],
        calibration=_pitch(None, None),
        video_fps=25.0,
    )
    frames, meta = build_standard_tracks(missing)
    assert meta["coordinate_system"]["conversion_applied"] is False
    assert meta["coordinate_system"]["center_m"] is None
    assert frames[0]["objects"][0]["x"] is None
    assert frames[0]["objects"][0]["y"] is None
    assert frames[0]["objects"][0]["is_detected"] is True


def test_other_actual_rates_are_recorded_without_filling_a_ten_hertz_grid(tmp_path: Path):
    twenty_five = tmp_path / "twenty-five"
    _write_run(
        twenty_five,
        tracks=[
            _frame(index, index * 0.04, [_box("player", 1, 1, 1.0, 1.0, confidence=0.5, player_key="E1")])
            for index in range(4)
        ],
        identities=[],
        calibration=_pitch(),
        video_fps=25.0,
    )
    frames, meta = build_standard_tracks(twenty_five)
    assert meta["sampling_rate"] == 25
    assert meta["sampling_method"] == "actual_frames_only"
    assert meta["observed_frame_step"] == 1
    assert len(frames) == 4
    assert meta["claimed_complete_10fps_sample"] is False

    ten = tmp_path / "ten"
    _write_run(
        ten,
        tracks=[
            _frame(index, index * 0.1, [_box("ball", index, index, None, None, confidence=0.4, include_player_key=False)])
            for index in range(3)
        ],
        identities=[],
        calibration=_pitch(),
        video_fps=10.0,
    )
    frames, meta = build_standard_tracks(ten)
    assert meta["sampling_rate"] == 10
    assert meta["sampling_method"] == "actual_frames_only"
    assert meta["claimed_complete_10fps_sample"] is False
    assert len(frames) == 3
    assert [frame["timestamp"] for frame in frames] == [0.0, 0.1, 0.2]
    assert all(len(frame["objects"]) == 1 for frame in frames)
    assert all(frame["objects"][0]["player_key"] is None for frame in frames)
    assert all(frame["objects"][0]["x"] is None for frame in frames)


def test_export_command_writes_files_and_leaves_existing_artifacts_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    root = tmp_path / "cli-run"
    _write_fifteen(root)
    before = {path.name: path.read_bytes() for path in root.iterdir() if path.is_file()}

    with pytest.raises(SystemExit) as caught:
        main(["export-tracks", "--run-dir", str(root)])
    assert caught.value.code == 0
    summary = capsys.readouterr().out
    assert "match_id: null" in summary
    assert "sampling_rate: 15" in summary
    assert "sampling_method: actual_frames_only" in summary
    assert "not a 10 FPS resample" in summary

    names = {path.name for path in root.iterdir() if path.is_file()}
    assert names - set(before) == {
        "standard_tracks.jsonl",
        "standard_tracks_meta.json",
        "standard_tracks.csv",
    }
    for name, original in before.items():
        assert (root / name).read_bytes() == original

    stored = read_jsonl(root / "standard_tracks.jsonl")
    meta = read_json(root / "standard_tracks_meta.json")
    assert meta["run_id"] == "fixture-run"
    assert meta["match_id"] is None
    assert meta["sampling_rate"] == 15
    assert meta["sampling_method"] == "actual_frames_only"
    assert all(frame["run_id"] == "fixture-run" for frame in stored)
    assert all(frame["match_id"] is None for frame in stored)
    assert stored[0]["objects"][0]["player_id"] is None
    assert stored[0]["objects"][0]["is_detected"] is True
    assert stored[0]["objects"][0]["x"] is None

    with pytest.raises(SystemExit) as named:
        main(["export-tracks", "--run-dir", str(root), "--match-id", "fixture-match"])
    assert named.value.code == 0
    capsys.readouterr()
    for name, original in before.items():
        assert (root / name).read_bytes() == original
    meta = read_json(root / "standard_tracks_meta.json")
    stored = read_jsonl(root / "standard_tracks.jsonl")
    assert meta["match_id"] == "fixture-match"
    assert meta["match_id_source"] == "cli"
    assert all(frame["match_id"] == "fixture-match" for frame in stored)
    parsed = read_standard_tracks_csv(root / "standard_tracks.csv")
    assert parsed[0]["match_id"] == "fixture-match"
    assert parsed[0]["player_id"] is None
    assert parsed[0]["x"] is None

    with pytest.raises(SystemExit) as missing:
        main(["export-tracks", "--run-dir", str(tmp_path / "missing-run")])
    assert missing.value.code == 1

    with pytest.raises(SystemExit) as blank:
        main(["export-tracks", "--run-dir", str(root), "--match-id", " "])
    assert blank.value.code == 1


def test_export_stage_can_be_skipped(monkeypatch, tmp_path: Path):
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document())
    config = apply_cli_overrides(RunConfig(), video_path=str(video))
    config = replace(config, stages=replace(config.stages, detect=False, export_tracks=False))
    run_dir = tmp_path / "run"
    manifest = execute_run(config, run_dir=run_dir, run_id="skip-export")
    export_stage = manifest.stages[7]
    assert export_stage.name == "export_tracks"
    assert export_stage.status == STATUS_SKIPPED
    assert manifest.stages[6].name == "quality"
    assert manifest.stages[6].status == STATUS_SUCCEEDED
    assert (run_dir / "quality_report.json").is_file()
    assert (run_dir / "report.json").is_file()
    assert not (run_dir / "standard_tracks.jsonl").exists()
    assert not (run_dir / "standard_tracks_meta.json").exists()
    assert not (run_dir / "standard_tracks.csv").exists()
