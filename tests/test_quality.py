"""Per-match quality report. Fixtures stand in for a finished run directory."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from football_ai.cli import main
from football_ai.config import RunConfig, apply_cli_overrides
from football_ai.pipeline import execute_run
from football_ai.quality.stage import build_quality_report
from football_ai.schemas import STATUS_SKIPPED, STATUS_SUCCEEDED
from tests.conftest import ffprobe_document, install_ffprobe_json

_CAUTION = (
    "max_speed_mps is shown but is not a confident match fact: "
    "the supporting path lasts 0.200 s, shorter than sprint_min_duration_sec (1 s); "
    "the supporting path has 2 calibrated samples, fewer than min_speed_samples (4). "
    "The value was not changed."
)


def _player(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "track_id": 1,
        "player_key": "E1",
        "entity_ids": [1],
        "track_ids": [1],
        "team": None,
        "jersey_number": None,
        "frames_seen": 1,
        "calibrated_frames": 0,
        "calibration_coverage": 0.0,
        "distance_m": None,
        "max_speed_mps": None,
        "sprint_count": None,
        "sprint_distance_m": None,
        "sprint_duration_sec": None,
        "supporting_samples": None,
        "supporting_duration_sec": None,
        "speed_caution": None,
        "heatmap": None,
    }
    row.update(overrides)
    return row


def _report(
    players: list[dict[str, object]],
    calibration: dict[str, int],
    *,
    run_id: str = "fixture-run",
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "run_id": run_id,
        "distance_unit": "m",
        "speed_unit": "m/s",
        "video": {
            "path": "broadcast.mp4",
            "width": 1280,
            "height": 720,
            "fps": 25.0,
            "duration_sec": 12.0,
        },
        "window": {
            "start_sec": 0.0,
            "duration_sec": 4.0,
            "effective_start_sec": 0.0,
            "effective_duration_sec": 4.0,
        },
        "pitch_length_m": 105.0,
        "pitch_width_m": 68.0,
        "speed_caution_rule": {
            "min_path_duration_sec": 1.0,
            "min_samples": 4,
            "rewrites_speed": False,
        },
        "calibration": calibration,
        "players": players,
        "notes": ["Distance stays null without a calibrated path."],
    }


def _write_run(
    root: Path,
    *,
    report: dict[str, object],
    calibration: dict[str, object],
    tracks: list[dict[str, object]],
    identities: list[dict[str, object]],
    backend: str,
    csv_text: str = "track_id,distance_m,max_speed_mps\n",
) -> None:
    root.mkdir(parents=True, exist_ok=True)

    def dump(name: str, payload: object) -> None:
        (root / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    dump("report.json", report)
    dump("calibration.json", calibration)
    dump("identities.json", identities)
    dump(
        "metrics_summary.json",
        {
            "schema_version": 1,
            "distance_unit": "m",
            "speed_unit": "m/s",
            "player_count": 0,
            "players": [],
            "notes": ["The quality report does not read this player table."],
        },
    )
    dump(
        "run_manifest.json",
        {
            "run_id": report["run_id"],
            "stages": [
                {
                    "name": "jersey_ocr",
                    "status": "succeeded",
                    "metrics": {"backend_used": backend},
                }
            ],
        },
    )
    dump(
        "video_meta.json",
        {"path": "broadcast.mp4", "width": 1280, "height": 720, "fps": 25.0, "duration_sec": 12.0},
    )
    body = "" if not tracks else "\n".join(json.dumps(row, ensure_ascii=False) for row in tracks) + "\n"
    (root / "tracks.jsonl").write_text(body, encoding="utf-8")
    (root / "players_summary.csv").write_text(csv_text, encoding="utf-8")


def _box(
    class_name: str,
    track_id: int,
    entity_id: int,
    x_m: object,
    y_m: object,
    *,
    player_key: str | None = None,
    team_id: int | None = None,
) -> dict[str, object]:
    box: dict[str, object] = {
        "track_id": track_id,
        "entity_id": entity_id,
        "class_name": class_name,
        "team_id": team_id,
        "bbox_xyxy": [0, 0, 10, 30],
        "confidence": 0.9,
        "pitch_x_m": x_m,
        "pitch_y_m": y_m,
    }
    if player_key is not None:
        box["player_key"] = player_key
    return box


def _frame(index: int, tracks: list[dict[str, object]], *, shot_id: int = 0) -> dict[str, object]:
    return _at(index, float(index), tracks, shot_id=shot_id)


def _at(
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


def test_valid_shot_keeps_a_leading_uncalibrated_span(tmp_path: Path):
    tracks = []
    for index in range(10):
        coords = (None, None) if index < 8 else (12.0, 20.0)
        tracks.append(
            _frame(
                index,
                [_box("player", 4, 4, coords[0], coords[1], player_key="T0-#4", team_id=0)],
            )
        )
    root = tmp_path / "partial"
    _write_run(
        root,
        report=_report(
            [
                _player(
                    track_id=4,
                    player_key="T0-#4",
                    entity_ids=[4],
                    track_ids=[4],
                    frames_seen=10,
                    calibrated_frames=2,
                    calibration_coverage=0.2,
                    distance_m=6.0,
                )
            ],
            {
                "shots_evaluated": 1,
                "shots_calibrated": 1,
                "shots_left_null": 0,
                "points_calibrated": 2,
                "points_left_null": 8,
            },
        ),
        calibration={
            "pitch_length_m": 105.0,
            "pitch_width_m": 68.0,
            "shots": [
                {
                    "shot_id": 0,
                    "valid": True,
                    "quality": 0.8,
                    "reason": "ok",
                    "frames_evaluated": 10,
                    "frames_valid": 2,
                    "valid_frame_idxs": [8, 9],
                }
            ],
        },
        tracks=tracks,
        identities=[
            {
                "player_key": "T0-#4",
                "team_id": 0,
                "jersey_number": 4,
                "jersey_confidence": 0.8,
                "jersey_votes": 3,
                "entity_ids": [4],
                "track_ids": [4],
            }
        ],
        backend="rapidocr",
    )
    payload = build_quality_report(root)
    validity = payload["overview"]["calibration_validity"]
    assert validity["shot"] == {"numerator": 1, "denominator": 1, "ratio": 1.0}
    assert validity["frame"]["numerator"] == 2
    assert validity["frame"]["denominator"] == 10
    assert validity["frame"]["ratio"] == pytest.approx(0.2)
    assert validity["point"] == {"numerator": 2, "denominator": 10, "ratio": 0.2}
    shot = payload["shots"][0]
    assert shot["valid"] is True
    assert shot["spans"][0]["kind"] == "without_meter_coordinates"
    assert shot["spans"][0]["frame_start"] == 0
    assert shot["spans"][0]["frame_end"] == 7
    assert shot["spans"][0]["start_timestamp_sec"] == 0.0
    assert shot["spans"][0]["end_timestamp_sec"] == 7.0
    assert shot["spans"][1]["kind"] == "with_meter_coordinates"
    assert shot["spans"][1]["frame_start"] == 8
    assert payload["players"][0]["team_id"] == 0
    assert payload["players"][0]["no_coordinates"] is False
    assert "52.5" in payload["coordinate_system"]["note"]
    assert "SkillCorner" in payload["coordinate_system"]["note"]
    assert payload["coordinate_system"]["converts_coordinates"] is False


def test_invalid_shot_keeps_null_speed_and_zero_coverage(tmp_path: Path):
    tracks = [
        _frame(index, [_box("player", 2, 2, None, None, player_key="E2", team_id=0)])
        for index in range(5)
    ]
    root = tmp_path / "invalid"
    _write_run(
        root,
        report=_report(
            [
                _player(
                    track_id=2,
                    player_key="E2",
                    entity_ids=[2],
                    track_ids=[2],
                    frames_seen=5,
                    calibrated_frames=0,
                    calibration_coverage=0.0,
                )
            ],
            {
                "shots_evaluated": 1,
                "shots_calibrated": 0,
                "shots_left_null": 1,
                "points_calibrated": 0,
                "points_left_null": 5,
            },
        ),
        calibration={
            "pitch_length_m": 105.0,
            "pitch_width_m": 68.0,
            "shots": [
                {
                    "shot_id": 0,
                    "valid": False,
                    "quality": None,
                    "reason": "no_lines",
                    "frames_evaluated": 5,
                    "frames_valid": 0,
                    "valid_frame_idxs": [],
                }
            ],
        },
        tracks=tracks,
        identities=[
            {
                "player_key": "E2",
                "team_id": 0,
                "jersey_number": None,
                "jersey_confidence": None,
                "jersey_votes": 0,
                "entity_ids": [2],
                "track_ids": [2],
            }
        ],
        backend="noop",
        csv_text="track_id,distance_m,max_speed_mps\n2,0,0\n",
    )
    payload = build_quality_report(root)
    player = payload["players"][0]
    validity = payload["overview"]["calibration_validity"]
    assert validity["shot"]["ratio"] == 0.0
    assert validity["frame"]["ratio"] == 0.0
    assert validity["point"]["ratio"] == 0.0
    assert player["calibration_coverage"] == 0.0
    assert player["distance_m"] is None
    assert player["max_speed_mps"] is None
    assert player["sprint_count"] is None
    assert player["sprint_distance_m"] is None
    assert player["sprint_duration_sec"] is None
    assert player["no_coordinates"] is True
    assert player["short_supporting_path"] is False
    assert player["team_id"] == 0
    assert player["jersey_confidence"] is None
    assert player["jersey_votes"] == 0
    assert player["jersey_status"] == "unknown"
    assert payload["overview"]["jersey"]["backend_used"] == "noop"
    assert payload["overview"]["jersey"]["label"] == "recognition not run / confidence unknown"
    assert payload["overview"]["jersey"]["average_confidence"] is None
    assert payload["overview"]["jersey"]["acceptance"]["ratio"] is None
    assert payload["overview"]["jersey"]["acceptance"]["numerator"] is None
    assert [item["type"] for item in payload["warnings"]].count("speed_caution") == 0
    assert any(item["type"] == "calibration_invalid" for item in payload["warnings"])
    html = _render(root, payload)
    assert "号码识别未运行" in html
    assert "置信度未知" in html
    assert "不合成一个总分" in html


def test_zero_denominators_stay_null(tmp_path: Path):
    root = tmp_path / "empty"
    _write_run(
        root,
        report=_report(
            [],
            {
                "shots_evaluated": 0,
                "shots_calibrated": 0,
                "shots_left_null": 0,
                "points_calibrated": 0,
                "points_left_null": 0,
            },
        ),
        calibration={"pitch_length_m": 105.0, "pitch_width_m": 68.0, "shots": []},
        tracks=[],
        identities=[],
        backend="rapidocr",
    )
    payload = build_quality_report(root)
    overview = payload["overview"]
    for name in ("shot", "frame", "point"):
        assert overview["calibration_validity"][name]["denominator"] == 0
        assert overview["calibration_validity"][name]["ratio"] is None
    for name in ("overall", "players", "ball"):
        assert overview["coordinate_coverage"][name]["ratio"] is None
    for name in ("point", "frame", "player"):
        assert overview["no_coordinates"][name]["ratio"] is None
    assert overview["speed_caution"]["ratio"] is None
    assert overview["short_track"]["short_supporting_path"]["ratio"] is None
    assert overview["short_track"]["short_visible_track"]["ratio"] is None
    assert overview["jersey"]["average_confidence"] is None
    assert overview["jersey"]["label"] == "recognition not run / confidence unknown"
    assert "quality_score" not in payload
    html = _render(root, payload)
    assert "镜头" in html
    assert "帧" in html
    assert "点" in html
    assert "综合评分" not in html


def test_short_track_is_separate_from_missing_coordinates_and_speed_is_copied(tmp_path: Path):
    tracks = [
        _at(
            0,
            0.0,
            [
                _box("player", 1, 1, None, None, player_key="E1"),
                _box("player", 9, 9, 1.0, 2.0, player_key="T0-#9", team_id=0),
            ],
        ),
        _at(
            1,
            0.2,
            [
                _box("player", 1, 1, None, None, player_key="E1"),
                _box("player", 9, 9, 3.0, 2.0, player_key="T0-#9", team_id=0),
            ],
        ),
    ]
    root = tmp_path / "mixed"
    report = _report(
        [
            _player(
                track_id=1,
                player_key="E1",
                entity_ids=[1],
                track_ids=[1],
                frames_seen=2,
                calibrated_frames=0,
                calibration_coverage=0.0,
            ),
            _player(
                track_id=9,
                player_key="T0-#9",
                entity_ids=[9],
                track_ids=[9],
                frames_seen=2,
                calibrated_frames=2,
                calibration_coverage=1.0,
                distance_m=12.5,
                max_speed_mps=18.5,
                sprint_count=0,
                sprint_distance_m=0.0,
                sprint_duration_sec=0.0,
                supporting_samples=2,
                supporting_duration_sec=0.2,
                speed_caution=_CAUTION,
            ),
        ],
        {
            "shots_evaluated": 1,
            "shots_calibrated": 1,
            "shots_left_null": 0,
            "points_calibrated": 2,
            "points_left_null": 2,
        },
    )
    _write_run(
        root,
        report=report,
        calibration={
            "shots": [
                {
                    "shot_id": 0,
                    "valid": True,
                    "quality": 0.9,
                    "reason": "ok",
                    "frames_evaluated": 2,
                    "frames_valid": 2,
                    "valid_frame_idxs": [0, 1],
                }
            ]
        },
        tracks=tracks,
        identities=[
            {
                "player_key": "E1",
                "team_id": None,
                "jersey_number": None,
                "jersey_confidence": None,
                "jersey_votes": 0,
                "entity_ids": [1],
                "track_ids": [1],
            },
            {
                "player_key": "T0-#9",
                "team_id": 0,
                "jersey_number": 9,
                "jersey_confidence": 0.91,
                "jersey_votes": 4,
                "entity_ids": [9],
                "track_ids": [9],
            },
        ],
        backend="rapidocr",
        csv_text="track_id,distance_m,max_speed_mps\n1,0,0\n9,1,1\n",
    )
    before = (root / "report.json").read_bytes()
    payload = build_quality_report(root)
    assert (root / "report.json").read_bytes() == before
    missing, measured = payload["players"]
    assert missing["distance_m"] is None
    assert missing["max_speed_mps"] is None
    assert missing["sprint_count"] is None
    assert missing["no_coordinates"] is True
    assert missing["short_supporting_path"] is False
    assert missing["short_visible_track"] is None
    assert measured["max_speed_mps"] == 18.5
    assert measured["distance_m"] == 12.5
    assert measured["sprint_count"] == 0
    assert measured["sprint_distance_m"] == 0.0
    assert measured["sprint_duration_sec"] == 0.0
    assert measured["no_coordinates"] is False
    assert measured["short_supporting_path"] is True
    assert measured["short_visible_track"] is None
    assert measured["team_id"] == 0
    assert measured["jersey_confidence"] == pytest.approx(0.91)
    caution = next(item for item in payload["warnings"] if item["type"] == "speed_caution")
    assert caution["text"] == _CAUTION
    assert caution["max_speed_mps"] == 18.5
    assert caution["time_range"] is None
    assert caution["supporting_duration_sec"] == pytest.approx(0.2)
    short = [
        item
        for item in payload["warnings"]
        if item["type"] == "short_supporting_path"
    ]
    assert [item["player_key"] for item in short] == ["T0-#9"]
    assert payload["overview"]["jersey"]["average_confidence"] == pytest.approx(0.91)
    assert payload["overview"]["jersey"]["status"] == "measured"

    visible = build_quality_report(root, short_visible_track_sec=1.0)
    flagged = {player["player_key"]: player["short_visible_track"] for player in visible["players"]}
    assert flagged["E1"] is False
    assert flagged["T0-#9"] is True
    visible_warnings = [
        item["player_key"]
        for item in visible["warnings"]
        if item["type"] == "short_visible_track"
    ]
    assert visible_warnings == ["T0-#9"]


def test_blank_coordinates_are_not_zero_and_ball_follows_project_ball(tmp_path: Path):
    tracks = [
        _frame(
            0,
            [
                _box("goalkeeper", 2, 2, 1.0, 2.0, player_key="E2"),
                _box("referee", 9, 9, 50.0, 34.0),
                _box("player", 3, 3, "", "", player_key="E3"),
                _box("player", 4, 4, None, None, player_key="E4"),
                _box("ball", 7, 7, None, None),
            ],
        )
    ]
    root = tmp_path / "boxes"
    _write_run(
        root,
        report=_report(
            [
                _player(
                    track_id=2,
                    player_key="E2",
                    entity_ids=[2],
                    track_ids=[2],
                    frames_seen=1,
                    calibrated_frames=1,
                    calibration_coverage=1.0,
                    distance_m=1.0,
                    max_speed_mps=None,
                ),
                _player(track_id=3, player_key="E3", entity_ids=[3], track_ids=[3], frames_seen=1),
                _player(track_id=4, player_key="E4", entity_ids=[4], track_ids=[4], frames_seen=1),
            ],
            {
                "shots_evaluated": 1,
                "shots_calibrated": 1,
                "shots_left_null": 0,
                "points_calibrated": 1,
                "points_left_null": 3,
            },
        ),
        calibration={"shots": [{"shot_id": 0, "valid": True, "quality": 0.7, "reason": "ok", "frames_evaluated": 1, "frames_valid": 1, "valid_frame_idxs": [0]}]},
        tracks=tracks,
        identities=[],
        backend="rapidocr",
    )
    included = build_quality_report(root, project_ball=True)
    coverage = included["overview"]["coordinate_coverage"]
    assert coverage["players"] == {"numerator": 1, "denominator": 3, "ratio": pytest.approx(1 / 3, abs=1e-6)}
    assert coverage["ball"] == {"numerator": 0, "denominator": 1, "ratio": 0.0}
    assert coverage["overall"]["denominator"] == 4
    assert included["balls"][0]["class_name"] == "ball"
    assert included["balls"][0]["player_key"] is None
    assert included["balls"][0]["no_coordinates"] is True
    assert included["balls"][0]["distance_m"] is None
    excluded = build_quality_report(root, project_ball=False)
    assert excluded["overview"]["coordinate_coverage"]["ball"]["denominator"] == 0
    assert excluded["overview"]["coordinate_coverage"]["ball"]["ratio"] is None
    assert excluded["overview"]["coordinate_coverage"]["overall"]["denominator"] == 3


def test_quality_command_writes_both_files_without_editing_report(tmp_path: Path):
    root = tmp_path / "cli-run"
    _write_run(
        root,
        report=_report(
            [
                _player(
                    track_id=9,
                    player_key="T0-#9",
                    entity_ids=[9],
                    track_ids=[9],
                    frames_seen=2,
                    calibrated_frames=2,
                    calibration_coverage=1.0,
                    distance_m=12.5,
                    max_speed_mps=18.5,
                    sprint_count=0,
                    sprint_distance_m=0.0,
                    sprint_duration_sec=0.0,
                    supporting_samples=2,
                    supporting_duration_sec=0.2,
                    speed_caution=_CAUTION,
                )
            ],
            {
                "shots_evaluated": 1,
                "shots_calibrated": 1,
                "shots_left_null": 0,
                "points_calibrated": 2,
                "points_left_null": 0,
            },
        ),
        calibration={
            "shots": [
                {
                    "shot_id": 0,
                    "valid": True,
                    "quality": 0.9,
                    "reason": "ok",
                    "frames_evaluated": 2,
                    "frames_valid": 2,
                    "valid_frame_idxs": [0, 1],
                }
            ]
        },
        tracks=[
            _frame(0, [_box("player", 9, 9, 1.0, 2.0, player_key="T0-#9", team_id=0)]),
            _frame(1, [_box("player", 9, 9, 4.0, 2.0, player_key="T0-#9", team_id=0)]),
        ],
        identities=[
            {
                "player_key": "T0-#9",
                "team_id": 0,
                "jersey_number": 9,
                "jersey_confidence": 0.91,
                "jersey_votes": 4,
                "entity_ids": [9],
                "track_ids": [9],
            }
        ],
        backend="rapidocr",
    )
    snapshots = {
        name: (root / name).read_bytes()
        for name in ("report.json", "tracks.jsonl", "identities.json", "calibration.json")
    }
    with pytest.raises(SystemExit) as caught:
        main(["quality", "--run-dir", str(root)])
    assert caught.value.code == 0
    for name, original in snapshots.items():
        assert (root / name).read_bytes() == original
    stored = json.loads((root / "quality_report.json").read_text(encoding="utf-8"))
    assert stored["players"][0]["max_speed_mps"] == 18.5
    assert stored["players"][0]["speed_caution"] == _CAUTION
    html = (root / "quality_report.html").read_text(encoding="utf-8")
    assert "单场数据质量报告" in html
    assert "近端边线" in html
    assert "SkillCorner" in html
    assert _CAUTION in html

    with pytest.raises(SystemExit) as missing:
        main(["quality", "--run-dir", str(tmp_path / "missing-run")])
    assert missing.value.code == 1


def test_quality_stage_can_be_skipped(monkeypatch, tmp_path: Path):
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document())
    config = apply_cli_overrides(RunConfig(), video_path=str(video))
    config = replace(config, stages=replace(config.stages, detect=False, quality=False))
    run_dir = tmp_path / "run"
    manifest = execute_run(config, run_dir=run_dir, run_id="skip-quality")
    assert manifest.stages[5].name == "report"
    assert manifest.stages[5].status == STATUS_SUCCEEDED
    assert manifest.stages[6].name == "quality"
    assert manifest.stages[6].status == STATUS_SKIPPED
    assert (run_dir / "report.json").is_file()
    assert not (run_dir / "quality_report.json").exists()
    assert not (run_dir / "quality_report.html").exists()


def _render(root: Path, payload: dict[str, object]) -> str:
    from football_ai.quality.stage import write_quality_reports

    _json_path, html_path = write_quality_reports(root, payload)
    return html_path.read_text(encoding="utf-8")
