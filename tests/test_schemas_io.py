"""Writers and validation for the run-directory contract."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from football_ai.io import (
    initialize_summary_artifacts,
    prepare_run_dir,
    read_csv_dicts,
    read_json,
    read_jsonl,
    write_detections,
    write_players_summary,
    write_tracks,
)
from football_ai.errors import RunError
from football_ai.schemas import (
    DISTANCE_UNIT,
    SPEED_UNIT,
    Detection,
    MetricsSummary,
    PlayerSummary,
    TrackPoint,
)


def test_detection_and_track_roundtrip(tmp_path: Path):
    detection = Detection(
        frame_index=3,
        timestamp_sec=0.12,
        label=" player ",
        confidence=0.5,
        x1=1,
        y1=2,
        x2=10,
        y2=20,
    )
    assert detection.label == "player"
    track = TrackPoint(
        track_id=7,
        frame_index=3,
        timestamp_sec=0.12,
        x1=1,
        y1=2,
        x2=10,
        y2=20,
        pitch_x_m=12.5,
        pitch_y_m=-1.0,
        jersey_number=None,
    )
    detections_path = tmp_path / "detections.jsonl"
    tracks_path = tmp_path / "tracks.jsonl"
    write_detections(detections_path, [detection])
    write_tracks(tracks_path, [track])
    assert read_jsonl(detections_path) == [detection.to_dict()]
    loaded_track = read_jsonl(tracks_path)[0]
    assert loaded_track["pitch_x_m"] == 12.5
    assert loaded_track["pitch_y_m"] == -1.0
    assert loaded_track["jersey_number"] is None


def test_detection_rejects_invalid_geometry():
    with pytest.raises(ValueError, match="confidence"):
        Detection(0, 0.0, "player", 1.5, 0, 0, 1, 1)
    with pytest.raises(ValueError, match="positive width"):
        Detection(0, 0.0, "ball", 0.2, 5, 0, 5, 2)
    with pytest.raises(ValueError, match="label"):
        Detection(0, 0.0, "  ", 0.2, 0, 0, 1, 1)


def test_track_pitch_coordinates_are_paired():
    with pytest.raises(ValueError, match="pitch_x_m"):
        TrackPoint(1, 0, 0.0, 0, 0, 1, 1, pitch_x_m=1.0)
    with pytest.raises(ValueError, match="jersey_number"):
        TrackPoint(1, 0, 0.0, 0, 0, 1, 1, jersey_number="  ")


def test_metrics_units_are_meters():
    summary = MetricsSummary(
        players=(PlayerSummary(track_id=1, distance_m=10, max_speed_mps=6.5, sprint_count=2),),
        notes=("Measured on the pitch plane.",),
    )
    payload = summary.to_dict()
    assert payload["distance_unit"] == DISTANCE_UNIT
    assert payload["speed_unit"] == SPEED_UNIT
    assert payload["player_count"] == 1
    with pytest.raises(ValueError, match="meters"):
        MetricsSummary(distance_unit="px")
    with pytest.raises(ValueError, match="distance_m"):
        PlayerSummary(track_id=1, distance_m=-0.1)


def test_players_csv_uses_empty_fields_for_nulls(tmp_path: Path):
    path = tmp_path / "players_summary.csv"
    write_players_summary(
        path,
        [PlayerSummary(track_id=4, team="home", jersey_number="9", distance_m=12.5)],
    )
    rows = read_csv_dicts(path)
    assert rows == [
        {
            "track_id": "4",
            "team": "home",
            "jersey_number": "9",
            "distance_m": "12.5",
            "max_speed_mps": "",
            "sprint_count": "",
            "player_key": "",
            "entity_id": "",
            "sprint_distance_m": "",
            "sprint_duration_sec": "",
        }
    ]


def test_initialized_artifacts_are_empty_and_typed(tmp_path: Path):
    paths = prepare_run_dir(tmp_path / "run")
    initialize_summary_artifacts(paths)
    assert paths.detections.read_text(encoding="utf-8") == ""
    assert paths.tracks.read_text(encoding="utf-8") == ""
    assert read_json(paths.identities) == []
    assert read_jsonl(paths.detections) == []
    metrics = read_json(paths.metrics_summary)
    assert metrics["schema_version"] == 1
    assert metrics["distance_unit"] == "m"
    assert metrics["speed_unit"] == "m/s"
    assert metrics["player_count"] == 0
    assert metrics["players"] == []
    header = paths.players_summary.read_text(encoding="utf-8")
    assert header == (
        "track_id,team,jersey_number,distance_m,max_speed_mps,sprint_count,"
        "player_key,entity_id,sprint_distance_m,sprint_duration_sec\n"
    )
    assert read_csv_dicts(paths.players_summary) == []


def test_prepare_run_dir_refuses_non_empty_directory(tmp_path: Path):
    root = tmp_path / "run"
    root.mkdir()
    (root / "existing.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(RunError, match="not empty"):
        prepare_run_dir(root)
    assert (root / "existing.txt").read_text(encoding="utf-8") == "keep"


def test_metrics_json_is_utf8(tmp_path: Path):
    paths = prepare_run_dir(tmp_path / "run")
    initialize_summary_artifacts(paths)
    text = paths.metrics_summary.read_text(encoding="utf-8")
    json.loads(text)
    assert text.endswith("\n")
