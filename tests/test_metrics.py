"""Distance ignores gaps and impossible steps. Speed is smoothed. Sprints use m/s."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from football_ai.config import MetricsConfig, RunConfig
from football_ai.io import jsonl_writer, prepare_run_dir, read_csv_dicts, read_json
from football_ai.metrics.heatmap import accumulate, write_png
from football_ai.metrics.running import Sample, speeds_mps, split_segments, summarize
from football_ai.metrics.smooth import smooth_series
from football_ai.metrics.stage import MetricsStage
from football_ai.pipeline import RunContext
from football_ai.schemas import STATUS_SUCCEEDED, AnalysisWindow, PlayerSummary
from football_ai.video.probe import VideoMetadata


def _sample(
    time: float,
    x_m: float | None,
    y_m: float | None = 10.0,
    *,
    entity: int = 1,
    shot: int = 0,
    key: str | None = None,
    team: int | None = 0,
    frame: int | None = None,
) -> Sample:
    return Sample(
        frame_idx=int(time * 10) if frame is None else frame,
        timestamp_sec=time,
        shot_id=shot,
        x_m=x_m,
        y_m=None if x_m is None else y_m,
        track_id=entity,
        entity_id=entity,
        team_id=team,
        jersey_number=None,
        player_key=key,
        class_name="player",
    )


def _settings(**overrides: object) -> MetricsConfig:
    return replace(MetricsConfig(), **overrides)


def test_smoothing_preserves_a_line_and_shrinks_a_spike():
    times = np.arange(20, dtype=np.float64) * 0.1
    line = 5.0 * times
    smoothed = smooth_series(line, 7, 2)
    assert np.max(np.abs(smoothed - line)) < 1e-6
    spiked = line.copy()
    spiked[10] += 8.0
    raw_speed = speeds_mps(spiked, np.zeros_like(spiked), times)
    soft = smooth_series(spiked, 7, 2)
    soft_speed = speeds_mps(soft, np.zeros_like(soft), times)
    assert float(np.nanmax(soft_speed)) < float(np.nanmax(raw_speed))
    short = smooth_series(np.array([0.0, 1.0]), 7, 2)
    assert np.allclose(short, [0.0, 1.0])


def test_distance_ignores_shot_cuts_gaps_and_missing_samples():
    settings = _settings()
    cut = [
        _sample(0.0, 0.0, shot=0),
        _sample(0.2, 2.0, shot=0),
        _sample(0.4, 40.0, shot=1),
        _sample(0.6, 42.0, shot=1),
    ]
    assert summarize(cut, settings)[0].summary.distance_m == pytest.approx(4.0, abs=1e-3)

    gap = [
        _sample(0.0, 0.0),
        _sample(0.2, 2.0),
        _sample(2.0, 50.0),
    ]
    assert summarize(gap, settings)[0].summary.distance_m == pytest.approx(2.0, abs=1e-3)

    hole = [
        _sample(0.0, 0.0),
        _sample(0.2, 2.0),
        _sample(0.4, None),
        _sample(0.6, 8.0),
        _sample(0.8, 10.0),
    ]
    assert summarize(hole, settings)[0].summary.distance_m == pytest.approx(4.0, abs=1e-3)
    assert len(split_segments(hole, settings.max_gap_sec)) == 2


def test_sprint_threshold_edges_and_a_null_sample_cannot_bridge_one():
    settings = _settings()
    times = [0.0, 0.25, 0.5, 0.75, 1.0]
    exact = [_sample(time, 7.0 * time) for time in times]
    exact_summary = summarize(exact, settings)[0].summary
    assert exact_summary.sprint_count == 1
    assert exact_summary.sprint_distance_m == pytest.approx(7.0, abs=1e-3)
    assert exact_summary.sprint_duration_sec == pytest.approx(1.0, abs=1e-3)
    assert exact_summary.max_speed_mps == pytest.approx(7.0, abs=1e-3)

    slow = [_sample(time, 6.99 * time) for time in times]
    slow_summary = summarize(slow, settings)[0].summary
    assert slow_summary.sprint_count == 0
    assert slow_summary.sprint_distance_m == 0.0
    assert slow_summary.distance_m == pytest.approx(6.99, abs=1e-2)

    brief = [_sample(time, 8.0 * time) for time in (0.0, 0.3, 0.6, 0.9)]
    assert summarize(brief, settings)[0].summary.sprint_count == 0

    bridged = []
    for time in (0.0, 0.2, 0.4, 0.6):
        bridged.append(_sample(time, 8.0 * time))
    bridged.append(_sample(0.8, None))
    for time in (1.0, 1.2, 1.4, 1.6):
        bridged.append(_sample(time, 8.0 * time))
    assert summarize(bridged, settings)[0].summary.sprint_count == 0


def test_anomalous_step_is_left_out_of_distance_and_max_speed():
    settings = _settings()
    # 12.5 m in 0.0625 s is 200 m/s. The gap is inside one shot and under max_gap_sec,
    # so only the step-speed cap can drop it. The other steps are 5 m/s.
    samples = [
        _sample(0.0, 0.0),
        _sample(0.25, 1.25),
        _sample(0.5, 2.5),
        _sample(0.5625, 15.0),
        _sample(0.8125, 16.25),
        _sample(1.0625, 17.5),
    ]
    jump = (15.0 - 2.5) / (0.5625 - 0.5)
    assert jump == pytest.approx(200.0, abs=1e-6)
    summary = summarize(samples, settings)[0].summary
    assert summary.distance_m == pytest.approx(5.0, abs=1e-3)
    assert summary.max_speed_mps == pytest.approx(5.0, abs=1e-3)
    assert summary.sprint_count == 0
    assert summary.sprint_distance_m == 0.0
    assert summary.max_speed_mps < settings.max_step_speed_mps

    human = [_sample(time, 12.0 * time) for time in (0.0, 0.25, 0.5, 0.75, 1.0)]
    human_summary = summarize(human, settings)[0].summary
    assert human_summary.distance_m == pytest.approx(12.0, abs=1e-3)
    assert human_summary.max_speed_mps == pytest.approx(12.0, abs=1e-3)
    assert human_summary.sprint_count == 1


def test_anomalous_step_with_no_valid_remainder_leaves_speed_null():
    settings = _settings()
    # A pure sideways jump of 12.5 m in 0.0625 s is 200 m/s and is the whole path.
    only_jump = [_sample(0.0, 0.0, 0.0), _sample(0.0625, 0.0, 12.5)]
    jump = summarize(only_jump, settings)[0].summary
    assert jump.distance_m is None
    assert jump.max_speed_mps is None
    assert jump.sprint_count is None
    assert jump.sprint_distance_m is None
    assert jump.sprint_duration_sec is None

    # Out and back: every step is impossible, so nothing valid remains to average.
    glitch = [
        _sample(0.0, 0.0),
        _sample(0.0625, 12.5),
        _sample(0.125, 0.4),
    ]
    broken = summarize(glitch, settings)[0].summary
    assert broken.distance_m is None
    assert broken.max_speed_mps is None
    assert broken.sprint_count is None

    # 7.4 m in 0.2 s is 37 m/s: tens of m/s, still not a running step.
    tens = [_sample(0.0, 0.0), _sample(0.2, 7.4)]
    assert (7.4 / 0.2) == pytest.approx(37.0, abs=1e-6)
    tens_summary = summarize(tens, settings)[0].summary
    assert tens_summary.distance_m is None
    assert tens_summary.max_speed_mps is None

    # A measured standstill stays 0. The later jump does not become the speed or the distance.
    stood = [_sample(0.0, 4.0), _sample(0.25, 4.0), _sample(0.3125, 16.5)]
    stood_summary = summarize(stood, settings)[0].summary
    assert stood_summary.distance_m == 0.0
    assert stood_summary.max_speed_mps == 0.0
    assert stood_summary.sprint_count == 0


def test_uncalibrated_and_single_points_stay_null_while_rest_can_be_zero():
    settings = _settings()
    empty = summarize([_sample(0.0, None), _sample(0.2, None)], settings)[0].summary
    assert empty.distance_m is None
    assert empty.max_speed_mps is None
    assert empty.sprint_count is None
    assert empty.sprint_distance_m is None
    assert empty.sprint_duration_sec is None

    single = summarize([_sample(0.0, 4.0)], settings)[0].summary
    assert single.distance_m is None
    assert single.sprint_count is None

    rest = summarize([_sample(0.0, 4.0), _sample(0.2, 4.0), _sample(0.4, 4.0)], settings)[0].summary
    assert rest.distance_m == 0.0
    assert rest.max_speed_mps == 0.0
    assert rest.sprint_count == 0
    assert rest.sprint_duration_sec == 0.0


def test_player_key_merges_entities_and_different_keys_stay_apart():
    shared = [
        _sample(0.0, 0.0, entity=1, key="T0-#9"),
        _sample(0.2, 3.0, entity=1, key="T0-#9"),
        _sample(1.0, 3.0, entity=5, key="T0-#9", shot=1),
        _sample(1.2, 5.0, entity=5, key="T0-#9", shot=1),
        _sample(0.0, 0.0, entity=2, key="T1-#4", team=1),
        _sample(0.2, 1.0, entity=2, key="T1-#4", team=1),
    ]
    rows = {item.summary.player_key: item.summary for item in summarize(shared, _settings())}
    assert set(rows) == {"T0-#9", "T1-#4"}
    assert rows["T0-#9"].distance_m == pytest.approx(5.0, abs=1e-3)
    assert rows["T0-#9"].entity_id == 1
    assert rows["T1-#4"].distance_m == pytest.approx(1.0, abs=1e-3)

    separate = [
        _sample(0.0, 0.0, entity=3),
        _sample(0.2, 4.0, entity=3),
        _sample(0.0, 0.0, entity=4),
        _sample(0.2, 1.0, entity=4),
    ]
    identities = {item.summary.entity_id: item.summary.distance_m for item in summarize(separate, _settings())}
    assert identities == {3: pytest.approx(4.0, abs=1e-3), 4: pytest.approx(1.0, abs=1e-3)}


def test_heatmap_bin_is_on_the_pitch_plane_and_png_is_written(tmp_path: Path):
    grid = accumulate([(10.2, 34.2), (10.4, 34.2), (-1.0, 1.0)], length_m=105, width_m=68, bins_x=105, bins_y=68)
    assert grid[34, 10] == 2
    assert int(grid.sum()) == 2
    path = tmp_path / "heat.png"
    from football_ai.calibration.pitch import pitch_model
    from football_ai.metrics.heatmap import colorize

    picture = colorize(grid, 1.25, pitch_model(105, 68))
    write_png(path, picture)
    assert path.read_bytes().startswith(b"\x89PNG")
    assert picture.shape == (68, 105, 3)


def test_metrics_stage_csv_and_json_keep_units_and_nulls(tmp_path: Path):
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video")
    paths = prepare_run_dir(tmp_path / "run")
    metadata = VideoMetadata(
        path=video,
        format_name="mp4",
        duration_sec=4.0,
        width=640,
        height=360,
        fps=25.0,
        frame_count=100,
        frame_count_estimated=False,
        video_codec="h264",
        audio_codec=None,
        has_audio=False,
        file_size_bytes=10,
    )
    context = RunContext(
        config=RunConfig(),
        metadata=metadata,
        paths=paths,
        window=AnalysisWindow(0.0, None, 0.0, 4.0),
        run_id="metrics-unit",
    )
    rows = [
        {
            "frame_idx": 0,
            "timestamp_sec": 0.0,
            "shot_id": 0,
            "tracks": [
                {
                    "track_id": 7,
                    "entity_id": 7,
                    "class_name": "player",
                    "team_id": None,
                    "bbox_xyxy": [0, 0, 10, 10],
                    "confidence": 0.9,
                }
            ],
        },
        {
            "frame_idx": 1,
            "timestamp_sec": 0.2,
            "shot_id": 0,
            "tracks": [
                {
                    "track_id": 8,
                    "entity_id": 8,
                    "class_name": "player",
                    "team_id": 0,
                    "bbox_xyxy": [0, 0, 10, 20],
                    "confidence": 0.9,
                    "player_key": "T0-#10",
                    "jersey_number": 10,
                    "pitch_x_m": 1.0,
                    "pitch_y_m": 2.0,
                },
                {
                    "track_id": 9,
                    "entity_id": 8,
                    "class_name": "ball",
                    "team_id": None,
                    "bbox_xyxy": [1, 1, 2, 2],
                    "confidence": 0.4,
                    "pitch_x_m": 50.0,
                    "pitch_y_m": 30.0,
                },
            ],
        },
        {
            "frame_idx": 2,
            "timestamp_sec": 0.4,
            "shot_id": 0,
            "tracks": [
                {
                    "track_id": 8,
                    "entity_id": 8,
                    "class_name": "player",
                    "team_id": 0,
                    "bbox_xyxy": [0, 0, 10, 30],
                    "confidence": 0.9,
                    "player_key": "T0-#10",
                    "jersey_number": 10,
                    "pitch_x_m": 3.0,
                    "pitch_y_m": 2.0,
                }
            ],
        },
    ]
    with jsonl_writer(paths.tracks) as write:
        for row in rows:
            write(row)
    outcome = MetricsStage().run(context)
    assert outcome.status == STATUS_SUCCEEDED
    assert outcome.metrics["players_scored"] == 2
    assert outcome.metrics["total_calibrated_distance_samples"] == 2
    assert outcome.metrics["heatmaps_written"] >= 2
    summary = read_json(paths.metrics_summary)
    assert summary["distance_unit"] == "m"
    assert summary["speed_unit"] == "m/s"
    by_key = {player["player_key"]: player for player in summary["players"]}
    assert by_key[None]["distance_m"] is None
    assert by_key["T0-#10"]["distance_m"] == pytest.approx(2.0, abs=1e-3)
    assert by_key["T0-#10"]["sprint_count"] == 0
    assert "pixels" not in " ".join(summary["notes"]).lower()
    csv_rows = read_csv_dicts(paths.players_summary)
    assert list(csv_rows[0]) == [
        "track_id",
        "team",
        "jersey_number",
        "distance_m",
        "max_speed_mps",
        "sprint_count",
        "player_key",
        "entity_id",
        "sprint_distance_m",
        "sprint_duration_sec",
    ]
    standing = next(row for row in csv_rows if row["player_key"] == "")
    assert standing["distance_m"] == ""
    assert standing["max_speed_mps"] == ""
    assert standing["sprint_duration_sec"] == ""
    grid = read_json(paths.root / "heatmaps" / "grids.json")
    assert grid["plane"] == "pitch_meters"
    assert grid["distance_unit"] == "m"
    index = 2 * grid["bins_x"] + 1
    assert grid["counts"]["overview"][index] == 1
    PlayerSummary(track_id=1, distance_m=1.0)
    with pytest.raises(ValueError):
        PlayerSummary(track_id=1, entity_id=-1)
