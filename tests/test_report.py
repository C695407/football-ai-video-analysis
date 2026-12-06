"""Match report JSON and HTML. No video, GPU, or downloaded weights."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from football_ai.config import RunConfig, apply_cli_overrides
from football_ai.errors import ReportError, StageFailedError
from football_ai.io import initialize_summary_artifacts, jsonl_writer, prepare_run_dir, read_json, write_json
from football_ai.metrics.stage import MetricsStage
from football_ai.pipeline import PlaceholderStage, RunContext, StageOutcome, execute_run
from football_ai.report.stage import ReportStage
from football_ai.schemas import STATUS_SUCCEEDED
from football_ai.video.probe import VideoMetadata
from tests.conftest import ffprobe_document, install_ffprobe_json


def _person(
    track_id: int,
    entity: int,
    team: int | None,
    key: str | None,
    jersey: int | None,
    x_m: float | None,
    y_m: float | None = 10.0,
) -> dict[str, object]:
    track: dict[str, object] = {
        "track_id": track_id,
        "entity_id": entity,
        "class_name": "player",
        "team_id": team,
        "bbox_xyxy": [0, 0, 10, 20],
        "confidence": 0.9,
        "pitch_x_m": x_m,
        "pitch_y_m": None if x_m is None else y_m,
    }
    if key is not None:
        track["player_key"] = key
    if jersey is not None:
        track["jersey_number"] = jersey
    return track


def _rows() -> list[dict[str, object]]:
    fast = "主队-#7"
    steady = "T1-#4"
    return [
        {
            "frame_idx": 0,
            "timestamp_sec": 0.0,
            "shot_id": 0,
            "tracks": [
                _person(3, 3, 0, fast, 7, 0.0),
                _person(4, 4, None, None, None, None),
                _person(5, 5, 1, steady, 4, 0.0, 20.0),
                {
                    "track_id": 1,
                    "entity_id": 1,
                    "class_name": "ball",
                    "team_id": None,
                    "bbox_xyxy": [1, 1, 3, 3],
                    "confidence": 0.4,
                    "pitch_x_m": 50.0,
                    "pitch_y_m": 34.0,
                },
            ],
        },
        {
            "frame_idx": 5,
            "timestamp_sec": 0.25,
            "shot_id": 0,
            "tracks": [
                _person(3, 3, 0, fast, 7, 3.0),
                _person(4, 4, None, None, None, None),
            ],
        },
        {
            "frame_idx": 6,
            "timestamp_sec": 0.5,
            "shot_id": 0,
            "tracks": [_person(3, 3, 0, fast, 7, 6.0)],
        },
        {
            "frame_idx": 7,
            "timestamp_sec": 0.75,
            "shot_id": 0,
            "tracks": [_person(3, 3, 0, fast, 7, 9.0)],
        },
        {
            "frame_idx": 8,
            "timestamp_sec": 0.3,
            "shot_id": 0,
            "tracks": [_person(5, 5, 1, steady, 4, 1.5, 20.0)],
        },
        {
            "frame_idx": 15,
            "timestamp_sec": 0.6,
            "shot_id": 0,
            "tracks": [_person(5, 5, 1, steady, 4, 3.0, 20.0)],
        },
        {
            "frame_idx": 23,
            "timestamp_sec": 0.9,
            "shot_id": 0,
            "tracks": [_person(5, 5, 1, steady, 4, 4.5, 20.0)],
        },
        {
            "frame_idx": 30,
            "timestamp_sec": 1.2,
            "shot_id": 0,
            "tracks": [_person(5, 5, 1, steady, 4, 6.0, 20.0)],
        },
    ]


def _context(tmp_path: Path, video_name: str = "中文比赛.mp4") -> RunContext:
    root = tmp_path / "报告"
    video = root / video_name
    root.mkdir(parents=True)
    video.write_bytes(b"fake-video")
    paths = prepare_run_dir(root / "run")
    metadata = VideoMetadata(
        path=video,
        format_name="mp4",
        duration_sec=8.0,
        width=1280,
        height=720,
        fps=25.0,
        frame_count=200,
        frame_count_estimated=False,
        video_codec="h264",
        audio_codec=None,
        has_audio=False,
        file_size_bytes=20,
    )
    from football_ai.schemas import AnalysisWindow

    return RunContext(
        config=RunConfig(),
        metadata=metadata,
        paths=paths,
        window=AnalysisWindow(0.0, 4.0, 0.0, 4.0),
        run_id="report-unit",
    )


def _write_inputs(context: RunContext) -> None:
    with jsonl_writer(context.paths.tracks) as write:
        for row in _rows():
            write(row)
    write_json(
        context.paths.calibration,
        {
            "schema_version": 1,
            "distance_unit": "m",
            "pitch_length_m": 105.0,
            "pitch_width_m": 68.0,
            "method": "classical_line_homography",
            "shots": [
                {"shot_id": 0, "valid": True},
                {"shot_id": 1, "valid": False},
            ],
        },
    )
    write_json(
        context.paths.identities,
        [
            {
                "player_key": "主队-#7",
                "team_id": 0,
                "jersey_number": 7,
                "entity_ids": [3, 9],
                "track_ids": [3],
                "frames_seen": 2,
            }
        ],
    )


def _row_html(page: str, player: str) -> str:
    marker = f'data-player="{player}"'
    assert marker in page
    return page.split(marker, 1)[1].split("</tr>", 1)[0]


def test_report_writes_json_and_html_and_keeps_nulls(tmp_path: Path):
    context = _context(tmp_path)
    _write_inputs(context)
    MetricsStage().run(context)
    before = context.paths.metrics_summary.read_text(encoding="utf-8")
    outcome = ReportStage().run(context)
    assert outcome.status == STATUS_SUCCEEDED
    assert context.paths.metrics_summary.read_text(encoding="utf-8") == before

    report = read_json(context.paths.report_json)
    assert report["distance_unit"] == "m"
    assert report["speed_unit"] == "m/s"
    assert report["video"]["path"].endswith("中文比赛.mp4")
    assert report["calibration"]["shots_calibrated"] == 1
    assert report["calibration"]["shots_left_null"] == 1
    assert report["calibration"]["points_calibrated"] == 10
    assert report["calibration"]["points_left_null"] == 2
    assert report["speed_caution_rule"]["rewrites_speed"] is False
    by_key = {player["player_key"]: player for player in report["players"]}
    fast = by_key["主队-#7"]
    steady = by_key["T1-#4"]
    missing = by_key[None]
    assert fast["distance_m"] == pytest.approx(9.0, abs=1e-3)
    assert fast["max_speed_mps"] == pytest.approx(12.0, abs=1e-3)
    assert fast["speed_caution"]
    assert "not a confident match fact" in fast["speed_caution"]
    assert "was not changed" in fast["speed_caution"]
    assert fast["sprint_count"] == 0
    assert fast["jersey_number"] == "7"
    assert fast["entity_ids"] == [3, 9]
    assert fast["team"] == "0"
    assert fast["heatmap"]
    metrics_fast = next(
        player for player in json.loads(before)["players"] if player["player_key"] == "主队-#7"
    )
    assert fast["max_speed_mps"] == metrics_fast["max_speed_mps"]
    assert steady["distance_m"] == pytest.approx(6.0, abs=1e-2)
    assert steady["max_speed_mps"] == pytest.approx(5.0, abs=1e-2)
    assert steady["speed_caution"] is None
    assert steady["sprint_duration_sec"] == 0.0
    assert missing["distance_m"] is None
    assert missing["max_speed_mps"] is None
    assert missing["sprint_count"] is None
    assert missing["sprint_distance_m"] is None
    assert missing["sprint_duration_sec"] is None
    assert missing["calibration_coverage"] == 0.0
    assert [player["player_key"] for player in report["players"]] == ["主队-#7", "T1-#4", None]
    assert report["totals"]["distance_m"] == pytest.approx(15.0, abs=1e-2)
    assert report["totals"]["players_without_distance"] == 1
    assert report["totals"]["max_speed_mps"] == pytest.approx(12.0, abs=1e-3)
    assert report["totals"]["max_speed_caution"]

    page = context.paths.report_html.read_text(encoding="utf-8")
    assert "中文比赛.mp4" in page
    assert "主队-#7" in page
    assert "距离单位：m" in page
    assert "m/s" in page
    assert 'src="http' not in page
    assert "href=\"http" not in page
    assert "<script src=" not in page
    assert 'src="heatmaps/' in page
    blank = _row_html(page, "E4")
    assert 'data-field="distance_m" data-value="">—</td>' in blank
    assert 'data-field="max_speed_mps" data-value="">—</td>' in blank
    assert 'data-field="sprint_count" data-value="">—</td>' in blank
    assert 'data-field="sprint_distance_m" data-value="">—</td>' in blank
    assert 'data-field="sprint_duration_sec" data-value="">—</td>' in blank
    assert 'data-field="calibration_coverage" data-value="0"' in blank
    fast_row = _row_html(page, "主队-#7")
    assert 'data-field="distance_m" data-value="9"' in fast_row
    assert 'data-field="max_speed_mps" data-value="12"' in fast_row
    assert page.index("主队-#7") < page.index("T1-#4") < page.index('data-player="E4"')


def test_old_csv_without_sprint_duration_still_reads(tmp_path: Path):
    context = _context(tmp_path, video_name="broadcast.mp4")
    _write_inputs(context)
    MetricsStage().run(context)
    summary = read_json(context.paths.metrics_summary)
    expected = next(player["sprint_duration_sec"] for player in summary["players"] if player["player_key"] == "T1-#4")
    raw_rows = list(csv.DictReader(context.paths.players_summary.open(encoding="utf-8", newline="")))
    old_fields = [
        "track_id",
        "team",
        "jersey_number",
        "distance_m",
        "max_speed_mps",
        "sprint_count",
        "player_key",
        "entity_id",
        "sprint_distance_m",
    ]
    with context.paths.players_summary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=old_fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(raw_rows)
    outcome = ReportStage().run(context)
    assert outcome.status == STATUS_SUCCEEDED
    report = read_json(context.paths.report_json)
    steady = next(player for player in report["players"] if player["player_key"] == "T1-#4")
    assert steady["sprint_duration_sec"] == expected
    missing = next(player for player in report["players"] if player["player_key"] is None)
    assert missing["distance_m"] is None


def test_csv_zero_does_not_override_a_null_metric(tmp_path: Path):
    context = _context(tmp_path, video_name="broadcast.mp4")
    _write_inputs(context)
    MetricsStage().run(context)
    raw_rows = list(csv.DictReader(context.paths.players_summary.open(encoding="utf-8", newline="")))
    fields = list(raw_rows[0])
    for row in raw_rows:
        if row["player_key"] == "":
            row["distance_m"] = "0"
    with context.paths.players_summary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(raw_rows)
    with pytest.raises(ReportError, match="disagree on distance_m"):
        ReportStage().run(context)
    assert not context.paths.report_json.exists()


def test_missing_earlier_artifact_fails_clearly(tmp_path: Path):
    context = _context(tmp_path, video_name="broadcast.mp4")
    initialize_summary_artifacts(context.paths)
    context.paths.metrics_summary.unlink()
    with pytest.raises(ReportError, match="metrics_summary.json"):
        ReportStage().run(context)

    paths = prepare_run_dir(tmp_path / "bare")
    bare = RunContext(
        config=context.config,
        metadata=context.metadata,
        paths=paths,
        window=context.window,
        run_id="bare",
    )
    with pytest.raises(ReportError, match="tracks.jsonl"):
        ReportStage().run(bare)


def test_initialized_artifacts_report_succeeds_with_empty_metrics(tmp_path: Path):
    context = _context(tmp_path, video_name="broadcast.mp4")
    initialize_summary_artifacts(context.paths)
    outcome = ReportStage().run(context)
    assert outcome.status == STATUS_SUCCEEDED
    report = read_json(context.paths.report_json)
    assert report["players"] == []
    assert report["totals"]["distance_m"] is None
    assert report["totals"]["max_speed_mps"] is None
    assert report["totals"]["sprint_count"] is None
    page = context.paths.report_html.read_text(encoding="utf-8")
    assert "没有可显示的热力图" in page
    assert "不是 0" in page


def test_pipeline_marks_report_succeeded(monkeypatch, tmp_path: Path):
    video = tmp_path / "中文比赛.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document(duration="8.0", nb_frames="200", width=1280, height=720))
    output = tmp_path / "分析"

    class _Seed:
        name = "calibrate"

        def is_enabled(self, config) -> bool:
            return True

        def run(self, context) -> StageOutcome:
            with jsonl_writer(context.paths.tracks) as write:
                for row in _rows():
                    write(row)
            write_json(
                context.paths.calibration,
                {
                    "schema_version": 1,
                    "distance_unit": "m",
                    "pitch_length_m": 105.0,
                    "pitch_width_m": 68.0,
                    "method": "classical_line_homography",
                    "shots": [{"shot_id": 0, "valid": True}, {"shot_id": 1, "valid": False}],
                },
            )
            write_json(
                context.paths.identities,
                [
                    {
                        "player_key": "主队-#7",
                        "team_id": 0,
                        "jersey_number": 7,
                        "entity_ids": [3],
                        "track_ids": [3],
                        "frames_seen": 2,
                    }
                ],
            )
            return StageOutcome(STATUS_SUCCEEDED, "seeded tracks")

    config = apply_cli_overrides(RunConfig(), video_path=str(video))
    manifest = execute_run(
        config,
        run_dir=output,
        run_id="pipeline-report",
        stages=[
            PlaceholderStage("detect"),
            PlaceholderStage("track"),
            PlaceholderStage("jersey_ocr"),
            _Seed(),
            MetricsStage(),
            ReportStage(),
        ],
    )
    report_stage = manifest.stages[-1]
    assert report_stage.name == "report"
    assert report_stage.status == STATUS_SUCCEEDED
    assert report_stage.metrics is not None
    assert report_stage.metrics["players_with_distance"] == 2
    assert report_stage.metrics["players_without_distance"] == 1
    stored = read_json(output / "report.json")
    assert stored["video"]["path"].endswith("中文比赛.mp4")
    fast = next(player for player in stored["players"] if player["player_key"] == "主队-#7")
    assert fast["distance_m"] == pytest.approx(9.0, abs=1e-3)
    assert fast["max_speed_mps"] == pytest.approx(12.0, abs=1e-3)
    blank = next(player for player in stored["players"] if player["distance_m"] is None)
    assert blank["max_speed_mps"] is None
    assert blank["sprint_count"] is None
    page = (output / "report.html").read_text(encoding="utf-8")
    assert "主队-#7" in page
    assert "中文比赛.mp4" in page


def test_pipeline_fails_when_metrics_artifact_is_removed(monkeypatch, tmp_path: Path):
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document())
    output = tmp_path / "run"

    class _DropMetrics:
        name = "metrics"

        def is_enabled(self, config) -> bool:
            return True

        def run(self, context) -> StageOutcome:
            context.paths.metrics_summary.unlink()
            return StageOutcome(STATUS_SUCCEEDED, "removed the metrics summary")

    config = apply_cli_overrides(RunConfig(), video_path=str(video))
    with pytest.raises(StageFailedError, match="metrics_summary.json"):
        execute_run(
            config,
            run_dir=output,
            run_id="missing-metrics",
            stages=[_DropMetrics(), ReportStage()],
        )
    manifest = read_json(output / "run_manifest.json")
    assert manifest["stages"][-1]["name"] == "report"
    assert manifest["stages"][-1]["status"] == "failed"
    assert "metrics_summary.json" in manifest["stages"][-1]["message"]
