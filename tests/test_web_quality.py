"""Data quality center. Fixture files only: no GPU, no broadcast video, no network."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("starlette")
pytest.importorskip("httpx2")

from starlette.testclient import TestClient

from football_ai.web.quality import load_quality
from football_ai.web.server import create_app

PERSONAL_PATH = "inbox\\private\\长足球.mp4"
HTML_SENTINEL = "<p>quality-html-sentinel</p>\n"


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _client(workspace: Path) -> TestClient:
    return TestClient(create_app(workspace))


def _manifest(run_dir: Path, run_id: str, video: str = "broadcast.mp4") -> None:
    _write(
        run_dir / "run_manifest.json",
        {
            "run_id": run_id,
            "created_at": "2024-05-01T03:04:05",
            "video_path": video,
            "window": {"start_sec": 12.5, "duration_sec": None},
        },
    )


def _snapshot(root: Path) -> dict[str, bytes]:
    found: dict[str, bytes] = {}
    if not root.exists():
        return found
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        found[path.relative_to(root).as_posix()] = path.read_bytes()
    return found


def _row(text: str, marker: str) -> str:
    start = text.index(marker)
    end = text.index("</tr>", start)
    return text[start:end]


def _full_report() -> dict[str, object]:
    return {
        "schema_version": 1,
        "run_id": "gamma",
        "window": {
            "start_sec": 12.5,
            "duration_sec": None,
            "effective_start_sec": None,
            "effective_duration_sec": 30,
        },
        "video": {"path": PERSONAL_PATH, "fps": None},
        "project_ball": False,
        "unknown_policy": {
            "unknown": None,
            "never_write_unknown_as_zero": True,
            "extrapolated_tracks": False,
        },
        "coordinate_system": {
            "pitch_length_m": 105,
            "pitch_width_m": 68,
            "converts_coordinates": False,
            "note": "原点是近端边线与左侧球门线的交点。",
        },
        "thresholds": {
            "min_speed_samples": 3,
            "sprint_min_duration_sec": None,
            "short_visible_track_sec": None,
            "short_visible_track_enabled": False,
        },
        "frame_count_source": "tracks.jsonl record count. Not video_fps times duration.",
        "overview": {
            "calibration_validity": {
                "shot": {"numerator": 1, "denominator": 2, "ratio": 0.5},
                "frame": {"numerator": 0, "denominator": 4, "ratio": 0.0},
                "point": {"numerator": 0, "denominator": 0, "ratio": 0},
            },
            "coordinate_coverage": {
                "overall": {"numerator": None, "denominator": 0, "ratio": 0},
                "players": {"numerator": 1, "denominator": 2, "ratio": None},
                "ball": {"denominator": 0, "ratio": 0},
            },
            "jersey": {
                "backend_used": "noop",
                "status": "not_run",
                "label": "recognition not run / confidence unknown",
                "players": 2,
                "average_confidence": None,
                "confidence_samples": None,
                "acceptance": {"numerator": None, "denominator": 2, "ratio": None},
            },
            "speed_caution": {"numerator": 0, "denominator": 1, "ratio": 0},
            "short_track": {
                "short_supporting_path": {"numerator": 0, "denominator": 0, "ratio": None},
                "short_visible_track": {
                    "numerator": None,
                    "denominator": None,
                    "ratio": 0,
                    "enabled": False,
                    "threshold_sec": None,
                },
            },
            "no_coordinates": {
                "point": {"numerator": 1, "denominator": 1, "ratio": 1},
            },
        },
        "warnings": [
            {
                "type": "calibration_invalid",
                "player_key": None,
                "shot_id": 0,
                "reason": "no_lines",
                "text": None,
                "time_range": {
                    "start_timestamp_sec": 1.0,
                    "end_timestamp_sec": 4.0,
                    "frame_start": 0,
                    "frame_end": 3,
                },
            },
            {
                "type": "speed_caution",
                "player_key": "E9",
                "shot_id": None,
                "text": "supporting path is short",
                "max_speed_mps": 0,
                "time_range": {"start_timestamp_sec": 2.0, "end_timestamp_sec": 3.5},
            },
            {
                "type": "jersey_unknown",
                "player_key": "T0-#10",
                "shot_id": None,
                "text": None,
                "jersey_votes": 0,
                "time_range": None,
            }
        ],
        "shots": [
            {
                "shot_id": 0,
                "valid": False,
                "quality": None,
                "reason": "no_lines",
                "start_timestamp_sec": None,
                "end_timestamp_sec": None,
                "frames_evaluated": 4,
                "frames_valid": 0,
                "spans": [
                    {
                        "kind": "without_meter_coordinates",
                        "start_timestamp_sec": 0.0,
                        "end_timestamp_sec": 1.5,
                        "frame_start": 0,
                        "frame_end": 3,
                    }
                ],
            }
        ],
        "players": [
            {
                "player_key": "T0-#10",
                "team_id": 0,
                "jersey_number": 10,
                "jersey_confidence": None,
                "jersey_votes": 0,
                "frames_seen": 4,
                "calibrated_frames": 0,
                "calibration_coverage": 0.0,
                "distance_m": None,
                "max_speed_mps": None,
                "sprint_count": None,
                "sprint_distance_m": None,
                "sprint_duration_sec": None,
                "no_coordinates": True,
                "short_supporting_path": False,
                "short_visible_track": None,
                "visible_duration_sec": 3.5,
                "visible_time_range": {
                    "start_timestamp_sec": 1.0,
                    "end_timestamp_sec": 4.5,
                    "frame_start": 0,
                    "frame_end": 8,
                },
                "speed_caution": None,
            },
            {
                "player_key": "E9",
                "team_id": None,
                "jersey_number": None,
                "jersey_confidence": 0.8,
                "jersey_votes": 3,
                "distance_m": 12.5,
                "max_speed_mps": 0,
                "sprint_count": 0,
                "sprint_distance_m": 0,
                "sprint_duration_sec": 0,
                "no_coordinates": False,
                "short_supporting_path": False,
                "short_visible_track": False,
            },
        ],
        "balls": [],
        "notes": ["Unknown is null. Never write unknown as 0."],
    }


def test_quality_list_uses_library_discovery(tmp_path: Path):
    workspace = tmp_path / "runs"
    _manifest(workspace / "season" / "match" / "gamma", "gamma", PERSONAL_PATH)
    _manifest(workspace / "partial", "partial", "partial-match.mp4")
    _manifest(workspace / "bare", "bare", "bare-match.mp4")
    _manifest(workspace / "a" / "b" / "visible", "visible-run", "visible.mp4")
    _manifest(workspace / "a" / "b" / "c" / "deep", "too-deep", "deep.mp4")
    _manifest(workspace / ".hidden" / "secret", "dot-run", "secret.mp4")
    outside = tmp_path / "outside"
    _manifest(outside, "hidden-link", "linked.mp4")
    (workspace / "linked").symlink_to(outside, target_is_directory=True)
    (workspace / "season" / "match" / "gamma" / "quality_report.json").write_text("{}\n", encoding="utf-8")
    (workspace / "season" / "match" / "gamma" / "quality_report.html").write_text(
        HTML_SENTINEL, encoding="utf-8"
    )
    (workspace / "partial" / "quality_report.json").write_text("{}\n", encoding="utf-8")

    with _client(workspace) as client:
        page = client.get("/quality")
    assert page.status_code == 200
    text = page.text
    assert "数据质量" in text
    assert "不会运行质量阶段" in text
    assert "gamma" in text
    assert "partial" in text
    assert "bare" in text
    assert "visible-run" in text
    assert "too-deep" not in text
    assert "dot-run" not in text
    assert "hidden-link" not in text
    assert "长足球.mp4" in text
    assert "private" not in text
    assert "26379" not in text
    assert "partial-match.mp4" in text
    assert "inbox" not in text
    assert 'href="/quality/view?path=season%2Fmatch%2Fgamma"' in text
    assert 'href="/quality/view?path=bare"' in text
    gamma = _row(text, 'href="/quality/view?path=season%2Fmatch%2Fgamma"')
    partial = _row(text, 'href="/quality/view?path=partial"')
    bare = _row(text, 'href="/quality/view?path=bare"')
    assert "已有" in gamma
    assert "部分文件已有" in partial
    assert "未生成" in bare
    assert "<form" not in text.lower()
    assert "即将推出" in text
    assert "下载 JSONL、CSV 和元数据" not in text


def test_open_existing_report_keeps_empty_values_empty(tmp_path: Path):
    workspace = tmp_path / "runs"
    run_dir = workspace / "gamma"
    _manifest(run_dir, "gamma", PERSONAL_PATH)
    _write(run_dir / "quality_report.json", _full_report())
    (run_dir / "quality_report.html").write_text(HTML_SENTINEL, encoding="utf-8")
    (run_dir / "tracks.jsonl").write_text('{"frame_idx": 1}\n', encoding="utf-8")
    before = _snapshot(run_dir)

    with _client(workspace) as client:
        page = client.get("/quality/view", params={"path": "gamma"})
        html = client.get("/quality/file", params={"path": "gamma", "name": "quality_report.html"})
    assert page.status_code == 200
    text = page.text
    assert 'data-quality="present"' in text
    assert "不合成一个总分" in text
    assert "综合评分" not in text
    assert "quality-html-sentinel" not in text
    assert "长足球.mp4" in text
    assert "private" not in text
    assert "26379" not in text
    assert "inbox" not in text
    assert 'data-field="video">长足球.mp4<' in text
    assert 'data-field="duration_sec" data-value=""' in text
    assert 'data-field="effective_duration_sec" data-value="30"' in text
    assert 'data-field="converts" data-value="false"' in text
    assert 'data-field="short_visible_track_sec" data-value=""' in text
    assert 'data-field="sprint_min_duration_sec" data-value=""' in text
    assert 'data-field="tracking_completeness" data-value=""' in text
    assert ">不可计算<" in text
    assert 'data-field="detection_count" data-value=""' in text
    assert ">未知<" in text
    assert 'data-field="inferred_count" data-value=""' in text
    assert 'data-field="extrapolated_tracks" data-value="false"' in text
    assert "不是推算" in text
    assert 'href="#shot-0"' in text
    assert 'href="#player-0"' in text
    assert 'href="#player-1"' in text
    assert 'id="shot-0"' in text
    assert 'id="player-1"' in text
    assert 'data-start="1"' in text
    assert 'data-end="4"' in text

    shot = _row(text, 'data-metric="calibration-shot"')
    assert 'data-numerator="1"' in shot
    assert 'data-denominator="2"' in shot
    assert 'data-ratio="0.5"' in shot
    frame = _row(text, 'data-metric="calibration-frame"')
    assert 'data-numerator="0"' in frame
    assert 'data-denominator="4"' in frame
    assert 'data-ratio="0"' in frame
    point = _row(text, 'data-metric="calibration-point"')
    assert 'data-numerator="0"' in point
    assert 'data-denominator="0"' in point
    assert 'data-ratio=""' in point
    assert 'data-ratio-state="null"' in point
    assert 'data-ratio="0"' not in point
    assert "不可计算" in point
    overall = _row(text, 'data-metric="coverage-overall"')
    assert 'data-numerator=""' in overall
    assert 'data-denominator="0"' in overall
    assert 'data-ratio=""' in overall
    players = _row(text, 'data-metric="coverage-players"')
    assert 'data-numerator="1"' in players
    assert 'data-denominator="2"' in players
    assert 'data-ratio=""' in players
    assert "0.5" not in players
    ball = _row(text, 'data-metric="coverage-ball"')
    assert 'data-denominator="0"' in ball
    assert 'data-ratio=""' in ball
    visible = _row(text, 'data-metric="short-visible"')
    assert 'data-ratio=""' in visible
    assert "未启用" in visible
    assert "no-coord-frame" not in text
    assert "no-coord-player" not in text

    assert 'data-field="average_confidence" data-value=""' in text
    assert 'data-metric="jersey-acceptance"' in text
    acceptance = text[text.index('data-metric="jersey-acceptance"') : text.index("</p>", text.index('data-metric="jersey-acceptance"'))]
    assert 'data-numerator=""' in acceptance
    assert 'data-ratio=""' in acceptance
    assert 'data-jersey="not-run"' in text

    known = _row(text, 'id="player-0"')
    assert 'data-field="team_id" data-value="0"' in known
    assert 'data-field="jersey_confidence" data-value=""' in known
    assert 'data-field="jersey_votes" data-value="0"' in known
    assert 'data-field="distance_m" data-value=""' in known
    assert 'data-credibility="not_computable"' in known
    assert 'data-field="max_speed_mps" data-value=""' in known
    assert 'data-field="sprint_count" data-value=""' in known
    assert 'data-field="visible_duration_sec" data-value="3.5"' in known
    assert 'data-field="visible_start" data-value="1"' in known
    assert 'data-visible-end="4.5"' in known
    assert 'data-field="missing_ratio" data-value=""' in known
    assert 'data-field="interruptions" data-value=""' in known
    assert "不可计算" in known
    assert 'data-field="sprint_distance_m" data-value=""' in known
    assert 'data-field="calibration_coverage" data-value="0"' in known
    assert 'data-field="short_visible_track" data-value=""' in known
    measured = _row(text, 'id="player-1"')
    assert 'data-field="team_id" data-value=""' in measured
    assert 'data-field="distance_m" data-value="12.5"' in measured
    assert 'data-field="max_speed_mps" data-value="0"' in measured
    assert 'data-field="sprint_count" data-value="0"' in measured
    assert 'data-credibility="recorded"' in measured
    assert 'data-field="jersey_confidence" data-value="0.8"' in measured

    shot_row = _row(text, 'data-shot="0"')
    assert 'data-valid="false"' in shot_row
    assert 'data-quality=""' in shot_row
    assert 'data-span="without_meter_coordinates"' in shot_row
    assert "无坐标" in shot_row
    assert 'data-warning="jersey_unknown"' in text
    assert 'data-votes="0"' in text
    assert "没有足球轨迹" in text
    assert "没有把足球投影到球场" in text
    assert "Unknown is null" in text
    assert html.status_code == 200
    assert html.text == HTML_SENTINEL
    assert html.headers["content-type"].startswith("text/html")
    assert _snapshot(run_dir) == before


def test_ratio_helper_does_not_replace_a_null_ratio_or_a_zero_denominator(tmp_path: Path):
    run_dir = tmp_path / "gamma"
    run_dir.mkdir()
    _write(
        run_dir / "quality_report.json",
        {
            "overview": {
                "calibration_validity": {
                    "shot": {"numerator": 1, "denominator": 2, "ratio": None},
                    "point": {"numerator": 0, "denominator": 0, "ratio": 0.5},
                }
            }
        },
    )
    loaded = load_quality(run_dir, relative_path="gamma")
    report = loaded["report"]
    assert isinstance(report, dict)
    metrics = {item["key"]: item for item in report["metrics"]}
    assert metrics["calibration-shot"]["ratio"]["value"] == ""
    assert metrics["calibration-point"]["ratio"]["value"] == ""
    assert metrics["calibration-point"]["denominator"]["value"] == "0"
    assert "frame" not in metrics


def test_invalid_calibration_and_partial_players_stay_unknown(tmp_path: Path):
    workspace = tmp_path / "runs"
    invalid = workspace / "invalid"
    partial = workspace / "partial-player"
    _manifest(invalid, "invalid", "invalid-match.mp4")
    _manifest(partial, "partial-player", "partial-match.mp4")
    _write(
        invalid / "quality_report.json",
        {
            "run_id": "invalid",
            "overview": {
                "calibration_validity": {
                    "shot": {"numerator": 0, "denominator": 1, "ratio": 0.0},
                    "frame": {"numerator": 0, "denominator": 5, "ratio": 0.0},
                    "point": {"numerator": 0, "denominator": 5, "ratio": 0.0},
                },
                "coordinate_coverage": {
                    "overall": {"numerator": 0, "denominator": 5, "ratio": 0.0},
                },
                "no_coordinates": {
                    "point": {"numerator": 5, "denominator": 5, "ratio": 1.0},
                },
            },
            "shots": [
                {
                    "shot_id": 0,
                    "valid": False,
                    "quality": None,
                    "reason": "no_lines",
                    "start_timestamp_sec": 0.0,
                    "end_timestamp_sec": 4.0,
                }
            ],
            "players": [
                {
                    "player_key": "E2",
                    "team_id": 0,
                    "jersey_confidence": None,
                    "jersey_votes": 0,
                    "calibrated_frames": 0,
                    "calibration_coverage": 0.0,
                    "distance_m": None,
                    "max_speed_mps": None,
                    "sprint_count": None,
                    "sprint_distance_m": None,
                    "sprint_duration_sec": None,
                    "no_coordinates": True,
                }
            ],
            "warnings": [
                {
                    "type": "calibration_invalid",
                    "shot_id": 0,
                    "player_key": None,
                    "reason": "no_lines",
                    "time_range": {"start_timestamp_sec": 0.0, "end_timestamp_sec": 4.0},
                }
            ],
        },
    )
    _write(
        partial / "quality_report.json",
        {
            "run_id": "partial-player",
            "players": [{"player_key": "ONLY"}],
            "warnings": [],
        },
    )
    before = {"invalid": _snapshot(invalid), "partial": _snapshot(partial)}
    with _client(workspace) as client:
        bad = client.get("/quality/view", params={"path": "invalid"})
        thin = client.get("/quality/view", params={"path": "partial-player"})
    assert bad.status_code == 200
    shot = _row(bad.text, 'data-metric="calibration-shot"')
    assert 'data-ratio="0"' in shot
    assert 'data-denominator="1"' in shot
    player = _row(bad.text, 'data-player="E2"')
    assert 'data-field="team_id" data-value="0"' in player
    assert 'data-field="distance_m" data-value=""' in player
    assert 'data-credibility="not_computable"' in player
    assert 'data-field="jersey_confidence" data-value=""' in player
    assert 'data-field="jersey_votes" data-value="0"' in player
    assert 'data-field="missing_ratio" data-value=""' in player
    assert 'data-valid="false"' in bad.text
    assert 'data-quality=""' in bad.text
    assert 'href="#shot-0"' in bad.text
    assert "不可计算" in player
    only = _row(thin.text, 'data-player="ONLY"')
    assert 'data-field="distance_m" data-value=""' in only
    assert 'data-credibility="unknown"' in only
    assert 'data-field="visible_duration_sec" data-value=""' in only
    assert 'data-field="jersey_confidence" data-value=""' in only
    assert 'data-value="0"' not in only
    assert _snapshot(invalid) == before["invalid"]
    assert _snapshot(partial) == before["partial"]


def test_run_without_a_report_says_so_and_writes_nothing(tmp_path: Path):
    workspace = tmp_path / "runs"
    run_dir = workspace / "bare"
    _manifest(run_dir, "bare", "bare-match.mp4")
    (run_dir / "tracks.jsonl").write_text('{"frame_idx": 1}\n', encoding="utf-8")
    (run_dir / "report.json").write_text('{"players": []}\n', encoding="utf-8")
    before = _snapshot(run_dir)
    with _client(workspace) as client:
        page = client.get("/quality/view", params={"path": "bare"})
        listing = client.get("/quality")
    assert page.status_code == 200
    assert 'data-quality="absent"' in page.text
    assert "还没有质量报告" in page.text
    assert "不会运行质量阶段" in page.text
    assert "不会写下这两份文件" in page.text
    assert 'data-ratio' not in page.text
    assert "bare-match.mp4" in page.text
    assert "未生成" in listing.text
    assert _snapshot(run_dir) == before
    assert not (run_dir / "quality_report.json").exists()
    assert not (run_dir / "quality_report.html").exists()


def test_html_only_report_is_opened_without_inventing_numbers(tmp_path: Path):
    workspace = tmp_path / "runs"
    run_dir = workspace / "html-only"
    _manifest(run_dir, "html-only")
    (run_dir / "quality_report.html").write_text(HTML_SENTINEL, encoding="utf-8")
    before = _snapshot(run_dir)
    with _client(workspace) as client:
        page = client.get("/quality/view", params={"path": "html-only"})
        html = client.get(
            "/quality/file",
            params={"path": "html-only", "name": "quality_report.html"},
        )
    assert page.status_code == 200
    assert 'data-quality="html-only"' in page.text
    assert "quality_report.json 不在" in page.text
    assert "quality-html-sentinel" not in page.text
    assert "data-metric" not in page.text
    assert "data-value=\"0\"" not in page.text
    assert 'href="/quality/file?path=html-only&amp;name=quality_report.html"' in page.text
    assert html.status_code == 200
    assert html.text == HTML_SENTINEL
    assert _snapshot(run_dir) == before
    assert not (run_dir / "quality_report.json").exists()


def test_unreadable_and_empty_reports_do_not_become_zero(tmp_path: Path):
    workspace = tmp_path / "runs"
    broken = workspace / "broken"
    empty = workspace / "empty"
    _manifest(broken, "broken")
    _manifest(empty, "empty")
    (broken / "quality_report.json").write_text("0\n", encoding="utf-8")
    (empty / "quality_report.json").write_text("{}\n", encoding="utf-8")
    secret = tmp_path / "secret-quality.json"
    secret.write_text('{"overview": {"calibration_validity": {"shot": {"ratio": 0}}}}', encoding="utf-8")
    (workspace / "linked-json").mkdir()
    _manifest(workspace / "linked-json", "linked-json")
    (workspace / "linked-json" / "quality_report.json").symlink_to(secret)
    before = {
        "broken": _snapshot(broken),
        "empty": _snapshot(empty),
        "linked": _snapshot(workspace / "linked-json"),
    }
    with _client(workspace) as client:
        bad = client.get("/quality/view", params={"path": "broken"})
        blank = client.get("/quality/view", params={"path": "empty"})
        linked = client.get("/quality/view", params={"path": "linked-json"})
    assert 'data-quality="unreadable"' in bad.text
    assert "没有写成 0" in bad.text
    assert "data-metric" not in bad.text
    assert 'data-value="0"' not in bad.text
    assert 'data-quality="present"' in blank.text
    assert 'data-quality-overview="absent"' in blank.text
    assert 'data-players="absent"' in blank.text
    assert "data-metric" not in blank.text
    assert 'data-value="0"' not in blank.text
    assert "综合评分" not in blank.text
    assert 'data-quality="unreadable"' in linked.text
    assert "secret" not in linked.text
    assert 'data-ratio="0"' not in linked.text
    assert before["broken"] == _snapshot(broken)
    assert before["empty"] == _snapshot(empty)
    assert before["linked"] == _snapshot(workspace / "linked-json")


def test_missing_and_empty_workspace(tmp_path: Path):
    missing_path = tmp_path / "absent"
    with _client(missing_path) as client:
        missing = client.get("/quality")
        missing_view = client.get("/quality/view", params={"path": "alpha"})
    assert missing.status_code == 200
    assert "工作区目录不存在" in missing.text
    assert "0 场" not in missing.text
    assert missing_view.status_code == 404
    assert not missing_path.exists()

    with _client(tmp_path) as client:
        empty = client.get("/quality")
    assert empty.status_code == 200
    assert "还没有可以查看的运行" in empty.text
    assert "不会补写质量报告" in empty.text

    not_dir = tmp_path / "workspace-file"
    not_dir.write_text("x", encoding="utf-8")
    with _client(not_dir) as client:
        page = client.get("/quality")
    assert page.status_code == 200
    assert "工作区必须是文件夹" in page.text


def test_links_appear_only_when_a_report_file_exists(tmp_path: Path):
    workspace = tmp_path / "runs"
    ready = workspace / "ready"
    bare = workspace / "bare"
    _manifest(ready, "ready", "ready.mp4")
    _manifest(bare, "bare", "bare.mp4")
    (ready / "quality_report.json").write_text("{}\n", encoding="utf-8")
    (ready / "tracks.jsonl").write_text('{"frame_idx": 1}\n', encoding="utf-8")
    (bare / "tracks.jsonl").write_text('{"frame_idx": 1}\n', encoding="utf-8")
    (workspace / ".jobs").mkdir()
    for run_id, folder in (("ready", ready), ("bare", bare)):
        _write(
            workspace / ".jobs" / f"{run_id}.json",
            {
                "run_id": run_id,
                "status": "succeeded",
                "output_dir": str(folder.resolve()),
                "video_path": f"inbox/{run_id}.mp4",
                "started_at": "2024-05-01T03:04:05",
                "finished_at": "2024-05-01T03:14:05",
                "exit_code": 0,
            },
        )
    with _client(workspace) as client:
        library = client.get("/library")
        run_ready = client.get("/library/view", params={"path": "ready"})
        run_bare = client.get("/library/view", params={"path": "bare"})
        results = client.get("/results")
        result_ready = client.get("/results/view", params={"path": "ready"})
        result_bare = client.get("/results/view", params={"path": "bare"})
        jobs = client.get("/jobs")
        job_ready = client.get("/jobs/view", params={"id": "ready"})
        job_bare = client.get("/jobs/view", params={"id": "bare"})
    assert 'href="/quality/view?path=ready"' in library.text
    assert 'href="/quality/view?path=bare"' not in library.text
    assert "打开数据质量" in run_ready.text
    assert "打开数据质量" not in run_bare.text
    assert "即将推出" in run_bare.text
    assert "不能下载" in run_bare.text
    assert 'href="/quality/view?path=ready"' in results.text
    assert 'href="/quality/view?path=bare"' not in results.text
    assert "打开数据质量" in result_ready.text
    assert "打开数据质量" not in result_bare.text
    assert "inbox" not in jobs.text
    assert 'href="/quality/view?path=ready"' in jobs.text
    assert 'href="/quality/view?path=bare"' not in jobs.text
    assert "打开数据质量" in job_ready.text
    assert "打开数据质量" not in job_bare.text
    assert "这一页还没有接到本机网站" not in library.text


def test_quality_file_refuses_other_artifacts_and_escapes(tmp_path: Path):
    workspace = tmp_path / "runs"
    run_dir = workspace / "gamma"
    _manifest(run_dir, "gamma")
    (run_dir / "quality_report.json").write_text('{"sentinel": "quality"}\n', encoding="utf-8")
    (run_dir / "quality_report.html").write_text(HTML_SENTINEL, encoding="utf-8")
    (run_dir / "tracks.jsonl").write_text('{"frame_idx": 1}\n', encoding="utf-8")
    secret = tmp_path / "secret.txt"
    secret.write_text("do-not-show", encoding="utf-8")
    with _client(workspace) as client:
        escaped = client.get("/quality/view", params={"path": "../secret"})
        blank = client.get("/quality/view")
        missing = client.get("/quality/view", params={"path": "no-such"})
        json_file = client.get("/quality/file", params={"path": "gamma", "name": "quality_report.json"})
        tracks = client.get("/quality/file", params={"path": "gamma", "name": "tracks.jsonl"})
        outside = client.get("/quality/file", params={"path": "gamma", "name": "../secret.txt"})
        html_escape = client.get("/quality/file", params={"path": "../secret", "name": "quality_report.html"})
    assert escaped.status_code == 404
    assert "do-not-show" not in escaped.text
    assert "没有这场运行" in escaped.text
    assert blank.status_code == 404
    assert missing.status_code == 404
    assert json_file.status_code == 404
    assert "sentinel" not in json_file.text
    assert tracks.status_code == 404
    assert outside.status_code == 404
    assert "do-not-show" not in outside.text
    assert html_escape.status_code == 404
    assert secret.read_text(encoding="utf-8") == "do-not-show"


def test_browsing_does_not_rewrite_artifacts_or_call_the_quality_stage(monkeypatch, tmp_path: Path):
    def boom(*_args, **_kwargs):
        raise AssertionError("quality stage ran")

    monkeypatch.setattr("football_ai.quality.stage.build_quality_report", boom)
    monkeypatch.setattr("football_ai.quality.stage.write_quality_reports", boom)

    source = tmp_path / "broadcast-source.mp4"
    source.write_bytes(b"source-video-sentinel")
    workspace = tmp_path / "runs"
    run_dir = workspace / "gamma"
    _manifest(run_dir, "gamma", str(source))
    payloads = {
        "tracks.jsonl": '{"frame_idx": 1}\n',
        "calibration.json": '{"shots": []}\n',
        "identities.json": "[]\n",
        "report.json": '{"players": []}\n',
        "report.html": "<p>report-sentinel</p>\n",
        "quality_report.json": json.dumps(_full_report(), ensure_ascii=False),
        "quality_report.html": HTML_SENTINEL,
        "standard_tracks.jsonl": '{"objects": []}\n',
        "standard_tracks_meta.json": '{"sampling_method": "actual_frames_only"}\n',
        "standard_tracks.csv": "frame\n",
        "metrics_summary.json": '{"players": []}\n',
        "video_meta.json": '{"fps": 50}\n',
    }
    for name, body in payloads.items():
        (run_dir / name).write_text(body, encoding="utf-8")
    bare = workspace / "bare"
    _manifest(bare, "bare", str(source))
    (bare / "tracks.jsonl").write_text('{"kept": true}\n', encoding="utf-8")
    (workspace / ".jobs").mkdir()
    _write(
        workspace / ".jobs" / "gamma.json",
        {
            "run_id": "gamma",
            "status": "succeeded",
            "output_dir": str(run_dir.resolve()),
            "video_path": str(source),
            "started_at": "2024-05-01T03:04:05",
            "finished_at": "2024-05-01T03:14:05",
            "exit_code": 0,
        },
    )
    before_gamma = _snapshot(run_dir)
    before_bare = _snapshot(bare)
    names = set(before_gamma)
    with _client(workspace) as client:
        for path, params in (
            ("/", None),
            ("/library", None),
            ("/library/view", {"path": "gamma"}),
            ("/library/view", {"path": "bare"}),
            ("/quality", None),
            ("/quality/view", {"path": "gamma"}),
            ("/quality/view", {"path": "bare"}),
            ("/quality/file", {"path": "gamma", "name": "quality_report.html"}),
            ("/results", None),
            ("/results/view", {"path": "gamma"}),
            ("/jobs", None),
            ("/jobs/view", {"id": "gamma"}),
            ("/export", None),
            ("/clubs", None),
        ):
            response = client.get(path, params=params)
            assert response.status_code == 200
        export = client.get("/export")
        clubs = client.get("/clubs")
    assert "即将推出" in export.text
    assert "这一页还没有接到本机网站" in export.text
    assert "下载 JSONL、CSV 和元数据" in export.text
    assert "即将推出" in clubs.text
    assert "俱乐部、球队和名单" in clubs.text
    assert _snapshot(run_dir) == before_gamma
    assert set(_snapshot(run_dir)) == names
    assert _snapshot(bare) == before_bare
    assert not (bare / "quality_report.json").exists()
    assert not (bare / "quality_report.html").exists()
    assert source.read_bytes() == b"source-video-sentinel"
    rendered = client_text(workspace)
    assert "private" not in rendered
    assert "26379" not in rendered
    assert "source-video-sentinel" not in rendered


def client_text(workspace: Path) -> str:
    with _client(workspace) as client:
        page = client.get("/quality/view", params={"path": "gamma"})
    return page.text
