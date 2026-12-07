"""Match results page. Fixture artifacts only: no GPU and no broadcast video."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

pytest.importorskip("starlette")
pytest.importorskip("httpx2")

from starlette.testclient import TestClient

from football_ai.web.results import center_xy, load_result
from football_ai.web.server import create_app

PNG_OVERVIEW = b"PNG-SENTINEL-OVERVIEW"
PNG_PLAYER = b"PNG-SENTINEL-PLAYER"
VIDEO_BYTES = b"VIDEO-SENTINEL"


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _client(workspace: Path) -> TestClient:
    return TestClient(create_app(workspace))


def _box(
    track_id: int,
    *,
    class_name: str = "player",
    pitch_x: object = None,
    pitch_y: object = None,
    include_pitch: bool = True,
    source: str | None = None,
    is_detected: bool | None = None,
    player_key: str | None = None,
) -> dict[str, object]:
    box: dict[str, object] = {
        "track_id": track_id,
        "entity_id": track_id,
        "class_name": class_name,
        "team_id": 0,
        "bbox_xyxy": [10.0, 20.0, 40.0, 80.0],
        "confidence": 0.9,
    }
    if player_key is not None:
        box["player_key"] = player_key
    if include_pitch:
        box["pitch_x_m"] = pitch_x
        box["pitch_y_m"] = pitch_y
    if source is not None:
        box["source"] = source
    if is_detected is not None:
        box["is_detected"] = is_detected
    return box


def _frame(frame_idx: int, tracks: list[dict[str, object]]) -> dict[str, object]:
    return {
        "frame_idx": frame_idx,
        "timestamp_sec": frame_idx / 10,
        "shot_id": 0,
        "tracks": tracks,
    }


def _seed_run(root: Path, *, annotated: bool = False, video_path: str | None = None) -> Path:
    run_dir = root / "alpha"
    run_dir.mkdir(parents=True)
    _write(
        run_dir / "run_manifest.json",
        {
            "run_id": "alpha",
            "created_at": "2024-05-01T03:04:05",
            "video_path": video_path or str(root.parent / "broadcast-source.mp4"),
            "window": {"start_sec": 12.5, "duration_sec": 30},
            "stages": [{"name": "metrics", "status": "succeeded"}],
        },
    )
    frames = [
        _frame(1, [_box(1, pitch_x=None, pitch_y=None, player_key="E1")]),
        _frame(2, [_box(2, pitch_x=10, pitch_y=None, player_key="E2")]),
        _frame(3, [_box(3, pitch_x=10, pitch_y=90, player_key="E3")]),
        _frame(4, [_box(4, pitch_x=80, pitch_y=10, player_key="E4")]),
        _frame(5, [_box(5, pitch_x=50, pitch_y=30, player_key="E5")]),
        _frame(6, [_box(6, pitch_x=0, pitch_y=0, player_key="E6")]),
        _frame(
            7,
            [
                _box(
                    7,
                    pitch_x=70,
                    pitch_y=40,
                    source="inferred",
                    is_detected=False,
                    player_key="E7",
                )
            ],
        ),
        _frame(8, [_box(8, pitch_x="0", pitch_y="0", player_key="E8")]),
    ]
    (run_dir / "tracks.jsonl").write_text(
        "".join(json.dumps(frame, ensure_ascii=False) + "\n" for frame in frames),
        encoding="utf-8",
    )
    _write(
        run_dir / "calibration.json",
        {"pitch_length_m": 100, "pitch_width_m": 60, "distance_unit": "m", "shots": []},
    )
    _write(
        run_dir / "metrics_summary.json",
        {
            "distance_unit": "m",
            "speed_unit": "m/s",
            "players": [
                {
                    "track_id": 1,
                    "team": "0",
                    "jersey_number": "10",
                    "player_key": "T0-#10",
                    "entity_id": 1,
                    "distance_m": 12.5,
                    "max_speed_mps": 7.2,
                    "sprint_count": 0,
                    "sprint_distance_m": 0,
                    "sprint_duration_sec": 0,
                },
                {
                    "track_id": 2,
                    "team": None,
                    "jersey_number": None,
                    "player_key": "E2",
                    "entity_id": 2,
                    "distance_m": None,
                    "max_speed_mps": None,
                    "sprint_count": None,
                    "sprint_distance_m": None,
                    "sprint_duration_sec": None,
                },
            ],
        },
    )
    (run_dir / "players_summary.csv").write_text(
        "track_id,team,jersey_number,distance_m,max_speed_mps,sprint_count,player_key,entity_id,sprint_distance_m,sprint_duration_sec\n"
        "9,,10,99.9,1,1,FROM-CSV,9,1,1\n",
        encoding="utf-8",
    )
    _write(
        run_dir / "report.json",
        {
            "pitch_length_m": 100,
            "pitch_width_m": 60,
            "distance_unit": "m",
            "speed_unit": "m/s",
            "players": [
                {
                    "track_id": 8,
                    "player_key": "FROM-REPORT",
                    "distance_m": None,
                    "max_speed_mps": None,
                    "sprint_count": None,
                    "sprint_distance_m": None,
                    "sprint_duration_sec": None,
                }
            ],
            "totals": {
                "distance_m": None,
                "max_speed_mps": None,
                "sprint_count": None,
                "sprint_distance_m": None,
                "sprint_duration_sec": None,
            },
        },
    )
    (run_dir / "report.html").write_text("<p>report-sentinel</p>\n", encoding="utf-8")
    (run_dir / "quality_report.json").write_text('{"sentinel": "quality"}\n', encoding="utf-8")
    (run_dir / "quality_report.html").write_text("<p>quality-sentinel</p>\n", encoding="utf-8")
    (run_dir / "standard_tracks.jsonl").write_text('{"objects": []}\n', encoding="utf-8")
    (run_dir / "standard_tracks_meta.json").write_text(
        '{"sampling_method": "actual_frames_only", "sampling_rate": 15}\n',
        encoding="utf-8",
    )
    (run_dir / "standard_tracks.csv").write_text("frame\n", encoding="utf-8")
    (run_dir / "identities.json").write_text("[]\n", encoding="utf-8")
    heatmaps = run_dir / "heatmaps"
    heatmaps.mkdir()
    (heatmaps / "overview.png").write_bytes(PNG_OVERVIEW)
    (heatmaps / "player_E2.png").write_bytes(PNG_PLAYER)
    (heatmaps / "grids.json").write_text('{"counts": {}}\n', encoding="utf-8")
    _write(
        heatmaps / "index.json",
        {
            "plane": "pitch_meters",
            "distance_unit": "m",
            "pitch_length_m": 100,
            "pitch_width_m": 60,
            "heatmaps": [
                {"name": "overview", "path": "heatmaps/overview.png", "kind": "overview"},
                {"name": "player_E2", "path": "heatmaps/player_E2.png", "kind": "player", "player_key": "E2"},
                {"name": "missing", "path": "heatmaps/missing.png", "kind": "player"},
            ],
        },
    )
    if annotated:
        (run_dir / "annotated_tracks.mp4").write_bytes(VIDEO_BYTES)
    return run_dir


def _snapshot(root: Path) -> dict[str, tuple[int, bytes]]:
    found: dict[str, tuple[int, bytes]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        stat = path.stat()
        found[str(path.relative_to(root))] = (stat.st_mtime_ns, path.read_bytes())
    return found


def _row(html: str, marker: str) -> str:
    assert marker in html
    return html.split(marker, 1)[1].split("</tr>", 1)[0]


def test_center_xy_keeps_null_and_does_not_clip_or_flip():
    assert center_xy(None, 0, 100, 60) == (None, None)
    assert center_xy(0, None, 100, 60) == (None, None)
    assert center_xy(None, None, 100, 60) == (None, None)
    assert center_xy(10, 20, None, 60) == (None, None)
    assert center_xy(10, 20, 100, None) == (None, None)
    assert center_xy(10, 90, 100, 60) == (-40.0, 60.0)
    assert center_xy(80, 10, 100, 60) == (30.0, -20.0)
    assert center_xy(50, 30, 100, 60) == (0.0, 0.0)
    assert center_xy(0, 0, 100, 60) == (-50.0, -30.0)


def test_missing_pitch_size_does_not_assume_a_standard_pitch(tmp_path: Path):
    run_dir = tmp_path / "alpha"
    run_dir.mkdir()
    (run_dir / "tracks.jsonl").write_text(
        json.dumps(_frame(1, [_box(1, pitch_x=10, pitch_y=20)])) + "\n",
        encoding="utf-8",
    )
    loaded = load_result(run_dir, relative_path="alpha")
    assert loaded["pitch_known"] is False
    point = loaded["points"][0]
    assert point["pitch_x"]["value"] == "10"
    assert point["pitch_y"]["value"] == "20"
    assert point["x"]["value"] == ""
    assert point["y"]["value"] == ""
    assert point["source"] == "detected"


def test_results_list_and_detail_render_artifacts(tmp_path: Path):
    hidden = tmp_path / "private-inbox"
    hidden.mkdir()
    source = hidden / "broadcast-source.mp4"
    source.write_bytes(b"source-video-sentinel")
    workspace = tmp_path / "runs"
    workspace.mkdir()
    _seed_run(workspace, video_path=str(source))
    (workspace / ".jobs").mkdir()
    (workspace / ".jobs" / "alpha.json").write_text(
        json.dumps(
            {
                "run_id": "alpha",
                "status": "succeeded",
                "output_dir": str((workspace / "alpha").resolve()),
                "video_path": "inbox/broadcast-alpha.mp4",
                "started_at": "2024-05-01T03:04:05",
                "finished_at": "2024-05-01T03:14:05",
                "exit_code": 0,
                "duration_sec": None,
                "max_frames": None,
                "start_sec": None,
            }
        ),
        encoding="utf-8",
    )

    with _client(workspace) as client:
        listing = client.get("/results")
        detail = client.get("/results/view", params={"path": "alpha"})
        overview = client.get(
            "/results/media",
            params={"path": "alpha", "name": "heatmaps/overview.png"},
        )
        player = client.get(
            "/results/media",
            params={"path": "alpha", "name": "heatmaps/player_E2.png"},
        )
        library = client.get("/library")
        run_page = client.get("/library/view", params={"path": "alpha"})
        jobs = client.get("/jobs")
        job = client.get("/jobs/view", params={"id": "alpha"})
        quality = client.get("/quality")
        export = client.get("/export")
        clubs = client.get("/clubs")

    assert listing.status_code == 200
    assert "比赛结果" in listing.text
    assert "alpha" in listing.text
    assert 'href="/results/view?path=alpha"' in listing.text
    assert "即将推出" in listing.text
    assert "这一页还没有接到本机网站" not in listing.text
    assert "<form" not in listing.text.lower()
    assert "broadcast-source.mp4" in listing.text
    assert "private-inbox" not in listing.text
    assert "inbox" not in listing.text

    assert detail.status_code == 200
    text = detail.text
    assert "球场轨迹" in text
    assert "x = pitch_x_m - pitch_length_m/2" in text
    assert "y = pitch_y_m - pitch_width_m/2" in text
    assert "米/秒" in text
    assert "metrics_summary.json" in text
    assert "FROM-REPORT" not in text
    assert "FROM-CSV" not in text
    assert "99.9" not in text
    assert "report-sentinel" not in text
    assert "quality-sentinel" not in text
    assert "broadcast-source.mp4" in text
    assert "private-inbox" not in text

    measured = _row(text, 'data-player="T0-#10"')
    assert 'data-field="distance_m" data-value="12.5"' in measured
    assert 'data-field="max_speed_mps" data-value="7.2"' in measured
    assert 'data-field="sprint_count" data-value="0"' in measured
    unknown = _row(text, 'data-player="E2"')
    assert 'data-field="distance_m" data-value=""' in unknown
    assert 'data-field="max_speed_mps" data-value=""' in unknown
    assert 'data-field="sprint_count" data-value=""' in unknown
    assert 'data-field="sprint_distance_m" data-value=""' in unknown
    assert ">0<" not in unknown
    assert "距离 —" in text
    assert "距离 0" not in text

    assert 'data-source="detected" data-pitch-x="" data-pitch-y="" data-x="" data-y=""' in text
    assert 'data-source="detected" data-pitch-x="10" data-pitch-y="" data-x="" data-y=""' in text
    assert 'data-source="detected" data-pitch-x="10" data-pitch-y="90" data-x="-40" data-y="60"' in text
    assert 'data-source="detected" data-pitch-x="80" data-pitch-y="10" data-x="30" data-y="-20"' in text
    assert 'data-source="detected" data-pitch-x="50" data-pitch-y="30" data-x="0" data-y="0"' in text
    assert 'data-source="detected" data-pitch-x="0" data-pitch-y="0" data-x="-50" data-y="-30"' in text
    assert text.count('data-pitch-x="0" data-pitch-y="0"') == 1
    assert 'data-y="30"' not in text
    inferred = _row(text, '<tr data-source="inferred"')
    assert "推断" in inferred
    assert "检测" not in inferred
    assert 'data-x="20"' in inferred
    assert 'data-y="10"' in inferred

    near = re.search(r'cy="([0-9.]+)"[^>]*data-y="-20"', text)
    far = re.search(r'cy="([0-9.]+)"[^>]*data-y="10"', text)
    assert near is not None and far is not None
    assert float(far.group(1)) < float(near.group(1))

    assert 'src="/results/media?path=alpha&amp;name=heatmaps/overview.png"' in text or (
        'src="/results/media?path=alpha&name=heatmaps/overview.png"' in text
    )
    assert "全场热力图" in text
    assert 'data-heatmap="missing"' in text
    assert "没有重新生成" in text
    assert overview.status_code == 200
    assert overview.content == PNG_OVERVIEW
    assert overview.headers["content-type"].startswith("image/png")
    assert player.status_code == 200
    assert player.content == PNG_PLAYER

    assert 'data-annotated="missing"' in text
    assert "没有生成标注视频" in text
    assert "<video" not in text.lower()
    assert not (workspace / "alpha" / "annotated_tracks.mp4").exists()
    assert not (workspace / "alpha" / "annotated_pitch.mp4").exists()

    assert 'href="/results/view?path=alpha"' in library.text
    assert "打开比赛结果" in run_page.text
    assert "即将推出" in run_page.text
    assert "不能下载" in run_page.text
    assert 'href="/results/view?path=alpha"' in jobs.text
    assert "打开比赛结果" in job.text
    assert "inbox" not in jobs.text

    for page in (export, clubs):
        assert page.status_code == 200
        assert "即将推出" in page.text
        assert "这一页还没有接到本机网站" in page.text
    assert quality.status_code == 200
    assert "数据质量" in quality.text
    assert "质量报告" in quality.text
    assert "这一页还没有接到本机网站" not in quality.text
    assert 'href="/quality/view?path=alpha"' in quality.text
    assert "下载 JSONL、CSV 和元数据" in export.text
    assert "俱乐部、球队和名单" in clubs.text
    assert source.read_bytes() == b"source-video-sentinel"


def test_annotated_video_is_played_only_when_the_file_exists(tmp_path: Path):
    workspace = tmp_path / "runs"
    workspace.mkdir()
    run_dir = _seed_run(workspace, annotated=True)
    before = _snapshot(run_dir)
    with _client(workspace) as client:
        page = client.get("/results/view", params={"path": "alpha"})
        media = client.get(
            "/results/media",
            params={"path": "alpha", "name": "annotated_tracks.mp4"},
        )
        rejected = client.get(
            "/results/media",
            params={"path": "alpha", "name": "annotated_pitch.mp4"},
        )
    assert page.status_code == 200
    assert 'data-annotated="present"' in page.text
    assert "annotated_tracks.mp4" in page.text
    assert "<video" in page.text.lower()
    assert "没有生成标注视频" not in page.text
    assert media.status_code == 200
    assert media.content == VIDEO_BYTES
    assert media.headers["content-type"].startswith("video/mp4")
    assert rejected.status_code == 404
    assert _snapshot(run_dir) == before
    assert not (run_dir / "annotated_pitch.mp4").exists()


def test_results_media_refuses_exports_and_path_escape(tmp_path: Path):
    workspace = tmp_path / "runs"
    workspace.mkdir()
    run_dir = _seed_run(workspace)
    secret = tmp_path / "secret.txt"
    secret.write_bytes(b"do-not-show")
    stray = run_dir / "heatmaps" / "stray.png"
    stray.write_bytes(b"not-in-index")
    with _client(workspace) as client:
        escaped = client.get("/results/media", params={"path": "alpha", "name": "../secret.txt"})
        export = client.get("/results/media", params={"path": "alpha", "name": "standard_tracks.jsonl"})
        quality = client.get("/results/media", params={"path": "alpha", "name": "quality_report.json"})
        tracks = client.get("/results/media", params={"path": "alpha", "name": "tracks.jsonl"})
        grids = client.get("/results/media", params={"path": "alpha", "name": "heatmaps/grids.json"})
        stray_page = client.get("/results/media", params={"path": "alpha", "name": "heatmaps/stray.png"})
        missing_run = client.get("/results/view", params={"path": "../secret"})
        blank = client.get("/results/view")
    assert escaped.status_code == 404
    assert "do-not-show" not in escaped.text
    assert "secret" not in escaped.text
    assert export.status_code == 404
    assert quality.status_code == 404
    assert tracks.status_code == 404
    assert grids.status_code == 404
    assert stray_page.status_code == 404
    assert missing_run.status_code == 404
    assert "没有这场运行" in missing_run.text
    assert blank.status_code == 404
    assert secret.read_bytes() == b"do-not-show"


def test_browsing_results_does_not_rewrite_run_artifacts(tmp_path: Path):
    source = tmp_path / "broadcast-source.mp4"
    source.write_bytes(b"source-video-sentinel")
    workspace = tmp_path / "runs"
    workspace.mkdir()
    run_dir = _seed_run(workspace)
    before = _snapshot(run_dir)
    names = set(before)
    with _client(workspace) as client:
        assert client.get("/").status_code == 200
        assert client.get("/results").status_code == 200
        assert client.get("/results/view", params={"path": "alpha"}).status_code == 200
        assert (
            client.get(
                "/results/media",
                params={"path": "alpha", "name": "heatmaps/overview.png"},
            ).status_code
            == 200
        )
        assert client.get("/library").status_code == 200
        assert client.get("/library/view", params={"path": "alpha"}).status_code == 200
        assert client.get("/quality").status_code == 200
        assert client.get("/export").status_code == 200
        assert client.get("/clubs").status_code == 200
    after = _snapshot(run_dir)
    assert after == before
    assert set(after) == names
    assert source.read_bytes() == b"source-video-sentinel"
    assert not any(name.endswith(".mp4") for name in after)


def test_empty_and_missing_workspace_do_not_invent_a_result(tmp_path: Path):
    with _client(tmp_path / "absent") as client:
        missing = client.get("/results")
    assert missing.status_code == 200
    assert "工作区目录不存在" in missing.text
    assert "0 场" not in missing.text
    with _client(tmp_path) as client:
        empty = client.get("/results")
    assert empty.status_code == 200
    assert "还没有可以查看的比赛结果" in empty.text
    assert "<video" not in empty.text.lower()


def test_csv_fallback_keeps_blank_cells_empty(tmp_path: Path):
    run_dir = tmp_path / "beta"
    run_dir.mkdir()
    (run_dir / "players_summary.csv").write_text(
        "track_id,team,jersey_number,distance_m,max_speed_mps,sprint_count,player_key,entity_id,sprint_distance_m,sprint_duration_sec\n"
        "3,,, ,,,E3,3,,\n"
        "4,1,7,3.5,1.25,0,T1-#7,4,0,0\n",
        encoding="utf-8",
    )
    loaded = load_result(run_dir, relative_path="beta")
    assert loaded["physical_source"] == "players_summary.csv"
    by_key = {player["key"]: player for player in loaded["players"]}
    assert by_key["E3"]["distance_m"]["value"] == ""
    assert by_key["E3"]["max_speed_mps"]["value"] == ""
    assert by_key["E3"]["sprint_count"]["value"] == ""
    assert by_key["T1-#7"]["distance_m"]["value"] == "3.5"
    assert by_key["T1-#7"]["sprint_count"]["value"] == "0"
