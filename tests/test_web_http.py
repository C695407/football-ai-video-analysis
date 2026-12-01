"""HTTP routes for the local workbench. No GPU and no real video."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("starlette")
pytest.importorskip("httpx2")

from starlette.testclient import TestClient

from football_ai.web.server import create_app


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _client(workspace: Path) -> TestClient:
    return TestClient(create_app(workspace))


def test_homepage_and_nav_for_an_empty_workspace(tmp_path: Path):
    with _client(tmp_path) as client:
        page = client.get("/")
    assert page.status_code == 200
    text = page.text
    assert "比赛工作台" in text
    assert "打开比赛库" in text
    assert "这台电脑" in text
    assert 'href="/library"' in text
    assert "即将推出" in text
    assert "俱乐部" in text
    assert 'data-stat="runs">0<' in text
    assert "<form" not in text.lower()


def test_missing_workspace_does_not_show_zero(tmp_path: Path):
    with _client(tmp_path / "absent") as client:
        page = client.get("/")
        library = client.get("/library")
    assert page.status_code == 200
    assert 'data-stat="runs">—<' in page.text
    assert 'data-stat="quality">—<' in page.text
    assert 'data-stat="export">—<' in page.text
    assert "工作区目录不存在" in library.text
    assert "0 场" not in library.text


def test_library_empty_state(tmp_path: Path):
    with _client(tmp_path) as client:
        page = client.get("/library")
    assert page.status_code == 200
    assert "还没有分析运行" in page.text
    assert "run_manifest.json" in page.text
    assert "不会启动分析" in page.text


def test_library_lists_a_fake_run_without_inventing_a_sample_rate(tmp_path: Path):
    run_dir = tmp_path / "season" / "alpha"
    _write(
        run_dir / "run_manifest.json",
        {
            "run_id": "alpha",
            "created_at": "2024-05-01T03:04:05",
            "video_path": "inbox/broadcast-alpha.mp4",
            "window": {
                "start_sec": 12.5,
                "duration_sec": None,
                "effective_start_sec": 12.5,
                "effective_duration_sec": 30,
            },
            "stages": [{"name": "detect", "status": "succeeded"}],
        },
    )
    (run_dir / "quality_report.json").write_text("{}\n", encoding="utf-8")
    (run_dir / "quality_report.html").write_text("<p>quality</p>\n", encoding="utf-8")
    (run_dir / "standard_tracks.jsonl").write_text('{"sampling_rate": 10}\n', encoding="utf-8")
    _write(
        run_dir / "standard_tracks_meta.json",
        {"sampling_method": "actual_frames_only", "sampling_rate": 15, "sampling_rate_unit": "Hz"},
    )
    (run_dir / "standard_tracks.csv").write_text("frame\n", encoding="utf-8")
    _write(run_dir / "video_meta.json", {"fps": 50})
    (run_dir / "tracks.jsonl").write_text('{"fps": 10}\n', encoding="utf-8")

    bare = tmp_path / "beta"
    _write(bare / "run_manifest.json", {"run_id": "<beta>"})

    with _client(tmp_path) as client:
        library = client.get("/library")
        detail = client.get("/library/view", params={"path": "season/alpha"})
        home = client.get("/")
    assert library.status_code == 200
    assert "broadcast-alpha.mp4" in library.text
    assert "inbox" not in library.text
    assert "从 12.5 秒起，直到视频结束" in library.text
    assert "方式 actual_frames_only，采样率 15 Hz" in library.text
    assert "10 FPS" not in library.text
    assert "10 Hz" not in library.text
    assert "采样率 0" not in library.text
    assert "&lt;beta&gt;" in library.text
    assert "<beta>" not in library.text

    assert detail.status_code == 200
    assert "容器，不是分析采样率" in detail.text
    assert ">50<" in detail.text
    assert "已完成" in detail.text
    assert "即将推出" in detail.text
    assert "不能播放标注视频" in detail.text
    assert "打开质量报告" in detail.text
    assert "standard_tracks.csv" in detail.text
    assert "<form" not in detail.text.lower()
    assert "alpha" in home.text
    assert 'data-stat="runs">2<' in home.text
    assert 'data-stat="quality">1<' in home.text
    assert 'data-stat="export">1<' in home.text


def test_unknown_routes_and_missing_runs_are_404(tmp_path: Path):
    _write(tmp_path / "alpha" / "run_manifest.json", {"run_id": "alpha"})
    with _client(tmp_path) as client:
        missing_page = client.get("/no-such-page")
        missing_run = client.get("/library/view", params={"path": "no-such-run"})
        escaped = client.get("/library/view", params={"path": "../secret"})
        blank = client.get("/library/view")
    assert missing_page.status_code == 404
    assert "没有这个页面" in missing_page.text
    assert "比赛库" in missing_page.text
    assert missing_run.status_code == 404
    assert "没有这场运行" in missing_run.text
    assert "secret" not in missing_run.text
    assert escaped.status_code == 404
    assert blank.status_code == 404


def test_browsing_does_not_rewrite_run_files(tmp_path: Path):
    run_dir = tmp_path / "alpha"
    _write(
        run_dir / "run_manifest.json",
        {"run_id": "alpha", "video_path": "broadcast-alpha.mp4", "window": {"start_sec": 0, "duration_sec": None}},
    )
    payloads = {
        "tracks.jsonl": '{"frame_idx": 1}\n',
        "calibration.json": '{"shots": []}\n',
        "report.json": '{"players": []}\n',
        "report.html": "<p>report-sentinel</p>\n",
        "quality_report.json": '{"sentinel": "quality"}\n',
        "quality_report.html": "<p>quality-sentinel</p>\n",
        "standard_tracks.jsonl": '{"objects": []}\n',
        "standard_tracks_meta.json": '{"sampling_method": "actual_frames_only", "sampling_rate": 15}\n',
        "standard_tracks.csv": "frame\n",
    }
    for name, body in payloads.items():
        (run_dir / name).write_text(body, encoding="utf-8")
    before = {name: (run_dir / name).read_bytes() for name in ("run_manifest.json", *payloads)}
    with _client(tmp_path) as client:
        assert client.get("/").status_code == 200
        assert client.get("/library").status_code == 200
        assert client.get("/library/view", params={"path": "alpha"}).status_code == 200
        assert client.get("/quality").status_code == 200
        assert client.get("/quality/view", params={"path": "alpha"}).status_code == 200
        assert client.get("/export").status_code == 200
        downloaded = client.get("/files", params={"path": "alpha", "name": "standard_tracks.csv"})
        assert downloaded.status_code == 200
        assert downloaded.content == (run_dir / "standard_tracks.csv").read_bytes()
    after = {name: (run_dir / name).read_bytes() for name in before}
    assert after == before


def test_later_sections_are_placeholders(tmp_path: Path):
    expected = {
        "/analyze": "选择一部转播视频",
        "/jobs": "查看分析进度",
        "/results": "球场轨迹",
        "/clubs": "俱乐部、球队和名单",
    }
    with _client(tmp_path) as client:
        for path, lead in expected.items():
            page = client.get(path)
            assert page.status_code == 200
            assert "即将推出" in page.text
            assert lead in page.text
            assert "<form" not in page.text.lower()
            assert "开始分析" not in page.text


def test_quality_page_copies_ratios_and_keeps_nulls_unknown(tmp_path: Path):
    run_dir = tmp_path / "alpha"
    _write(run_dir / "run_manifest.json", {"run_id": "alpha", "video_path": "broadcast-alpha.mp4"})
    _write(
        run_dir / "quality_report.json",
        {
            "run_id": "alpha",
            "overview": {
                "calibration_validity": {
                    "shot": {"numerator": 1, "denominator": 2, "ratio": 0.5},
                    "frame": {"numerator": 0, "denominator": 4, "ratio": 0.0},
                    "point": {"numerator": None, "denominator": 0, "ratio": None},
                },
                "jersey": {"status": "not_run", "backend_used": "noop", "average_confidence": None},
            },
            "warnings": [{"type": "jersey_unknown", "player_key": "home-7"}],
        },
    )
    (run_dir / "quality_report.html").write_text("<p>quality-sentinel</p>\n", encoding="utf-8")
    before = (run_dir / "quality_report.json").read_bytes()
    with _client(tmp_path) as client:
        listing = client.get("/quality")
        page = client.get("/quality/view", params={"path": "alpha"})
        html = client.get("/files", params={"path": "alpha", "name": "quality_report.html"})
        missing = client.get("/quality/view", params={"path": "../secret"})
    assert listing.status_code == 200
    assert "不会补写" in listing.text or "不重新计算" in listing.text
    assert page.status_code == 200
    assert 'data-ratio="标定有效率（镜头）">0.5<' in page.text
    assert 'data-ratio="标定有效率（帧）">0<' in page.text
    assert 'data-ratio="标定有效率（点）">未知<' in page.text
    assert "平均置信度 0" not in page.text
    assert "置信度未知" in page.text
    assert "号码未知" in page.text
    assert "球员 home-7" in page.text
    assert "不合成一个总分" in page.text
    assert "quality-sentinel" not in page.text
    assert html.status_code == 200
    assert html.content == b"<p>quality-sentinel</p>\n"
    assert "inline" in html.headers["content-disposition"]
    assert missing.status_code == 404
    assert "secret" not in missing.text
    assert (run_dir / "quality_report.json").read_bytes() == before


def test_export_downloads_existing_tracks_and_refuses_other_files(tmp_path: Path):
    run_dir = tmp_path / "alpha"
    _write(run_dir / "run_manifest.json", {"run_id": "alpha"})
    body = b"frame,x\n1,\n"
    (run_dir / "standard_tracks.csv").write_bytes(body)
    outside = tmp_path / "secret.txt"
    outside.write_text("secret-bytes", encoding="utf-8")
    (run_dir / "standard_tracks.jsonl").symlink_to(outside)
    with _client(tmp_path) as client:
        page = client.get("/export")
        csv_file = client.get("/files", params={"path": "alpha", "name": "standard_tracks.csv"})
        linked = client.get("/files", params={"path": "alpha", "name": "standard_tracks.jsonl"})
        report = client.get("/files", params={"path": "alpha", "name": "report.json"})
        escaped = client.get("/files", params={"path": "alpha", "name": "../secret.txt"})
    assert page.status_code == 200
    assert "未导出" in page.text or "未生成" in page.text
    assert "10 FPS" not in page.text
    assert "采样率 0" not in page.text
    assert csv_file.status_code == 200
    assert csv_file.content == body
    assert "attachment" in csv_file.headers["content-disposition"]
    assert linked.status_code == 404
    assert b"secret-bytes" not in linked.content
    assert report.status_code == 404
    assert escaped.status_code == 404
    assert outside.read_text(encoding="utf-8") == "secret-bytes"
