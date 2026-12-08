"""Zhecheng product shell. No GPU, no video, and no invented match data."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

pytest.importorskip("starlette")
pytest.importorskip("httpx2")

from football_ai.web.gpu import probe_local_gpu
from football_ai.web.server import create_app
from tests.local_client import open_client

PUBLIC = Path(__file__).resolve().parents[1] / "website" / "public"
PRODUCT_LINKS = (
    ("/", "仪表盘"),
    ("/analyze", "比赛分析"),
    ("/tracking", "球员追踪"),
    ("/pitch", "球场可视化"),
    ("/analytics", "数据分析"),
    ("/reports", "比赛报告"),
    ("/settings", "设置"),
    ("/library", "比赛库"),
    ("/jobs", "任务"),
    ("/results", "比赛结果"),
)


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _client(workspace: Path):
    return open_client(create_app(workspace))


def test_dashboard_keeps_real_counts_and_names_the_shell(tmp_path: Path):
    with _client(tmp_path) as client:
        page = client.get("/")
        alias = client.get("/dashboard")
    assert page.status_code == 200
    assert alias.status_code == 200
    text = page.text
    assert "哲诚" in text
    assert "仪表盘" in text
    assert "比赛工作台" in text
    assert "打开比赛库" in text
    assert "打开分析工作台" in text
    assert 'data-stat="runs">0<' in text
    assert "<form" not in text.lower()
    for href, label in PRODUCT_LINKS:
        assert f'href="{href}"' in text
        assert label in text
    head, _, tail = text.partition("即将推出")
    assert 'href="/analyze"' in head
    assert 'href="/jobs"' in head
    assert 'href="/results"' in head
    assert 'href="/quality"' in tail
    assert 'href="/clubs"' in tail
    assert "尚未实现" in text
    assert "不编造" in text


def test_product_pages_do_not_invent_a_match(tmp_path: Path):
    with _client(tmp_path) as client:
        tracking = client.get("/tracking")
        alias = client.get("/player-tracking")
        pitch = client.get("/pitch")
        analytics = client.get("/analytics")
        reports = client.get("/reports")
        settings = client.get("/settings")
    assert tracking.status_code == 200
    assert alias.status_code == 200
    assert "球员追踪" in alias.text
    assert "没有可展示的球员或速度" in tracking.text
    assert "不编造" in tracking.text
    assert "max_speed" not in tracking.text
    assert "<form" not in tracking.text.lower()
    assert "<svg" not in tracking.text.lower()
    assert pitch.status_code == 200
    assert "尚未实现" in pitch.text
    assert "不绘制假轨迹" in pitch.text
    assert "<svg" not in pitch.text.lower()
    assert "<form" not in pitch.text.lower()
    assert analytics.status_code == 200
    assert "尚未实现" in analytics.text
    assert "不是进球、跑动或速度" in analytics.text
    assert "<form" not in analytics.text.lower()
    assert reports.status_code == 200
    assert "不能下载" in reports.text
    assert "尚未实现" in reports.text
    assert "<form" not in reports.text.lower()
    assert settings.status_code == 200
    assert "127.0.0.1" in settings.text
    assert "8765" in settings.text
    assert str(tmp_path.resolve()) in settings.text
    gpu = probe_local_gpu()
    assert f'data-gpu-available="{"true" if gpu.available else "false"}"' in settings.text
    assert f'data-gpu-count="{gpu.device_count}"' in settings.text
    assert "尚未实现" not in settings.text
    assert "未连接" not in settings.text
    assert 'data-pairing="unpaired"' in settings.text
    assert "开始配对" in settings.text
    assert 'action="/settings/pair/start"' in settings.text
    assert "data-token" not in settings.text
    assert "已配对" not in settings.text
    assert "0.0.0.0" not in settings.text
    assert "不是云端账号" in settings.text
    assert "本机浏览器" in settings.text


def test_tracking_links_real_results_without_a_speed(tmp_path: Path):
    run_dir = tmp_path / "alpha"
    _write(
        run_dir / "run_manifest.json",
        {"run_id": "alpha", "video_path": "inbox/broadcast-alpha.mp4"},
    )
    (run_dir / "tracks.jsonl").write_text('{"frame_idx": 1}\n', encoding="utf-8")
    with _client(tmp_path) as client:
        page = client.get("/tracking")
        pitch = client.get("/pitch-visualization")
        reports = client.get("/match-reports")
    assert page.status_code == 200
    assert "broadcast-alpha.mp4" in page.text
    assert "inbox" not in page.text
    assert 'href="/results/view?path=alpha#physical"' in page.text
    assert 'href="/results/view?path=alpha#tracks"' in page.text
    assert "max_speed" not in page.text
    assert "7.2" not in page.text
    assert pitch.status_code == 200
    assert 'href="/results/view?path=alpha#heatmaps"' in pitch.text
    assert "<svg" not in pitch.text.lower()
    assert reports.status_code == 200
    assert "report.json" in reports.text
    assert "未生成" in reports.text


def test_match_analysis_alias_is_the_existing_workbench(tmp_path: Path):
    with _client(tmp_path) as client:
        page = client.get("/match-analysis")
    assert page.status_code == 200
    assert "分析工作台" in page.text
    assert "比赛分析" in page.text
    assert "开始分析" in page.text
    assert 'type="file"' not in page.text


def test_brand_site_is_static_and_opens_only_the_local_workbench():
    pages = sorted(PUBLIC.glob("*.html"))
    names = {page.name for page in pages}
    assert names >= {
        "index.html",
        "product.html",
        "technology.html",
        "solutions.html",
        "about.html",
        "start.html",
        "download.html",
    }
    for page in pages:
        text = page.read_text(encoding="utf-8")
        lowered = text.lower()
        assert "localhost" not in lowered
        assert "0.0.0.0" not in lowered
        assert "127.0.0.1:8765" in text
        for match in re.findall(r"https?://[^\s\"'<]+", text, flags=re.I):
            allowed = match.startswith("http://127.0.0.1:8765") or match.startswith(
                ("https://commons.wikimedia.org/", "https://creativecommons.org/licenses/")
            )
            assert allowed, f"{page.name} -> {match}"
        assert 'href="css/site.css"' in text or "href='css/site.css'" in text
    download = (PUBLIC / "download.html").read_text(encoding="utf-8")
    assert "尚未提供" in download
    assert ".exe" not in download.lower()
    assert ".msi" not in download.lower()
    binaries = (
        list(PUBLIC.rglob("*.exe"))
        + list(PUBLIC.rglob("*.msi"))
        + list(PUBLIC.rglob("*.zip"))
        + list(PUBLIC.rglob("*.dmg"))
    )
    assert binaries == []
    brand = (PUBLIC / "brand.js").read_text(encoding="utf-8")
    assert "哲诚" in brand
    assert "http://" not in brand
    assert "https://" not in brand
    assert "localhost" not in brand.lower()
    assert "/api/local" not in brand
    for page in pages:
        assert "/api/local" not in page.read_text(encoding="utf-8")
    css = (PUBLIC / "css" / "site.css").read_text(encoding="utf-8")
    assert "#0A0A0A" in css
    assert "#C0C5CE" in css
