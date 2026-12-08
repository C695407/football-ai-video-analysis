"""Host allowlist and the local status endpoint. No GPU and no video."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("starlette")
pytest.importorskip("httpx2")

from football_ai.web.local_auth import (
    host_header_allowed,
    origin_value_allowed,
    request_origin_allowed,
)
from football_ai.web.server import create_app
from tests.local_client import LOCAL_ORIGIN, open_client

PAGES = ("/", "/library", "/analyze", "/jobs", "/results", "/settings", "/tracking")


def test_loopback_names_match_the_default_bind():
    for header in ("127.0.0.1:8765", "localhost:8765", "[::1]:8765", "LOCALHOST:8765"):
        assert host_header_allowed(header, bind_host="127.0.0.1", port=8765)
    assert not host_header_allowed("evil.example:8765", bind_host="127.0.0.1", port=8765)
    assert not host_header_allowed("127.0.0.1.evil.example:8765", bind_host="127.0.0.1", port=8765)
    assert not host_header_allowed("127.0.0.1:8766", bind_host="127.0.0.1", port=8765)
    assert not host_header_allowed("127.0.0.1", bind_host="127.0.0.1", port=8765)
    assert not host_header_allowed("127.0.0.1:8765", bind_host="127.0.0.1", port=80)
    assert not host_header_allowed("evil.example", bind_host="0.0.0.0", port=8765)
    assert host_header_allowed("127.0.0.1:9000", bind_host="0.0.0.0", port=9000)
    assert host_header_allowed("192.0.2.10:8765", bind_host="192.0.2.10", port=8765)
    assert not host_header_allowed("127.0.0.1:8765", bind_host="192.0.2.10", port=8765)
    assert not host_header_allowed("127.0.0.1:8765\r\n", bind_host="127.0.0.1", port=8765)


def test_origin_helper_accepts_only_the_bind():
    assert origin_value_allowed("http://127.0.0.1:8765", bind_host="127.0.0.1", port=8765)
    assert origin_value_allowed("http://localhost:8765/settings", bind_host="127.0.0.1", port=8765)
    assert origin_value_allowed("http://[::1]:8765", bind_host="localhost", port=8765)
    assert not origin_value_allowed("https://127.0.0.1:8765", bind_host="127.0.0.1", port=8765)
    assert not origin_value_allowed("http://evil.example", bind_host="127.0.0.1", port=8765)
    assert not origin_value_allowed("null", bind_host="127.0.0.1", port=8765)
    assert not origin_value_allowed("http://127.0.0.1:9999", bind_host="127.0.0.1", port=8765)
    assert request_origin_allowed(
        "http://evil.example",
        "http://127.0.0.1:8765/settings",
        origin_present=True,
        referer_present=True,
        bind_host="127.0.0.1",
        port=8765,
    ) is False
    assert request_origin_allowed(
        None,
        "http://127.0.0.1:8765/analyze",
        origin_present=False,
        referer_present=True,
        bind_host="127.0.0.1",
        port=8765,
    )
    assert request_origin_allowed(
        None,
        None,
        origin_present=False,
        referer_present=False,
        bind_host="127.0.0.1",
        port=8765,
    ) is False


def test_status_reports_the_bind_without_secrets(tmp_path: Path):
    app = create_app(tmp_path, host="127.0.0.1", port=8765)
    with open_client(app) as client:
        status = client.get("/api/local/status")
        page = client.get("/settings")
    assert status.status_code == 200
    payload = status.json()
    assert payload == {
        "ok": True,
        "listen_host": "127.0.0.1",
        "listen_port": 8765,
        "workspace": str(tmp_path.resolve()),
        "pairing_state": "unpaired",
        "session": False,
        "gpu": "not_implemented",
        "runtime": "local",
    }
    assert "token" not in payload
    assert "csrf" not in payload
    assert status.headers["cache-control"] == "no-store"
    assert page.status_code == 200
    assert 'data-listen-host>127.0.0.1<' in page.text
    assert 'data-listen-port>8765<' in page.text
    assert 'data-pairing="unpaired"' in page.text
    assert "未配对" in page.text
    assert 'data-runtime="local"' in page.text
    assert 'data-gpu="not_implemented"' in page.text
    assert "尚未实现" in page.text
    assert str(tmp_path.resolve()) in page.text
    assert "0.0.0.0" not in page.text
    assert not (tmp_path / ".football-ai").exists()


def test_workbench_pages_load_on_loopback_and_reject_other_hosts(tmp_path: Path):
    marker = "workspace-marker-do-not-leak"
    workspace = tmp_path / marker
    workspace.mkdir()
    app = create_app(workspace)
    with open_client(app) as client:
        for path in PAGES:
            response = client.get(path)
            assert response.status_code == 200, path
    with open_client(app, base_url="http://evil.example:8765") as client:
        for path in ("/", "/settings", "/api/local/status", "/analyze"):
            response = client.get(path)
            assert response.status_code == 400, path
            assert "bad_host" in response.text
            assert marker not in response.text
            assert "token" not in response.text
    with open_client(app, base_url="http://127.0.0.1.evil.example:8765") as client:
        rebound = client.get("/api/local/status", headers={"x-forwarded-host": "127.0.0.1:8765"})
    assert rebound.status_code == 400
    assert rebound.json()["error"] == "bad_host"
    with open_client(app) as client:
        forwarded = client.get("/api/local/status", headers={"x-forwarded-host": "evil.example"})
    assert forwarded.status_code == 200
    assert forwarded.json()["pairing_state"] == "unpaired"
    with open_client(app, base_url="http://127.0.0.1:8766") as client:
        wrong_port = client.get("/library")
    assert wrong_port.status_code == 400
    assert "bad_host" in wrong_port.text
    with open_client(app, base_url="http://localhost:8765") as client:
        assert client.get("/settings").status_code == 200
    with open_client(app, base_url="http://[::1]:8765") as client:
        assert client.get("/").status_code == 200


def test_custom_port_and_explicit_bind_are_the_allowlist(tmp_path: Path):
    app = create_app(tmp_path, host="192.0.2.10", port=9000)
    with open_client(app, base_url="http://192.0.2.10:9000") as client:
        status = client.get("/api/local/status")
        settings = client.get("/settings")
    assert status.status_code == 200
    assert status.json()["listen_host"] == "192.0.2.10"
    assert status.json()["listen_port"] == 9000
    assert 'data-listen-host>192.0.2.10<' in settings.text
    assert 'data-listen-port>9000<' in settings.text
    with open_client(app, base_url=LOCAL_ORIGIN) as client:
        rejected = client.get("/api/local/status")
    assert rejected.status_code == 400
    assert rejected.json()["error"] == "bad_host"
