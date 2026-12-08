"""Pairing token issue, verify, expiry, and revoke. No GPU and no video."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

pytest.importorskip("starlette")
pytest.importorskip("httpx2")

from football_ai.web.gpu import probe_local_gpu
from football_ai.web.local_auth import COOKIE_NAME, STATE_DIR_NAME, STATE_FILE_NAME
from football_ai.web.server import create_app
from tests.local_client import LOCAL_ORIGIN, open_client

ORIGIN = {"origin": LOCAL_ORIGIN}


def _start(client) -> dict[str, object]:
    response = client.post("/api/local/pair/start", headers=ORIGIN)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["pairing_state"] == "pending_auth"
    assert isinstance(body["token"], str) and body["token"]
    assert isinstance(body["csrf"], str) and body["csrf"]
    assert body["token"] not in response.request.url.path
    assert "token=" not in str(response.request.url)
    return body


def _state_text(workspace: Path) -> str:
    return (workspace / STATE_DIR_NAME / STATE_FILE_NAME).read_text(encoding="utf-8")


def _assert_private_state_file(workspace: Path) -> None:
    """The pairing file exists and, on POSIX, is mode 0600 in a 0700 directory.

    Production always calls ``os.open(..., 0o600)`` and ``os.chmod``. Windows
    NTFS does not record those Unix bits, so ``st_mode & 0o777`` stays 0o666
    (438) after ``chmod(0o600)``. Do not treat that readback as the permission.
    """

    state_dir = workspace / STATE_DIR_NAME
    state_file = state_dir / STATE_FILE_NAME
    assert state_file.is_file()
    if os.name != "posix":
        return
    assert state_file.stat().st_mode & 0o777 == 0o600
    assert state_dir.stat().st_mode & 0o777 == 0o700


def test_successful_pairing_sets_a_strict_cookie_and_hides_the_token(tmp_path: Path, capsys):
    app = create_app(tmp_path)
    with open_client(app) as client:
        started = _start(client)
        captured = capsys.readouterr()
        assert started["token"] not in captured.out
        assert started["token"] not in captured.err
        assert started["csrf"] not in captured.out
        stored = _state_text(tmp_path)
        assert started["token"] not in stored
        assert started["csrf"] not in stored
        assert json.loads(stored)["pairing"]["revoked"] is False
        _assert_private_state_file(tmp_path)
        status = client.get("/api/local/status")
        assert status.json()["pairing_state"] == "pending_auth"
        assert status.json()["session"] is False
        assert started["token"] not in status.text
        assert started["csrf"] not in status.text
        authorized = client.post(
            "/api/local/pair/authorize",
            data={"token": started["token"], "csrf": started["csrf"]},
            headers=ORIGIN,
        )
        assert authorized.status_code == 200
        cookie = authorized.headers["set-cookie"]
        lowered = cookie.lower()
        assert "httponly" in lowered
        assert "samesite=strict" in lowered
        assert "secure" not in lowered
        assert started["token"] not in cookie
        assert COOKIE_NAME in cookie
        assert authorized.json()["pairing_state"] == "paired"
        assert authorized.json()["csrf"] != started["csrf"]
        session_id = client.cookies[COOKIE_NAME]
        assert session_id not in _state_text(tmp_path)
        assert started["token"] not in _state_text(tmp_path)
        assert client.get("/api/local/status").json()["pairing_state"] == "paired"
        assert client.get("/api/local/status").json()["session"] is True
        page = client.get("/settings")
        assert 'data-pairing="paired"' in page.text
        assert "已配对" in page.text
        assert started["token"] not in page.text
        assert session_id not in page.text
        library = client.get("/library")
        assert ".football-ai" not in library.text
        assert started["token"] not in library.text
        again = client.post("/api/local/pair/start", headers=ORIGIN)
        assert again.status_code == 409
        assert again.json()["error"] == "already_paired"
        assert client.get("/api/local/status").json()["session"] is True

    with open_client(create_app(tmp_path), cookies={COOKIE_NAME: session_id}) as restarted:
        status = restarted.get("/api/local/status")
        assert status.status_code == 200
        assert status.json() == {
            "ok": True,
            "listen_host": "127.0.0.1",
            "listen_port": 8765,
            "workspace": str(tmp_path.resolve()),
            "pairing_state": "paired",
            "session": True,
            "gpu": probe_local_gpu().as_dict(),
            "runtime": "local",
        }
        assert session_id not in status.text
        assert started["token"] not in status.text


def test_wrong_expired_and_revoked_tokens(tmp_path: Path):
    with open_client(create_app(tmp_path)) as client:
        started = _start(client)
        wrong = client.post(
            "/api/local/pair/authorize",
            data={"token": "not-the-token", "csrf": started["csrf"]},
            headers=ORIGIN,
        )
        assert wrong.status_code == 403
        assert wrong.json()["error"] == "bad_token"
        assert started["token"] not in wrong.text
        assert client.get("/api/local/status").json()["pairing_state"] == "pending_auth"
        bad_csrf = client.post(
            "/api/local/pair/authorize",
            data={"token": started["token"], "csrf": "not-the-csrf"},
            headers=ORIGIN,
        )
        assert bad_csrf.status_code == 403
        assert bad_csrf.json()["error"] == "bad_csrf"
        from_query = client.post(
            "/api/local/pair/authorize",
            params={"token": started["token"], "csrf": started["csrf"]},
            data={"token": "still-wrong", "csrf": started["csrf"]},
            headers=ORIGIN,
        )
        assert from_query.status_code == 403
        assert from_query.json()["error"] == "bad_token"
        assert started["token"] not in from_query.text
        path = tmp_path / STATE_DIR_NAME / STATE_FILE_NAME
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["pairing"]["expires_at"] = "2000-01-01T00:00:00+00:00"
        path.write_text(json.dumps(payload), encoding="utf-8")
        expired = client.post(
            "/api/local/pair/authorize",
            data={"token": started["token"], "csrf": started["csrf"]},
            headers=ORIGIN,
        )
        assert expired.status_code == 403
        assert expired.json()["error"] == "expired"
        assert client.get("/api/local/status").json()["pairing_state"] == "unpaired"

    with open_client(create_app(tmp_path)) as client:
        started = _start(client)
        revoked = client.post(
            "/api/local/pair/revoke",
            data={"csrf": started["csrf"]},
            headers=ORIGIN,
        )
        assert revoked.status_code == 200
        assert revoked.json()["pairing_state"] == "unpaired"
        again = client.post(
            "/api/local/pair/authorize",
            data={"token": started["token"], "csrf": started["csrf"]},
            headers=ORIGIN,
        )
        assert again.status_code == 403
        assert again.json()["error"] == "revoked"
        assert json.loads(_state_text(tmp_path))["pairing"]["revoked"] is True
        assert client.get("/settings").text.find('data-pairing="unpaired"') != -1


def test_unauthorized_revoke_and_foreign_origin_do_not_mint_a_token(tmp_path: Path):
    with open_client(create_app(tmp_path)) as client:
        missing = client.post("/api/local/pair/revoke", data={"csrf": "nope"}, headers=ORIGIN)
        assert missing.status_code == 401
        assert missing.json()["error"] == "unauthorized"
        assert not (tmp_path / STATE_DIR_NAME).exists()
        foreign = client.post(
            "/api/local/pair/start",
            headers={"origin": "http://evil.example"},
        )
        assert foreign.status_code == 403
        assert foreign.json()["error"] == "bad_origin"
        assert not (tmp_path / STATE_DIR_NAME).exists()
        referer = client.post(
            "/api/local/pair/start",
            headers={"referer": f"{LOCAL_ORIGIN}/settings"},
        )
        assert referer.status_code == 200
        token = referer.json()["token"]
        assert token not in _state_text(tmp_path)
        rebound = client.post(
            "/api/local/pair/authorize",
            data={"token": token, "csrf": referer.json()["csrf"]},
            headers={"origin": "http://evil.example", "referer": f"{LOCAL_ORIGIN}/settings"},
        )
        assert rebound.status_code == 403
        assert rebound.json()["error"] == "bad_origin"
        assert client.get("/api/local/status").json()["pairing_state"] == "pending_auth"

    with open_client(create_app(tmp_path), base_url="http://evil.example:8765") as client:
        blocked = client.post("/api/local/pair/start", headers={"origin": "http://evil.example:8765"})
    assert blocked.status_code == 400
    assert blocked.json()["error"] == "bad_host"


def test_corrupt_state_is_an_error_and_is_not_overwritten(tmp_path: Path):
    directory = tmp_path / STATE_DIR_NAME
    directory.mkdir()
    path = directory / STATE_FILE_NAME
    path.write_text("{", encoding="utf-8")
    with open_client(create_app(tmp_path)) as client:
        status = client.get("/api/local/status")
        started = client.post("/api/local/pair/start", headers=ORIGIN)
        page = client.get("/settings")
    assert status.json()["pairing_state"] == "error"
    assert status.json()["session"] is False
    assert started.status_code == 500
    assert started.json()["error"] == "state_unreadable"
    assert path.read_text(encoding="utf-8") == "{"
    assert 'data-pairing="error"' in page.text
    assert "出错" in page.text


class _Runner:
    def __init__(self) -> None:
        self.launches: list[object] = []

    def start(self, launch: object) -> int:
        self.launches.append(launch)
        return 7


def _pair(client) -> str:
    started = _start(client)
    authorized = client.post(
        "/api/local/pair/authorize",
        data={"token": started["token"], "csrf": started["csrf"]},
        headers=ORIGIN,
    )
    assert authorized.status_code == 200, authorized.text
    csrf = authorized.json()["csrf"]
    assert isinstance(csrf, str) and csrf
    return csrf


def test_analyze_post_requires_session_csrf_and_loopback_origin(tmp_path: Path):
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video")
    runner = _Runner()
    workspace = tmp_path / "runs"
    app = create_app(workspace, runner=runner, cwd=tmp_path)
    with open_client(app) as client:
        anonymous = client.post("/analyze", data={"video": str(video)}, headers=ORIGIN)
        assert anonymous.status_code == 401
        assert 'data-error="unauthorized"' in anonymous.text
        assert "尚未配对" in anonymous.text
        assert 'href="/settings"' in anonymous.text
        assert runner.launches == []
        assert not (workspace / ".jobs").exists()
        page = client.get("/analyze")
        assert page.status_code == 200
        assert "完成本机配对" in page.text
        assert 'name="csrf"' not in page.text
        csrf = _pair(client)
        assert f'name="csrf" value="{csrf}"' in client.get("/analyze").text
        evil = client.post(
            "/analyze",
            data={"video": str(video), "csrf": csrf},
            headers={"origin": "http://evil.example", "referer": f"{LOCAL_ORIGIN}/analyze"},
        )
        assert evil.status_code == 403
        assert 'data-error="bad_origin"' in evil.text
        missing_csrf = client.post("/analyze", data={"video": str(video)}, headers=ORIGIN)
        assert missing_csrf.status_code == 403
        assert 'data-error="bad_csrf"' in missing_csrf.text
        assert f'name="csrf" value="{csrf}"' in missing_csrf.text
        assert runner.launches == []
        reached = client.post(
            "/analyze",
            data={"video": str(tmp_path / "missing.mp4"), "csrf": csrf},
            headers=ORIGIN,
        )
        assert reached.status_code == 400
        assert "找不到" in reached.text
        assert runner.launches == []
        revoked = client.post("/api/local/pair/revoke", data={"csrf": csrf}, headers=ORIGIN)
        assert revoked.status_code == 200
        after = client.post(
            "/analyze",
            data={"video": str(video), "csrf": csrf},
            headers=ORIGIN,
        )
        assert after.status_code == 401
        assert runner.launches == []

    with open_client(app, base_url="http://evil.example:8765") as client:
        blocked = client.post("/analyze", data={"video": str(video)}, headers={"origin": "http://evil.example:8765"})
    assert blocked.status_code == 400
    assert "bad_host" in blocked.text
    assert runner.launches == []
    assert not (workspace / ".jobs").exists()


def test_settings_page_pairs_and_reports_failures_without_putting_the_token_in_the_url(tmp_path: Path, capsys):
    with open_client(create_app(tmp_path)) as client:
        first = client.get("/settings")
        assert 'data-pairing="unpaired"' in first.text
        assert "开始配对" in first.text
        assert "data-token" not in first.text
        assert "data-gpu-available=" in first.text
        forged = client.get("/settings", params={"notice": "<script>authorized</script>"})
        assert "<script>authorized</script>" not in forged.text
        assert "已授权这台浏览器" not in forged.text
        foreign = client.post("/settings/pair/start", headers={"origin": "https://pages.example"})
        assert foreign.status_code == 403
        assert 'data-error="bad_origin"' in foreign.text
        assert "data-token" not in foreign.text
        started = client.post("/settings/pair/start", headers=ORIGIN)
        captured = capsys.readouterr()
        assert started.status_code == 200
        assert 'data-pairing="pending_auth"' in started.text
        assert "等待授权" in started.text
        marker = 'data-token="'
        token = started.text.split(marker, 1)[1].split('"', 1)[0]
        assert token
        assert token not in captured.out
        assert token not in captured.err
        assert token not in str(started.request.url)
        assert f'name="token" value="{token}"' in started.text
        csrf = started.text.split('name="csrf" value="', 1)[1].split('"', 1)[0]
        refreshed = client.get("/settings")
        assert "data-token" not in refreshed.text
        assert token not in refreshed.text
        assert "重新开始配对" in refreshed.text
        wrong = client.post(
            "/settings/pair/authorize",
            data={"token": "not-the-token", "csrf": csrf},
            headers=ORIGIN,
        )
        assert wrong.status_code == 403
        assert 'data-error="bad_token"' in wrong.text
        assert "配对码不正确" in wrong.text
        assert "data-token" not in wrong.text
        assert "not-the-token" not in wrong.text
        path = tmp_path / STATE_DIR_NAME / STATE_FILE_NAME
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["pairing"]["expires_at"] = "2000-01-01T00:00:00+00:00"
        path.write_text(json.dumps(payload), encoding="utf-8")
        expired = client.post(
            "/settings/pair/authorize",
            data={"token": token, "csrf": csrf},
            headers=ORIGIN,
        )
        assert expired.status_code == 403
        assert 'data-error="expired"' in expired.text
        assert "配对码已过期" in expired.text
        assert token not in expired.text
        restarted = client.post("/settings/pair/start", headers=ORIGIN)
        assert restarted.status_code == 200
        new_token = restarted.text.split(marker, 1)[1].split('"', 1)[0]
        new_csrf = restarted.text.split('name="csrf" value="', 1)[1].split('"', 1)[0]
        assert new_token != token
        cancelled = client.post(
            "/settings/pair/revoke",
            data={"csrf": new_csrf},
            headers=ORIGIN,
            follow_redirects=False,
        )
        assert cancelled.status_code == 303
        assert cancelled.headers["location"] == "/settings?notice=revoked"
        assert new_token not in cancelled.headers["location"]
        blocked = client.post(
            "/api/local/pair/authorize",
            data={"token": new_token, "csrf": new_csrf},
            headers=ORIGIN,
        )
        assert blocked.status_code == 403
        assert blocked.json()["error"] == "revoked"
        again = client.post("/settings/pair/start", headers=ORIGIN)
        final_token = again.text.split(marker, 1)[1].split('"', 1)[0]
        final_csrf = again.text.split('name="csrf" value="', 1)[1].split('"', 1)[0]
        authorized = client.post(
            "/settings/pair/authorize",
            data={"token": final_token, "csrf": final_csrf},
            headers=ORIGIN,
            follow_redirects=False,
        )
        assert authorized.status_code == 303
        assert authorized.headers["location"] == "/settings?notice=authorized"
        assert final_token not in authorized.headers["location"]
        cookie = authorized.headers["set-cookie"].lower()
        assert "httponly" in cookie
        assert "samesite=strict" in cookie
        page = client.get("/settings?notice=authorized")
        assert 'data-pairing="paired"' in page.text
        assert "已配对" in page.text
        assert "已授权这台浏览器" in page.text
        assert "解除配对" in page.text
        assert final_token not in page.text
        assert "data-token" not in page.text
        assert client.cookies[COOKIE_NAME] not in page.text
        assert "data-gpu-available=" in page.text
        session_csrf = page.text.split('name="csrf" value="', 1)[1].split('"', 1)[0]
        removed = client.post(
            "/settings/pair/revoke",
            data={"csrf": session_csrf},
            headers=ORIGIN,
            follow_redirects=False,
        )
        assert removed.status_code == 303
        cleared = client.get(removed.headers["location"])
        assert 'data-pairing="unpaired"' in cleared.text
        assert "已撤销本机配对" in cleared.text
        assert "开始配对" in cleared.text


def test_a_restarted_process_drops_an_expired_session(tmp_path: Path):
    with open_client(create_app(tmp_path)) as client:
        started = _start(client)
        authorized = client.post(
            "/api/local/pair/authorize",
            data={"token": started["token"], "csrf": started["csrf"]},
            headers=ORIGIN,
        )
        assert authorized.status_code == 200
        session_id = client.cookies[COOKIE_NAME]
    path = tmp_path / STATE_DIR_NAME / STATE_FILE_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["session"]["expires_at"] = "2000-01-01T00:00:00+00:00"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with open_client(create_app(tmp_path), cookies={COOKIE_NAME: session_id}) as client:
        status = client.get("/api/local/status")
    assert status.json()["pairing_state"] == "unpaired"
    assert status.json()["session"] is False
    assert session_id not in status.text
