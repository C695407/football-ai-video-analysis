"""The web command resolves a workspace and does not bind a port in tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from football_ai.cli import main
from football_ai.errors import WebError
from football_ai.web.settings import resolve_bind


def test_web_command_uses_the_flag_and_loopback(monkeypatch, tmp_path: Path, capsys):
    import football_ai.web.server as server

    seen: dict[str, object] = {}

    def fake_serve(workspace: Path, host: str, port: int) -> None:
        seen["workspace"] = workspace
        seen["host"] = host
        seen["port"] = port

    monkeypatch.setattr(server, "serve_local_site", fake_serve)
    monkeypatch.delenv("FOOTBALL_AI_WORKSPACE", raising=False)
    monkeypatch.delenv("FOOTBALL_AI_WEB_HOST", raising=False)
    monkeypatch.delenv("FOOTBALL_AI_WEB_PORT", raising=False)
    workspace = tmp_path / "runs"
    with pytest.raises(SystemExit) as caught:
        main(["web", "--workspace", str(workspace), "--host", "127.0.0.1", "--port", "8765"])
    assert caught.value.code == 0
    assert seen == {"workspace": workspace.resolve(), "host": "127.0.0.1", "port": 8765}
    output = capsys.readouterr().out
    assert f"workspace: {workspace.resolve()}" in output
    assert "url: http://127.0.0.1:8765/" in output
    assert "does not start a run" in output
    assert "the pairing token is shown only on that page" in output
    assert "It is not printed here." in output


def test_web_command_prefers_the_flag_over_env_and_a_broken_config(monkeypatch, tmp_path: Path, capsys):
    import football_ai.web.server as server

    seen: dict[str, object] = {}
    monkeypatch.setattr(server, "serve_local_site", lambda workspace, host, port: seen.update(workspace=workspace))
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "default.yaml").write_text(":\n  broken: [", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FOOTBALL_AI_WORKSPACE", str(tmp_path / "from-env"))
    wanted = tmp_path / "from-flag"
    with pytest.raises(SystemExit) as caught:
        main(["web", "--workspace", str(wanted)])
    assert caught.value.code == 0
    assert seen["workspace"] == wanted.resolve()
    capsys.readouterr()


def test_web_command_uses_output_directory_when_no_workspace_is_set(monkeypatch, tmp_path: Path, capsys):
    import football_ai.web.server as server

    seen: dict[str, object] = {}
    monkeypatch.setattr(server, "serve_local_site", lambda workspace, host, port: seen.update(workspace=workspace, host=host, port=port))
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "default.yaml").write_text("output:\n  directory: analysis-runs\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FOOTBALL_AI_WORKSPACE", raising=False)
    monkeypatch.delenv("FOOTBALL_AI_WEB_HOST", raising=False)
    monkeypatch.delenv("FOOTBALL_AI_WEB_PORT", raising=False)
    with pytest.raises(SystemExit) as caught:
        main(["web"])
    assert caught.value.code == 0
    assert seen["workspace"] == (tmp_path / "analysis-runs").resolve()
    assert seen["host"] == "127.0.0.1"
    assert seen["port"] == 8765
    capsys.readouterr()


def test_web_command_rejects_a_bad_port(monkeypatch, tmp_path: Path, capsys):
    import football_ai.web.server as server

    monkeypatch.setattr(server, "serve_local_site", lambda *args, **kwargs: None)
    monkeypatch.delenv("FOOTBALL_AI_WEB_PORT", raising=False)
    with pytest.raises(SystemExit) as caught:
        main(["web", "--workspace", str(tmp_path), "--port", "0"])
    assert caught.value.code == 1
    assert "65535" in capsys.readouterr().err

    monkeypatch.setenv("FOOTBALL_AI_WEB_PORT", "nope")
    with pytest.raises(SystemExit) as caught:
        main(["web", "--workspace", str(tmp_path)])
    assert caught.value.code == 1
    assert "FOOTBALL_AI_WEB_PORT" in capsys.readouterr().err


def test_web_command_reports_a_missing_extra(monkeypatch, tmp_path: Path, capsys):
    def broken():
        raise ImportError("starlette missing")

    monkeypatch.setattr("football_ai.web.load_server", broken)
    with pytest.raises(SystemExit) as caught:
        main(["web", "--workspace", str(tmp_path)])
    assert caught.value.code == 1
    error = capsys.readouterr().err
    assert "web" in error
    assert "PyTorch" in error


def test_web_command_refuses_a_public_bind_before_listen(monkeypatch, tmp_path: Path, capsys):
    import football_ai.web.server as server

    def fail(*args, **kwargs):
        raise AssertionError("must not listen")

    monkeypatch.setattr(server, "serve_local_site", fail)
    monkeypatch.delenv("FOOTBALL_AI_WEB_PORT", raising=False)
    for host in ("0.0.0.0", "::", "192.0.2.10"):
        monkeypatch.delenv("FOOTBALL_AI_WEB_HOST", raising=False)
        with pytest.raises(SystemExit) as caught:
            main(["web", "--workspace", str(tmp_path), "--host", host])
        assert caught.value.code == 1
        captured = capsys.readouterr()
        assert "127.0.0.1" in captured.err
        assert "url:" not in captured.out
    monkeypatch.setenv("FOOTBALL_AI_WEB_HOST", "0.0.0.0")
    with pytest.raises(SystemExit) as caught:
        main(["web", "--workspace", str(tmp_path)])
    assert caught.value.code == 1
    captured = capsys.readouterr()
    assert "127.0.0.1" in captured.err
    assert "url:" not in captured.out


def test_serve_local_site_rejects_non_loopback_before_listen(tmp_path: Path):
    from football_ai.web.server import serve_local_site

    for host in ("0.0.0.0", "::", "192.0.2.10"):
        with pytest.raises(WebError):
            serve_local_site(tmp_path, host, 8765)
    assert not (tmp_path / ".football-ai" / "instance.lock").exists()


def test_a_second_workspace_instance_cannot_start(tmp_path: Path):
    from football_ai.web.local_auth import WorkspaceLock
    from football_ai.web.server import serve_local_site

    lock = WorkspaceLock(tmp_path)
    assert lock.try_acquire()
    try:
        with pytest.raises(WebError, match="Another local workbench"):
            serve_local_site(tmp_path, "127.0.0.1", 8765)
    finally:
        lock.release()


def test_serve_releases_the_workspace_lock_when_the_server_returns(tmp_path: Path, monkeypatch):
    import sys
    import types

    from football_ai.web.local_auth import WorkspaceLock
    from football_ai.web.server import serve_local_site

    calls: dict[str, object] = {}

    def run(app, host, port, log_level) -> None:
        calls["host"] = host
        calls["port"] = port
        calls["held"] = WorkspaceLock(tmp_path).try_acquire()

    fake = types.ModuleType("uvicorn")
    fake.run = run
    monkeypatch.setitem(sys.modules, "uvicorn", fake)
    serve_local_site(tmp_path, "127.0.0.1", 8765)
    assert calls == {"host": "127.0.0.1", "port": 8765, "held": False}
    after = WorkspaceLock(tmp_path)
    assert after.try_acquire() is True
    after.release()


def test_resolve_bind_rejects_a_url_and_an_empty_host():
    with pytest.raises(WebError):
        resolve_bind(host="http://127.0.0.1", port=8765, env={})
    with pytest.raises(WebError):
        resolve_bind(host="   ", port=8765, env={})
