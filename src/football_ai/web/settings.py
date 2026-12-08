"""Where the local site binds, and which directory it scans.

The workspace is a folder of finished run directories. It comes from
``--workspace``, ``FOOTBALL_AI_WORKSPACE``, or the existing
``output.directory`` config. No personal video path is built in.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from football_ai.config import load_config
from football_ai.errors import WebError

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
ENV_WORKSPACE = "FOOTBALL_AI_WORKSPACE"
ENV_HOST = "FOOTBALL_AI_WEB_HOST"
ENV_PORT = "FOOTBALL_AI_WEB_PORT"
_LOOPBACK_HOSTS = frozenset({DEFAULT_HOST, "localhost", "::1"})


def resolve_workspace_path(
    *,
    workspace: str | None,
    config_directory: Path | None,
    env: Mapping[str, str],
    cwd: Path,
) -> Path:
    """Return the absolute workspace directory for this process.

    ``--workspace`` wins, then ``FOOTBALL_AI_WORKSPACE``, then
    ``config_directory`` (already resolved from ``output.directory``), then
    ``<cwd>/outputs``.
    """

    if isinstance(workspace, str) and workspace.strip():
        return _as_directory(workspace, cwd)
    from_env = env.get(ENV_WORKSPACE, "")
    if isinstance(from_env, str) and from_env.strip():
        return _as_directory(from_env, cwd)
    if config_directory is not None:
        return config_directory
    return (cwd / "outputs").resolve()


def workspace_from_config(config_path: Path, cwd: Path) -> Path:
    """Read ``output.directory`` and resolve it against ``cwd`` when relative."""

    directory = load_config(config_path).output.directory.expanduser()
    if not directory.is_absolute():
        directory = cwd / directory
    return directory.resolve()


def resolve_bind(
    *,
    host: str | None,
    port: int | None,
    env: Mapping[str, str],
) -> tuple[str, int]:
    """Return ``(host, port)``. Only a loopback host is accepted."""

    if host is None:
        raw_host = env.get(ENV_HOST, "")
        if isinstance(raw_host, str) and raw_host.strip():
            chosen_host = raw_host.strip()
        else:
            chosen_host = DEFAULT_HOST
    else:
        if not isinstance(host, str) or not host.strip():
            raise WebError("--host is empty. Use 127.0.0.1 to keep the site on this computer.")
        chosen_host = host.strip()
    _validate_host(chosen_host)
    chosen_host = require_loopback_bind(chosen_host)

    if port is None:
        raw_port = env.get(ENV_PORT, "")
        if isinstance(raw_port, str) and raw_port.strip():
            chosen_port = _parse_port(raw_port.strip(), ENV_PORT)
        else:
            chosen_port = DEFAULT_PORT
    else:
        chosen_port = _parse_port(port, "--port")
    return chosen_host, chosen_port


def format_listen_url(host: str, port: int) -> str:
    """URL to open on this computer. IPv6 hosts are wrapped in brackets."""

    if ":" in host:
        return f"http://[{host}]:{port}/"
    return f"http://{host}:{port}/"


def host_is_loopback(host: str) -> bool:
    return _normalize_loopback_name(host) in _LOOPBACK_HOSTS


def require_loopback_bind(host: str) -> str:
    """Return a canonical loopback bind address, or refuse to listen.

    ``0.0.0.0``, ``::``, and any other non-loopback address are rejected.
    A remote client that can open a socket can send ``Host: 127.0.0.1``.
    The Host header is not a substitute for binding only to loopback.
    With a loopback bind, packets from other devices never reach this process.
    """

    if not isinstance(host, str) or not host.strip():
        raise WebError(
            "Refusing to listen: the bind address is empty. Use 127.0.0.1, localhost, or ::1."
        )
    normalized = _normalize_loopback_name(host)
    if normalized not in _LOOPBACK_HOSTS:
        raise WebError(
            f"Refusing to listen on {host.strip()!r}. "
            "The local workbench only binds 127.0.0.1, localhost, or ::1. "
            "0.0.0.0, ::, and other addresses would accept connections from other devices. "
            "A Host header cannot prove the client is on this computer."
        )
    return normalized


def _normalize_loopback_name(host: str) -> str:
    text = host.strip().lower()
    if len(text) >= 2 and text.startswith("[") and text.endswith("]") and text.count("[") == 1:
        text = text[1:-1]
    return text


def _as_directory(value: str, cwd: Path) -> Path:
    path = Path(value.strip()).expanduser()
    if not path.is_absolute():
        path = cwd / path
    return path.resolve()


def _validate_host(host: str) -> None:
    if "://" in host or any(char.isspace() or char in "/\\?#" for char in host):
        raise WebError(
            f"Host {host!r} is not a bind address. "
            "Use 127.0.0.1 to keep the site on this computer."
        )


def _parse_port(value: object, label: str) -> int:
    if isinstance(value, bool):
        raise WebError(f"{label} must be an integer from 1 to 65535, got {value!r}.")
    if isinstance(value, int):
        number = value
    elif isinstance(value, str) and value.strip().isdigit():
        number = int(value.strip())
    else:
        raise WebError(f"{label} must be an integer from 1 to 65535, got {value!r}.")
    if number < 1 or number > 65535:
        raise WebError(f"{label} must be from 1 to 65535, got {number}.")
    return number
