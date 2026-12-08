"""Loopback host checks and the on-disk pairing record.

The process may bind only 127.0.0.1, localhost, or ::1. A Host allowlist
rejects rebound DNS names after that. The Host header is not used to make a
public or wildcard bind safe; those binds are refused before listen.

Pairing tokens and session ids are stored only as SHA-256 hashes. The raw
token is returned once to the caller and must not be logged, placed in a URL,
or written into this file. The session CSRF value is kept in the file so a
later page can embed it; the file mode is 0600.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

_LOOPBACK_NAMES = frozenset({"127.0.0.1", "localhost", "::1"})

_HOST_FORBIDDEN = " \t\r\n,\\/@#?%\x00"


def normalize_bind_host(host: str) -> str:
    """Return the bind address without brackets or surrounding space."""

    text = host.strip().lower()
    if len(text) >= 2 and text.startswith("[") and text.endswith("]") and text.count("[") == 1:
        text = text[1:-1]
    return text


def allowed_host_names(bind_host: str) -> frozenset[str]:
    """Hostnames a loopback bind will accept in the Host header.

    The three loopback names are allowed only when this process itself is
    bound to loopback. A wildcard or public bind allows nothing: the Host
    header cannot prove the client is on this computer, so it is not used to
    rescue ``0.0.0.0`` or ``::``. Startup refuses those binds before listen.
    The allowlist remains as defense in depth against DNS rebinding.
    """

    if normalize_bind_host(bind_host) in _LOOPBACK_NAMES:
        return _LOOPBACK_NAMES
    return frozenset()


def parse_host_header(value: str | None) -> tuple[str, int | None] | None:
    """Split a Host header into ``(name, port)``.

    ``port`` is ``None`` when the header omits it (browsers do that for port 80).
    Returns ``None`` when the header is not a single host.
    """

    if not isinstance(value, str) or not value or value != value.strip():
        return None
    if any(char in value for char in _HOST_FORBIDDEN):
        return None
    if value.startswith("["):
        end = value.find("]")
        if end <= 1 or value.count("[") != 1 or value.count("]") != 1:
            return None
        name = value[1:end]
        rest = value[end + 1 :]
        if not name or any(char in name for char in "[]"):
            return None
        if rest == "":
            return name, None
        if not rest.startswith(":"):
            return None
        number = _canonical_port(rest[1:])
        if number is None:
            return None
        return name, number
    if ":" in value:
        name, separator, port_text = value.rpartition(":")
        if separator != ":" or not name or ":" in name:
            return None
        number = _canonical_port(port_text)
        if number is None:
            return None
        return name, number
    return value, None


def _canonical_port(port_text: str) -> int | None:
    """Accept a decimal port from 1 to 65535 with no leading zero."""

    if not port_text.isdigit() or len(port_text) > 5:
        return None
    if len(port_text) > 1 and port_text.startswith("0"):
        return None
    number = int(port_text)
    if number < 1 or number > 65535:
        return None
    return number


def host_header_allowed(value: str | None, *, bind_host: str, port: int) -> bool:
    """True when ``value`` is an allowlisted name on this process's port."""

    if not isinstance(port, int) or isinstance(port, bool) or port < 1 or port > 65535:
        return False
    parsed = parse_host_header(value)
    if parsed is None:
        return False
    name, header_port = parsed
    effective_port = 80 if header_port is None else header_port
    if effective_port != port:
        return False
    return name.lower() in allowed_host_names(bind_host)


def origin_authority(value: str | None, *, allow_suffix: bool = False) -> tuple[str, int | None] | None:
    """Return ``(host, port)`` from an Origin or Referer value.

    Only a lowercase ``http://`` scheme is accepted. Userinfo, spaces, and
    backslashes are rejected. An Origin must be exactly ``http://host[:port]``:
    a path, query, or fragment makes it malformed. A Referer may keep those
    suffixes; only its authority is checked. Ports must be canonical (1–65535,
    no leading zero).
    """

    if not isinstance(value, str) or not value or value != value.strip():
        return None
    if any(char in value for char in " \t\r\n\\@\x00"):
        return None
    prefix = "http://"
    if not value.startswith(prefix):
        return None
    rest = value[len(prefix) :]
    if not rest or rest.startswith("/"):
        return None
    if allow_suffix:
        for separator in "/?#":
            if separator in rest:
                rest = rest.split(separator, 1)[0]
                break
    elif any(separator in rest for separator in "/?#"):
        return None
    if not rest:
        return None
    return parse_host_header(rest)


def origin_value_allowed(value: str | None, *, bind_host: str, port: int) -> bool:
    """True when ``value`` is a well-formed loopback Origin for this port.

    A path, query, fragment, userinfo, or illegal port is rejected. Referer
    values, which may include a path, are checked separately.
    """

    return _authority_allowed(value, bind_host=bind_host, port=port, allow_suffix=False)


def request_origin_allowed(
    origin: str | None,
    referer: str | None,
    *,
    origin_present: bool,
    referer_present: bool,
    bind_host: str,
    port: int,
) -> bool:
    """Decide a mutating request's origin.

    When the Origin header is present it is the only value that counts, including
    when it is ``null`` or empty. Referer is used only when Origin was not sent.
    Missing both is rejected.
    """

    if origin_present:
        return origin_value_allowed(origin, bind_host=bind_host, port=port)
    if referer_present:
        return _authority_allowed(referer, bind_host=bind_host, port=port, allow_suffix=True)
    return False


def _authority_allowed(value: str | None, *, bind_host: str, port: int, allow_suffix: bool) -> bool:
    parsed = origin_authority(value, allow_suffix=allow_suffix)
    if parsed is None:
        return False
    name, origin_port = parsed
    effective_port = 80 if origin_port is None else origin_port
    if effective_port != port:
        return False
    return name.lower() in allowed_host_names(bind_host)


# Ten minutes to type or confirm the one-time code. The session outlives it.
PAIRING_TTL_SECONDS = 600
SESSION_TTL_SECONDS = 12 * 60 * 60
COOKIE_NAME = "football_ai_session"
STATE_DIR_NAME = ".football-ai"
STATE_FILE_NAME = "local-auth.json"
SECRET_MAX = 256

PAIRING_LABELS = {
    "unpaired": "未配对",
    "pending_auth": "等待授权",
    "paired": "已配对",
    "error": "出错",
}

MESSAGES = {
    "bad_host": "主机名不被允许。请用本次启动的本机地址和端口打开工作台。",
    "bad_origin": "请求来源不被允许。只能从本机同一地址提交。",
    "bad_token": "配对码不正确。",
    "expired": "配对码已过期。请重新开始配对。",
    "revoked": "配对码已撤销。",
    "unauthorized": "尚未配对。请先在设置里完成本机授权。",
    "bad_csrf": "CSRF 校验失败。请从设置页重新操作。",
    "already_paired": "这台浏览器已经配对。要更换授权，请先解除配对。",
    "state_unreadable": "本机配对状态无法读取。可以删除工作区下的 .football-ai/local-auth.json 后重新配对。",
}

HTTP_STATUS = {
    "bad_host": 400,
    "bad_origin": 403,
    "bad_token": 403,
    "expired": 403,
    "revoked": 403,
    "unauthorized": 401,
    "bad_csrf": 403,
    "already_paired": 409,
    "state_unreadable": 500,
}

_DUMMY_HASH = hashlib.sha256(b"football-ai-no-session").hexdigest()


@dataclass(frozen=True)
class AuthView:
    """Public pairing state for one request. No secrets."""

    pairing_state: str
    session: bool


@dataclass(frozen=True)
class PairingTicket:
    """Raw secrets returned once. Callers must not log this object."""

    token: str
    csrf: str
    expires_at: str


@dataclass(frozen=True)
class SessionTicket:
    """New browser session. ``session_id`` belongs only in the cookie."""

    session_id: str
    csrf: str
    max_age: int


def hash_secret(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _stamp(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).replace(microsecond=0).isoformat()


def _parse_time(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _hex64(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _match_hash(value: object, expected: object) -> bool:
    """Compare a raw secret to a stored hash without a length leak."""

    if not isinstance(value, str) or not value or len(value) > SECRET_MAX:
        hmac.compare_digest(_DUMMY_HASH, _DUMMY_HASH)
        return False
    actual = hash_secret(value)
    if not _hex64(expected):
        hmac.compare_digest(actual, _DUMMY_HASH)
        return False
    return hmac.compare_digest(actual, expected)


def _secret_equal(left: object, right: object) -> bool:
    if not isinstance(left, str) or not isinstance(right, str):
        return False
    if not left or not right or len(left) > SECRET_MAX or len(right) > SECRET_MAX:
        return False
    return hmac.compare_digest(hash_secret(left), hash_secret(right))


STATE_LOCK_NAME = "state.lock"
INSTANCE_LOCK_NAME = "instance.lock"


def _open_lock_handle(path: Path):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    handle = open(path, "a+b")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    handle.seek(0, os.SEEK_END)
    if handle.tell() == 0:
        handle.write(b"\0")
        handle.flush()
    handle.seek(0)
    return handle


def _flock(handle, *, blocking: bool) -> bool:
    """Exclusively lock the first byte of an independent open file handle.

    Linux and macOS use ``fcntl.flock`` on this open-file description, so a
    second descriptor conflicts even in the same process. Windows uses
    ``msvcrt.locking`` on that same byte. The C runtime rejects a second lock
    of the byte from this process and from any other process. ``LK_LOCK`` gives
    up after about ten seconds, so a blocking wait retries ``LK_NBLCK`` until
    the other handle releases the byte.
    """

    if sys.platform == "win32":
        import msvcrt
        import time

        while True:
            try:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                if not blocking:
                    return False
                time.sleep(0.05)
                continue
            return True
    import fcntl

    flags = fcntl.LOCK_EX
    if not blocking:
        flags |= fcntl.LOCK_NB
    try:
        fcntl.flock(handle.fileno(), flags)
    except OSError:
        return False
    return True


def _funlock(handle) -> None:
    if sys.platform == "win32":
        import msvcrt

        try:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            return
        return
    import fcntl

    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        return


class WorkspaceLock:
    """One live ``football-ai web`` process per workspace.

    The lock is held from just before listen until the server returns. A second
    process fails before it opens a socket, so two processes cannot write the
    pairing file at the same time.
    """

    def __init__(self, workspace: Path) -> None:
        self.path = workspace / STATE_DIR_NAME / INSTANCE_LOCK_NAME
        self._handle = None

    def try_acquire(self) -> bool:
        try:
            handle = _open_lock_handle(self.path)
        except OSError:
            return False
        if not _flock(handle, blocking=False):
            handle.close()
            return False
        self._handle = handle
        return True

    def release(self) -> None:
        handle = self._handle
        self._handle = None
        if handle is None:
            return
        try:
            _funlock(handle)
        finally:
            handle.close()


class LocalAuthStore:
    """One workspace's pairing file.

    A missing file is unpaired. A file that is not the version-1 schema is an
    error, and later writes refuse to replace it.
    """

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace
        self.path = workspace / STATE_DIR_NAME / STATE_FILE_NAME
        self._lock = threading.Lock()

    @contextmanager
    def _state_lock(self) -> Iterator[bool]:
        """Block until this process holds the pairing-file lock."""

        try:
            handle = _open_lock_handle(self.path.parent / STATE_LOCK_NAME)
        except OSError:
            yield False
            return
        if not _flock(handle, blocking=True):
            handle.close()
            yield False
            return
        try:
            yield True
        finally:
            _funlock(handle)
            handle.close()

    def view(self, session_cookie: str | None, now: datetime | None = None) -> AuthView:
        moment = _utcnow() if now is None else now
        with self._lock:
            loaded = self._load()
        if loaded == "error":
            return AuthView("error", False)
        if not isinstance(loaded, dict):
            return AuthView("unpaired", False)
        if _session_live(loaded.get("session"), session_cookie, moment):
            return AuthView("paired", True)
        if _pending_live(loaded.get("pairing"), moment):
            return AuthView("pending_auth", False)
        return AuthView("unpaired", False)

    def session_csrf_matches(self, session_cookie: str | None, presented: object, now: datetime | None = None) -> bool:
        expected = self.session_csrf(session_cookie, now)
        if expected is None:
            return False
        return _secret_equal(presented, expected)

    def session_csrf(self, session_cookie: str | None, now: datetime | None = None) -> str | None:
        """Return the session CSRF for a live cookie, or ``None``."""

        moment = _utcnow() if now is None else now
        with self._lock:
            loaded = self._load()
        if not isinstance(loaded, dict):
            return None
        session = loaded.get("session")
        if not _session_live(session, session_cookie, moment) or not isinstance(session, dict):
            return None
        csrf = session.get("csrf")
        if not isinstance(csrf, str) or not csrf:
            return None
        return csrf

    def start_pairing(self, session_cookie: str | None, now: datetime | None = None) -> PairingTicket | str:
        moment = _utcnow() if now is None else now
        with self._lock:
            with self._state_lock() as locked:
                if not locked:
                    return "state_unreadable"
                return self._start_locked(session_cookie, moment)

    def _start_locked(self, session_cookie: str | None, moment: datetime) -> PairingTicket | str:
        loaded = self._load()
        if loaded == "error":
            return "state_unreadable"
        data = _blank() if loaded is None else loaded
        if _session_live(data.get("session"), session_cookie, moment):
            return "already_paired"
        token = secrets.token_urlsafe(32)
        csrf = secrets.token_urlsafe(32)
        expires = moment + timedelta(seconds=PAIRING_TTL_SECONDS)
        pairing = {
            "token_hash": hash_secret(token),
            "csrf_hash": hash_secret(csrf),
            "expires_at": _stamp(expires),
            "created_at": _stamp(moment),
            "revoked": False,
            "consumed": False,
        }
        data["pairing"] = pairing
        if not self._write(data):
            return "state_unreadable"
        return PairingTicket(token=token, csrf=csrf, expires_at=pairing["expires_at"])

    def authorize(self, token: object, csrf: object, now: datetime | None = None) -> SessionTicket | str:
        moment = _utcnow() if now is None else now
        if not self.path.is_file():
            return "bad_token"
        with self._lock:
            with self._state_lock() as locked:
                if not locked:
                    return "state_unreadable"
                return self._authorize_locked(token, csrf, moment)

    def _authorize_locked(self, token: object, csrf: object, moment: datetime) -> SessionTicket | str:
        loaded = self._load()
        if loaded == "error":
            return "state_unreadable"
        if not isinstance(loaded, dict):
            return "bad_token"
        pairing = loaded.get("pairing")
        if not isinstance(pairing, dict):
            return "bad_token"
        if not _match_hash(token, pairing.get("token_hash")):
            return "bad_token"
        if pairing.get("revoked") is True:
            return "revoked"
        expires = _parse_time(pairing.get("expires_at"))
        if expires is None or moment > expires:
            return "expired"
        if pairing.get("consumed") is True:
            return "bad_token"
        if not _match_hash(csrf, pairing.get("csrf_hash")):
            return "bad_csrf"
        session_id = secrets.token_urlsafe(32)
        session_csrf = secrets.token_urlsafe(32)
        session_expires = moment + timedelta(seconds=SESSION_TTL_SECONDS)
        pairing["consumed"] = True
        loaded["pairing"] = pairing
        loaded["session"] = {
            "id_hash": hash_secret(session_id),
            "csrf": session_csrf,
            "expires_at": _stamp(session_expires),
            "created_at": _stamp(moment),
        }
        if not self._write(loaded):
            return "state_unreadable"
        return SessionTicket(session_id=session_id, csrf=session_csrf, max_age=SESSION_TTL_SECONDS)

    def revoke(self, session_cookie: str | None, csrf: object, now: datetime | None = None) -> str | None:
        """Revoke the pending code or the current session. ``None`` means success."""

        moment = _utcnow() if now is None else now
        if not self.path.is_file():
            return "unauthorized"
        with self._lock:
            with self._state_lock() as locked:
                if not locked:
                    return "state_unreadable"
                return self._revoke_locked(session_cookie, csrf, moment)

    def _revoke_locked(self, session_cookie: str | None, csrf: object, moment: datetime) -> str | None:
        loaded = self._load()
        if loaded == "error":
            return "state_unreadable"
        if not isinstance(loaded, dict):
            return "unauthorized"
        session = loaded.get("session")
        if _session_live(session, session_cookie, moment) and isinstance(session, dict):
            if not _secret_equal(csrf, session.get("csrf")):
                return "bad_csrf"
            pairing = loaded.get("pairing")
            if isinstance(pairing, dict):
                pairing["revoked"] = True
                loaded["pairing"] = pairing
            loaded["session"] = None
            if not self._write(loaded):
                return "state_unreadable"
            return None
        pairing = loaded.get("pairing")
        if isinstance(pairing, dict) and pairing.get("consumed") is not True:
            if pairing.get("revoked") is True and _match_hash(csrf, pairing.get("csrf_hash")):
                return None
            if _match_hash(csrf, pairing.get("csrf_hash")):
                pairing["revoked"] = True
                loaded["pairing"] = pairing
                if not self._write(loaded):
                    return "state_unreadable"
                return None
            if _pending_shape(pairing):
                return "bad_csrf"
        return "unauthorized"

    def _load(self) -> dict[str, object] | None | str:
        if not self.path.is_file():
            return None
        try:
            text = self.path.read_text(encoding="utf-8")
            data = json.loads(text)
        except (OSError, UnicodeError, json.JSONDecodeError):
            return "error"
        if not _schema_ok(data):
            return "error"
        return data

    def _write(self, data: dict[str, object]) -> bool:
        """Replace the pairing file. POSIX leaves it at mode 0600 in a 0700 directory.

        ``os.open(..., 0o600)`` and ``os.chmod`` run on every platform. Windows
        NTFS does not honor those Unix bits and does not gain an ACL here;
        ``st_mode & 0o777`` commonly stays 0o666. The payload is still hashes only.
        """

        payload = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
        try:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(self.path.parent, 0o700)
            temporary = self.path.with_suffix(".json.tmp")
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                view = memoryview(payload)
                while view:
                    written = os.write(descriptor, view)
                    view = view[written:]
            finally:
                os.close(descriptor)
            os.chmod(temporary, 0o600)
            os.replace(temporary, self.path)
            os.chmod(self.path, 0o600)
        except OSError:
            return False
        return True


def _blank() -> dict[str, object]:
    return {"version": 1, "pairing": None, "session": None}


def _schema_ok(data: object) -> bool:
    if not isinstance(data, dict) or data.get("version") != 1:
        return False
    if "pairing" not in data or "session" not in data:
        return False
    pairing = data.get("pairing")
    session = data.get("session")
    if pairing is not None and not _pairing_shape(pairing):
        return False
    if session is not None and not _session_shape(session):
        return False
    return True


def _pairing_shape(pairing: object) -> bool:
    if not isinstance(pairing, dict):
        return False
    if not _hex64(pairing.get("token_hash")) or not _hex64(pairing.get("csrf_hash")):
        return False
    if not isinstance(pairing.get("revoked"), bool) or not isinstance(pairing.get("consumed"), bool):
        return False
    return _parse_time(pairing.get("expires_at")) is not None and _parse_time(pairing.get("created_at")) is not None


def _pending_shape(pairing: object) -> bool:
    return _pairing_shape(pairing)


def _session_shape(session: object) -> bool:
    if not isinstance(session, dict):
        return False
    csrf = session.get("csrf")
    if not _hex64(session.get("id_hash")) or not isinstance(csrf, str) or not csrf or len(csrf) > SECRET_MAX:
        return False
    return _parse_time(session.get("expires_at")) is not None and _parse_time(session.get("created_at")) is not None


def _pending_live(pairing: object, now: datetime) -> bool:
    if not _pairing_shape(pairing) or not isinstance(pairing, dict):
        return False
    if pairing.get("revoked") is True or pairing.get("consumed") is True:
        return False
    expires = _parse_time(pairing.get("expires_at"))
    return expires is not None and now <= expires


def _session_live(session: object, cookie: str | None, now: datetime) -> bool:
    if not _session_shape(session) or not isinstance(session, dict):
        return False
    expires = _parse_time(session.get("expires_at"))
    if expires is None or now > expires:
        return False
    return _match_hash(cookie, session.get("id_hash"))
