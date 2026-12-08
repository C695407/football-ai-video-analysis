"""Loopback host checks for the local workbench.

The allowlist is the process bind, not whatever Host a browser sends.
A page loaded through a rebound DNS name is rejected before a route runs.
This module does not issue tokens or cookies.
"""

from __future__ import annotations

_LOOPBACK_NAMES = frozenset({"127.0.0.1", "localhost", "::1"})
# Wildcard binds accept connections on every interface. They do not widen
# the Host allowlist: a public listener must still present a loopback Host,
# otherwise a DNS-rebinding page would pass the check.
_WILDCARD_BINDS = frozenset({"0.0.0.0", "::"})

_HOST_FORBIDDEN = " \t\r\n,\\/@#?\x00"


def normalize_bind_host(host: str) -> str:
    """Return the bind address without brackets or surrounding space."""

    text = host.strip().lower()
    if len(text) >= 2 and text.startswith("[") and text.endswith("]") and text.count("[") == 1:
        text = text[1:-1]
    return text


def allowed_host_names(bind_host: str) -> frozenset[str]:
    """Hostnames this process will accept in the Host header.

    A loopback or wildcard bind accepts 127.0.0.1, localhost, and ::1.
    Any other bind accepts only that exact name. The port is checked separately
    and must be the port this process was given.
    """

    name = normalize_bind_host(bind_host)
    if name in _LOOPBACK_NAMES or name in _WILDCARD_BINDS:
        return _LOOPBACK_NAMES
    return frozenset({name})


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
        if not rest.startswith(":") or not rest[1:].isdigit() or len(rest) > 6:
            return None
        return name, int(rest[1:])
    if ":" in value:
        name, separator, port_text = value.rpartition(":")
        if separator != ":" or not name or not port_text.isdigit() or len(port_text) > 5:
            return None
        return name, int(port_text)
    return value, None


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


def origin_authority(value: str | None) -> tuple[str, int | None] | None:
    """Return ``(host, port)`` from an Origin or Referer value.

    Only ``http`` is accepted. The path, query, and fragment are ignored.
    A value that is not a single http origin returns ``None``.
    """

    if not isinstance(value, str) or not value or value != value.strip():
        return None
    if any(char in value for char in " \t\r\n\\@\x00"):
        return None
    scheme, separator, rest = value.partition("://")
    if separator != "://" or scheme.lower() != "http" or not rest:
        return None
    authority = rest.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    if not authority:
        return None
    return parse_host_header(authority)


def origin_value_allowed(value: str | None, *, bind_host: str, port: int) -> bool:
    """True when an Origin or Referer matches the loopback same-origin allowlist."""

    parsed = origin_authority(value)
    if parsed is None:
        return False
    name, origin_port = parsed
    effective_port = 80 if origin_port is None else origin_port
    if effective_port != port:
        return False
    return name.lower() in allowed_host_names(bind_host)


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
        return origin_value_allowed(referer, bind_host=bind_host, port=port)
    return False
