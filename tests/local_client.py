"""Open the workbench the way a browser on this computer does.

Host validation rejects any Host outside the bind allowlist. The default
Starlette test host (``testserver``) is not that allowlist, so tests name
``127.0.0.1`` and the app port explicitly.
"""

from __future__ import annotations

LOCAL_ORIGIN = "http://127.0.0.1:8765"


def open_client(app: object, *, base_url: str = LOCAL_ORIGIN, **kwargs):
    from starlette.testclient import TestClient

    return TestClient(app, base_url=base_url, **kwargs)


class WorkbenchClient:
    """Test client that pairs before ``POST /analyze``.

    The server requires a paired session, a loopback Origin, and a CSRF field
    for that mutation. Existing analyze tests describe a browser that already
    finished Settings. This helper performs that real pairing flow; it does
    not disable the checks.
    """

    def __init__(self, app: object, *, base_url: str = LOCAL_ORIGIN, **kwargs):
        self._client = open_client(app, base_url=base_url, **kwargs)
        self._csrf: str | None = None

    def __enter__(self):
        self._client.__enter__()
        return self

    def __exit__(self, *exc):
        return self._client.__exit__(*exc)

    def get(self, *args, **kwargs):
        return self._client.get(*args, **kwargs)

    def post(self, url, **kwargs):
        if url == "/analyze":
            self._ensure_paired()
            headers = dict(kwargs.get("headers") or {})
            headers.setdefault("origin", LOCAL_ORIGIN)
            kwargs["headers"] = headers
            data = kwargs.get("data")
            if isinstance(data, dict):
                merged = dict(data)
                merged.setdefault("csrf", self._csrf)
                kwargs["data"] = merged
        return self._client.post(url, **kwargs)

    def _ensure_paired(self) -> None:
        if self._csrf:
            return
        started = self._client.post("/api/local/pair/start", headers={"origin": LOCAL_ORIGIN})
        assert started.status_code == 200, started.text
        body = started.json()
        authorized = self._client.post(
            "/api/local/pair/authorize",
            data={"token": body["token"], "csrf": body["csrf"]},
            headers={"origin": LOCAL_ORIGIN},
        )
        assert authorized.status_code == 200, authorized.text
        csrf = authorized.json()["csrf"]
        assert isinstance(csrf, str) and csrf
        self._csrf = csrf
