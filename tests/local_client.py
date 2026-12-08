"""Open the workbench the way a browser on this computer does.

Host validation rejects any Host outside the bind allowlist. The default
Starlette test host (``testserver``) is not that allowlist, so tests name
``127.0.0.1`` and the app port explicitly.
"""

from __future__ import annotations

LOCAL_ORIGIN = "http://127.0.0.1:8765"


def open_client(app: object, *, base_url: str = LOCAL_ORIGIN):
    from starlette.testclient import TestClient

    return TestClient(app, base_url=base_url)
