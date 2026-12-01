"""Local match workbench.

Importing this package does not import Starlette. The server module loads
only when ``football-ai web`` starts, or when a test builds the app.
The analysis page starts the existing CLI. The jobs page reads that
process, its log, and run_manifest.json. The match library, the results
page, and the quality page only read finished runs. Opening them does
not rewrite a run directory or write a quality report.
"""

from __future__ import annotations


def load_server():
    """Import the Starlette server module.

    Raises ``ImportError`` when the optional web extra is not installed.
    """

    from football_ai.web import server

    return server
