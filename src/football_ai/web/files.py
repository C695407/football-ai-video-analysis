"""Serve one allowlisted artifact from a finished run.

The name must match a contract filename exactly. Symlinks are refused so a
link inside the run cannot be used to read a file outside that directory.
"""

from __future__ import annotations

from pathlib import Path

DOWNLOADS: dict[str, tuple[str, str]] = {
    "quality_report.json": ("application/json", "attachment"),
    "quality_report.html": ("text/html; charset=utf-8", "inline"),
    "standard_tracks.jsonl": ("application/x-ndjson", "attachment"),
    "standard_tracks_meta.json": ("application/json", "attachment"),
    "standard_tracks.csv": ("text/csv; charset=utf-8", "attachment"),
}


def resolve_download(run_dir: Path, name: str) -> tuple[Path, str, str] | None:
    """Return the real file, media type, and disposition, or None."""

    spec = DOWNLOADS.get(name)
    if spec is None or "/" in name or "\\" in name:
        return None
    candidate = run_dir / name
    try:
        if candidate.is_symlink() or not candidate.is_file():
            return None
        resolved = candidate.resolve()
        resolved.relative_to(run_dir.resolve())
    except (OSError, ValueError):
        return None
    media_type, disposition = spec
    return resolved, media_type, disposition
