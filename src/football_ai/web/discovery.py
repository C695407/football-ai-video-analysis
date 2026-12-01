"""Find finished analysis runs under a local workspace.

A run is a directory that contains ``run_manifest.json``. The scan does not
open ``tracks.jsonl`` or any video, and it does not follow directory symlinks.
Missing numbers stay ``None``. A missing file is not reported as zero.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from football_ai.io import ARTIFACT_FILENAMES

MANIFEST_NAME = ARTIFACT_FILENAMES["run_manifest"]
# How many directory levels below the workspace may hold a run.
# ``workspace/<season>/<match>/<run_id>`` is included. Deeper folders are not.
MAX_SCAN_DEPTH = 3

ANNOTATED_VIDEOS: tuple[str, ...] = (
    "annotated_detections.mp4",
    "annotated_tracks.mp4",
    "annotated_identities.mp4",
    "annotated_calibration.mp4",
    "annotated_pitch.mp4",
)

_SKIP_DIR_NAMES = frozenset(
    {
        ".git",
        "__pycache__",
        ".venv",
        "venv",
        "node_modules",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    }
)

_STATUS_LABELS = {
    "succeeded": "已完成",
    "skipped": "已跳过",
    "failed": "失败",
    "not_implemented": "未实现",
    "not_started": "未开始",
}


@dataclass(frozen=True)
class ArtifactFlags:
    """Which contract files are already on disk. Presence is not a metric."""

    quality_json: bool
    quality_html: bool
    standard_tracks_jsonl: bool
    standard_tracks_meta: bool
    standard_tracks_csv: bool
    report_json: bool
    report_html: bool
    tracks_jsonl: bool
    video_meta: bool
    metrics_summary: bool
    players_summary: bool
    heatmaps_index: bool
    annotated: tuple[str, ...]

    @property
    def quality_present(self) -> bool:
        return self.quality_json or self.quality_html

    @property
    def export_complete(self) -> bool:
        return self.standard_tracks_jsonl and self.standard_tracks_meta and self.standard_tracks_csv

    @property
    def export_partial(self) -> bool:
        present = self.standard_tracks_jsonl or self.standard_tracks_meta or self.standard_tracks_csv
        return present and not self.export_complete


@dataclass(frozen=True)
class RunRecord:
    """Honest metadata copied from one run directory."""

    relative_path: str
    directory_name: str
    manifest_readable: bool
    run_id: str | None
    created_at: str | None
    football_ai_version: str | None
    video_filename: str | None
    window_start_sec: float | None
    window_duration_sec: float | None
    window_through_end: bool
    window_effective_start_sec: float | None
    window_effective_duration_sec: float | None
    stages: tuple[tuple[str, str], ...]
    artifacts: ArtifactFlags
    sampling_meta_state: str
    sampling_method: str | None
    sampling_rate: float | None
    sampling_rate_unit: str | None
    video_meta_state: str
    video_fps: float | None


@dataclass(frozen=True)
class WorkspaceScan:
    """Result of looking at one workspace path."""

    root: Path
    exists: bool
    is_directory: bool
    runs: tuple[RunRecord, ...]

    @property
    def empty(self) -> bool:
        return self.exists and self.is_directory and not self.runs


def discover_runs(workspace: Path) -> WorkspaceScan:
    """Scan ``workspace`` for run directories.

    The workspace itself counts when it contains ``run_manifest.json``.
    Otherwise children are scanned up to :data:`MAX_SCAN_DEPTH`.
    """

    root = workspace.expanduser()
    try:
        root = root.resolve()
    except OSError:
        return WorkspaceScan(root=workspace, exists=False, is_directory=False, runs=())
    if not root.exists():
        return WorkspaceScan(root=root, exists=False, is_directory=False, runs=())
    if not root.is_dir():
        return WorkspaceScan(root=root, exists=True, is_directory=False, runs=())
    runs = tuple(_sort_runs(_load_run(root, path) for path in _iter_run_dirs(root)))
    return WorkspaceScan(root=root, exists=True, is_directory=True, runs=runs)


def video_filename(video_path: object) -> str | None:
    """Return only the file name from a manifest ``video_path``.

    Both ``/`` and ``\\`` separate directories. The rest of the path is not
    shown, so a local account name inside the path stays out of the page.
    """

    if not isinstance(video_path, str):
        return None
    text = video_path.strip()
    if not text:
        return None
    name = text.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    if not name or name in {".", ".."}:
        return None
    return name


def normalize_run_path(raw: str | None) -> str | None:
    """Return a safe relative run path, or ``None`` when it must not be used.

    ``.`` means the workspace itself is the run directory. Absolute paths and
    ``..`` are rejected.
    """

    if not isinstance(raw, str):
        return None
    text = raw.strip().replace("\\", "/")
    if text == ".":
        return "."
    if not text or text.startswith("/") or text.startswith("//"):
        return None
    if len(text) >= 2 and text[1] == ":":
        return None
    parts = text.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        return None
    return "/".join(parts)


def find_run(scan: WorkspaceScan, raw_path: str | None) -> RunRecord | None:
    """Return the run whose relative path matches ``raw_path``."""

    relative = normalize_run_path(raw_path)
    if relative is None:
        return None
    for run in scan.runs:
        if run.relative_path == relative:
            return run
    return None


def format_optional_number(value: float | None) -> str:
    """Format a real number. ``None`` stays unknown and is never printed as 0."""

    if value is None:
        return "未知"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text or "0"


def window_label(run: RunRecord) -> str:
    """Describe the analysis window with only the numbers the manifest stored."""

    if not run.manifest_readable:
        return "未知"
    has_request = (
        run.window_start_sec is not None
        or run.window_duration_sec is not None
        or run.window_through_end
    )
    has_effective = (
        run.window_effective_start_sec is not None or run.window_effective_duration_sec is not None
    )
    if not has_request and not has_effective:
        return "未知"
    parts: list[str] = []
    if run.window_through_end:
        if run.window_start_sec is None:
            parts.append("直到视频结束（起点未知）")
        else:
            parts.append(f"从 {format_optional_number(run.window_start_sec)} 秒起，直到视频结束")
    elif run.window_start_sec is not None and run.window_duration_sec is not None:
        parts.append(
            f"从 {format_optional_number(run.window_start_sec)} 秒起，"
            f"{format_optional_number(run.window_duration_sec)} 秒"
        )
    elif run.window_start_sec is not None:
        parts.append(f"起点 {format_optional_number(run.window_start_sec)} 秒，时长未知")
    elif run.window_duration_sec is not None:
        parts.append(f"时长 {format_optional_number(run.window_duration_sec)} 秒，起点未知")
    else:
        parts.append("请求窗口未知")
    if has_effective:
        parts.append(
            "实际 "
            f"{format_optional_number(run.window_effective_start_sec)} 秒起，"
            f"{format_optional_number(run.window_effective_duration_sec)} 秒"
        )
    return "；".join(parts)


def sampling_label(run: RunRecord) -> str:
    """Sampling text from ``standard_tracks_meta.json`` only."""

    if run.sampling_meta_state == "absent":
        return "未导出"
    if run.sampling_meta_state == "unreadable":
        return "元数据无法读取"
    method = run.sampling_method or "未知"
    if run.sampling_rate is None:
        rate = "未知"
    else:
        rate = format_optional_number(run.sampling_rate)
        if run.sampling_rate_unit:
            rate = f"{rate} {run.sampling_rate_unit}"
        else:
            rate = f"{rate}（单位未写明）"
    return f"方式 {method}，采样率 {rate}"


def quality_label(flags: ArtifactFlags) -> str:
    if flags.quality_json and flags.quality_html:
        return "已有"
    if flags.quality_json or flags.quality_html:
        return "部分文件已有"
    return "未生成"


def export_label(flags: ArtifactFlags) -> str:
    if flags.export_complete:
        return "已有"
    if flags.export_partial:
        return "部分文件已有"
    return "未生成"


def video_fps_label(run: RunRecord) -> str:
    """Container frame rate from ``video_meta.json``, not the analysis rate."""

    if run.video_meta_state == "absent":
        return "未写入"
    if run.video_meta_state == "unreadable":
        return "无法读取"
    return format_optional_number(run.video_fps)


def stage_status_label(status: str) -> str:
    return _STATUS_LABELS.get(status, status)


def _iter_run_dirs(root: Path) -> list[Path]:
    manifest = root / MANIFEST_NAME
    try:
        workspace_is_run = manifest.is_file() and not root.is_symlink()
    except OSError:
        workspace_is_run = False
    if workspace_is_run:
        return [root]
    found: list[Path] = []
    _walk(root, root, 0, found)
    return found


def _walk(root: Path, current: Path, depth: int, found: list[Path]) -> None:
    if depth >= MAX_SCAN_DEPTH:
        return
    try:
        children = sorted(current.iterdir(), key=lambda path: path.name)
    except OSError:
        return
    for child in children:
        if child.name.startswith(".") or child.name in _SKIP_DIR_NAMES:
            continue
        try:
            if child.is_symlink() or not child.is_dir():
                continue
            child.resolve().relative_to(root.resolve())
        except (OSError, ValueError):
            continue
        try:
            has_manifest = (child / MANIFEST_NAME).is_file()
        except OSError:
            has_manifest = False
        if has_manifest:
            found.append(child)
            continue
        _walk(root, child, depth + 1, found)


def _load_run(root: Path, run_dir: Path) -> RunRecord:
    relative = _relative_posix(root, run_dir)
    manifest_path = run_dir / MANIFEST_NAME
    payload = _read_object(manifest_path)
    artifacts = _artifact_flags(run_dir)
    sampling_state, sampling_method, sampling_rate, sampling_unit = _sampling(run_dir)
    video_state, video_fps = _video_fps(run_dir)
    if payload is None:
        return RunRecord(
            relative_path=relative,
            directory_name=run_dir.name,
            manifest_readable=False,
            run_id=None,
            created_at=None,
            football_ai_version=None,
            video_filename=None,
            window_start_sec=None,
            window_duration_sec=None,
            window_through_end=False,
            window_effective_start_sec=None,
            window_effective_duration_sec=None,
            stages=(),
            artifacts=artifacts,
            sampling_meta_state=sampling_state,
            sampling_method=sampling_method,
            sampling_rate=sampling_rate,
            sampling_rate_unit=sampling_unit,
            video_meta_state=video_state,
            video_fps=video_fps,
        )
    window = payload.get("window") if isinstance(payload.get("window"), dict) else {}
    through_end = "duration_sec" in window and window.get("duration_sec") is None
    duration = None if through_end else _field_number(window, "duration_sec")
    return RunRecord(
        relative_path=relative,
        directory_name=run_dir.name,
        manifest_readable=True,
        run_id=_optional_text(payload.get("run_id")),
        created_at=_optional_text(payload.get("created_at")),
        football_ai_version=_optional_text(payload.get("football_ai_version")),
        video_filename=video_filename(payload.get("video_path")),
        window_start_sec=_field_number(window, "start_sec"),
        window_duration_sec=duration,
        window_through_end=through_end,
        window_effective_start_sec=_field_number(window, "effective_start_sec"),
        window_effective_duration_sec=_field_number(window, "effective_duration_sec"),
        stages=_stages(payload.get("stages")),
        artifacts=artifacts,
        sampling_meta_state=sampling_state,
        sampling_method=sampling_method,
        sampling_rate=sampling_rate,
        sampling_rate_unit=sampling_unit,
        video_meta_state=video_state,
        video_fps=video_fps,
    )


def _artifact_flags(run_dir: Path) -> ArtifactFlags:
    def present(name: str) -> bool:
        try:
            path = run_dir / name
            return path.is_file() and not path.is_symlink()
        except OSError:
            return False

    annotated = tuple(name for name in ANNOTATED_VIDEOS if present(name))
    return ArtifactFlags(
        quality_json=present(ARTIFACT_FILENAMES["quality_report"]),
        quality_html=present(ARTIFACT_FILENAMES["quality_report_html"]),
        standard_tracks_jsonl=present(ARTIFACT_FILENAMES["standard_tracks"]),
        standard_tracks_meta=present(ARTIFACT_FILENAMES["standard_tracks_meta"]),
        standard_tracks_csv=present(ARTIFACT_FILENAMES["standard_tracks_csv"]),
        report_json=present(ARTIFACT_FILENAMES["report"]),
        report_html=present(ARTIFACT_FILENAMES["report_html"]),
        tracks_jsonl=present(ARTIFACT_FILENAMES["tracks"]),
        video_meta=present(ARTIFACT_FILENAMES["video_meta"]),
        metrics_summary=present(ARTIFACT_FILENAMES["metrics_summary"]),
        players_summary=present(ARTIFACT_FILENAMES["players_summary"]),
        heatmaps_index=present(ARTIFACT_FILENAMES["heatmaps"]),
        annotated=annotated,
    )


def _sampling(run_dir: Path) -> tuple[str, str | None, float | None, str | None]:
    path = run_dir / ARTIFACT_FILENAMES["standard_tracks_meta"]
    if not path.is_file():
        return "absent", None, None, None
    payload = _read_object(path)
    if payload is None:
        return "unreadable", None, None, None
    return (
        "present",
        _optional_text(payload.get("sampling_method")),
        _optional_number(payload.get("sampling_rate")),
        _optional_text(payload.get("sampling_rate_unit")),
    )


def _video_fps(run_dir: Path) -> tuple[str, float | None]:
    path = run_dir / ARTIFACT_FILENAMES["video_meta"]
    if not path.is_file():
        return "absent", None
    payload = _read_object(path)
    if payload is None:
        return "unreadable", None
    return "present", _optional_number(payload.get("fps"))


def _stages(value: object) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, list):
        return ()
    records: list[tuple[str, str]] = []
    for stage in value:
        if not isinstance(stage, dict):
            continue
        name = _optional_text(stage.get("name"))
        status = _optional_text(stage.get("status"))
        if name is None or status is None:
            continue
        records.append((name, status))
    return tuple(records)


def _field_number(mapping: dict[str, object], key: str) -> float | None:
    if key not in mapping:
        return None
    return _optional_number(mapping.get(key))


def _read_object(path: Path) -> dict[str, object] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def _optional_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    return text


def _optional_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def _relative_posix(root: Path, run_dir: Path) -> str:
    try:
        relative = run_dir.resolve().relative_to(root.resolve())
    except (OSError, ValueError):
        return run_dir.name
    text = relative.as_posix()
    if text in {"", "."}:
        return "."
    return text


def _sort_runs(runs: Iterable[RunRecord]) -> list[RunRecord]:
    records = list(runs)
    dated = [run for run in records if run.created_at is not None]
    undated = [run for run in records if run.created_at is None]
    dated.sort(key=lambda run: run.relative_path)
    dated.sort(key=lambda run: run.created_at or "", reverse=True)
    undated.sort(key=lambda run: run.relative_path)
    return dated + undated
