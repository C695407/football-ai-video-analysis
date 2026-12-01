"""Read an existing quality_report.json for display.

Numbers are copied from the file. A missing or null ratio stays unknown.
This module does not rebuild the report or read tracks.jsonl.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

_ROWS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("标定有效率（镜头）", ("overview", "calibration_validity", "shot")),
    ("标定有效率（帧）", ("overview", "calibration_validity", "frame")),
    ("标定有效率（点）", ("overview", "calibration_validity", "point")),
    ("真实坐标覆盖（全部）", ("overview", "coordinate_coverage", "overall")),
    ("真实坐标覆盖（球员）", ("overview", "coordinate_coverage", "players")),
    ("真实坐标覆盖（球）", ("overview", "coordinate_coverage", "ball")),
    ("速度提示", ("overview", "speed_caution")),
    ("短支撑轨迹", ("overview", "short_track", "short_supporting_path")),
    ("短可见轨迹", ("overview", "short_track", "short_visible_track")),
    ("无坐标（点）", ("overview", "no_coordinates", "point")),
    ("无坐标（帧）", ("overview", "no_coordinates", "frame")),
    ("无坐标（球员）", ("overview", "no_coordinates", "player")),
)

_WARNING_LABELS = {
    "speed_caution": "速度提示",
    "short_supporting_path": "短支撑轨迹",
    "short_visible_track": "短可见轨迹",
    "calibration_invalid": "标定无效",
    "jersey_unknown": "号码未知",
}


def load_quality_report(path: Path) -> dict[str, Any]:
    """Return a template payload. ``state`` is ok, missing, or unreadable."""

    if not path.is_file() or path.is_symlink():
        return {"state": "missing", "metrics": [], "warnings": None, "jersey": "未知"}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {"state": "unreadable", "metrics": [], "warnings": None, "jersey": "未知"}
    if not isinstance(payload, dict):
        return {"state": "unreadable", "metrics": [], "warnings": None, "jersey": "未知"}
    overview = payload.get("overview") if isinstance(payload.get("overview"), dict) else {}
    return {
        "state": "ok",
        "run_id": _text(payload.get("run_id")),
        "metrics": [_metric(label, _dig(payload, keys)) for label, keys in _ROWS],
        "jersey": _jersey(overview.get("jersey")),
        "warnings": _warnings(payload),
    }


def _metric(label: str, block: Any) -> dict[str, str]:
    ratio = block if isinstance(block, dict) else {}
    return {
        "label": label,
        "numerator": _count(ratio.get("numerator")) if isinstance(block, dict) else "未知",
        "denominator": _count(ratio.get("denominator")) if isinstance(block, dict) else "未知",
        "ratio": _number(ratio.get("ratio")) if isinstance(block, dict) else "未知",
    }


def _jersey(value: Any) -> str:
    if not isinstance(value, dict):
        return "未知"
    backend = _text(value.get("backend_used")) or "未知"
    if value.get("status") == "not_run" or value.get("label"):
        return f"号码识别未运行 / 置信度未知。后端：{backend}。平均置信度留空。"
    confidence = value.get("average_confidence")
    if _number(confidence) == "未知":
        return f"平均置信度未知。后端：{backend}。"
    return f"平均置信度 {_number(confidence)}。后端：{backend}。没有置信度的球员不按 0 计入。"


def _warnings(payload: dict[str, Any]) -> list[str] | None:
    if "warnings" not in payload:
        return None
    raw = payload.get("warnings")
    if not isinstance(raw, list):
        return None
    lines: list[str] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        label = _WARNING_LABELS.get(kind, "提示") if isinstance(kind, str) else "提示"
        player = _text(item.get("player_key"))
        lines.append(label if not player else f"{label} · 球员 {player}")
    return lines


def _dig(payload: dict[str, Any], keys: tuple[str, ...]) -> Any:
    current: Any = payload
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def _count(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, int):
        return "未知"
    return str(value)


def _number(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "未知"
    if isinstance(value, float) and not math.isfinite(value):
        return "未知"
    return format(value, "g")


def _text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None
