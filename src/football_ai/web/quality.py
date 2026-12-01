"""Read-only data-quality pages for the local workbench.

The pages read ``quality_report.json`` and ``quality_report.html`` when those
files are already in a finished run directory. They do not run the quality
stage and they do not write either file. A null stays empty. A ratio whose
denominator is 0 or null stays empty, even when the file stored 0.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from urllib.parse import quote

from football_ai.web.discovery import WorkspaceScan, find_run, video_filename
from football_ai.web.results import run_directory

HTML_NAME = "quality_report.html"
JSON_NAME = "quality_report.json"

_FILE_LABELS = {
    "present": "已有",
    "absent": "未生成",
    "unreadable": "无法读取",
}
_WARNING_LABELS = {
    "speed_caution": "速度提示",
    "short_supporting_path": "短支撑轨迹",
    "short_visible_track": "短可见轨迹",
    "calibration_invalid": "标定无效",
    "jersey_unknown": "号码未知",
}
_SPAN_LABELS = {
    "with_meter_coordinates": "有坐标",
    "without_meter_coordinates": "无坐标",
}
_ABSENT = {"text": "—", "value": "", "state": "absent"}
_NULL = {"text": "—", "value": "", "state": "null"}
_NOT_IN_REPORT = {
    "tracking_completeness": "不可计算",
    "missing_ratio": "不可计算",
    "interruptions": "不可计算",
    "detection_count": "未知",
    "inferred_count": "未知",
}


def quality_href(relative_path: str) -> str:
    return "/quality/view?path=" + quote(relative_path, safe="")


def quality_file_href(relative_path: str) -> str:
    return (
        "/quality/file?path="
        + quote(relative_path, safe="")
        + "&name="
        + quote(HTML_NAME, safe="")
    )


def quality_link_for_directory(scan: WorkspaceScan, output_dir: object) -> str | None:
    """Link a job output directory to its quality view when a report file exists."""

    if not isinstance(output_dir, str):
        return None
    text = output_dir.strip()
    if not text or text == "未知":
        return None
    try:
        candidate = Path(text).expanduser()
        if not candidate.is_absolute():
            candidate = scan.root / candidate
        resolved = candidate.resolve()
        relative = resolved.relative_to(scan.root.resolve()).as_posix()
    except (OSError, ValueError):
        return None
    if relative in {"", "."}:
        relative = "."
    run = find_run(scan, relative)
    if run is None or not run.artifacts.quality_present:
        return None
    return quality_href(run.relative_path)


def load_quality(run_dir: Path, *, relative_path: str) -> dict[str, object]:
    """Build the template view for one run. This function only reads."""

    json_state, payload = _read_report(run_dir / JSON_NAME)
    html_state = _file_state(run_dir / HTML_NAME)
    html_href = quality_file_href(relative_path) if html_state == "present" else None
    report = _report_view(payload) if isinstance(payload, dict) else None
    return {
        "json_state": json_state,
        "html_state": html_state,
        "json_label": _FILE_LABELS[json_state],
        "html_label": _FILE_LABELS[html_state],
        "json_kind": _file_kind(json_state),
        "html_kind": _file_kind(html_state),
        "html_href": html_href,
        "report": report,
    }


def resolve_quality_html(run_dir: Path, raw_name: object) -> Path | None:
    """Return the existing quality HTML file, or None.

    Only ``quality_report.html`` inside the run directory is served. Symlinks,
    JSON, tracks, exports, and the source video are refused.
    """

    if not isinstance(raw_name, str):
        return None
    name = raw_name.strip().replace("\\", "/")
    if name != HTML_NAME:
        return None
    path = run_dir / HTML_NAME
    try:
        if path.is_symlink():
            return None
        resolved = path.resolve()
        resolved.relative_to(run_dir.resolve())
    except (OSError, ValueError):
        return None
    if not _is_regular_file(resolved):
        return None
    return resolved


def _report_view(payload: dict[str, object]) -> dict[str, object]:
    overview = payload.get("overview") if isinstance(payload.get("overview"), dict) else None
    video = payload.get("video") if isinstance(payload.get("video"), dict) else None
    window = payload.get("window") if isinstance(payload.get("window"), dict) else None
    coordinate = (
        payload.get("coordinate_system") if isinstance(payload.get("coordinate_system"), dict) else None
    )
    jersey = _jersey_view(overview)
    players = _players(payload.get("players"))
    warnings = _warnings(payload.get("warnings"))
    _link_warnings(warnings, players)
    return {
        "run_id": _text(payload.get("run_id")) or "",
        "video_filename": _video_name(video),
        "window_present": window is not None,
        "window": _window_view(window),
        "coordinate_present": coordinate is not None,
        "coordinate_note": _text(coordinate.get("note")) if coordinate else "",
        "pitch_length_m": _number_cell(coordinate, "pitch_length_m"),
        "pitch_width_m": _number_cell(coordinate, "pitch_width_m"),
        "converts_coordinates": _flag_cell(coordinate, "converts_coordinates"),
        "converts_known": coordinate is not None and "converts_coordinates" in coordinate,
        "frame_count_source": _text(payload.get("frame_count_source")) or "",
        "project_ball": _flag_cell(payload, "project_ball"),
        "project_ball_known": isinstance(payload, dict) and "project_ball" in payload,
        "overview_present": overview is not None,
        "overview_unreadable": "overview" in payload and overview is None,
        "metrics": _metrics(overview),
        "jersey": jersey,
        "warnings_state": _list_state(payload, "warnings"),
        "warnings": warnings,
        "shots_state": _list_state(payload, "shots"),
        "shots": _shots(payload.get("shots")),
        "players_state": _list_state(payload, "players"),
        "players": players,
        "balls_state": _list_state(payload, "balls"),
        "balls": _balls(payload.get("balls")),
        "notes_state": _list_state(payload, "notes"),
        "notes": _notes(payload.get("notes")),
        "thresholds_present": isinstance(payload.get("thresholds"), dict),
        "thresholds": _thresholds(payload.get("thresholds")),
        "not_in_report": _not_in_report(),
        "extrapolated_tracks": _flag_cell(
            payload.get("unknown_policy") if isinstance(payload.get("unknown_policy"), dict) else None,
            "extrapolated_tracks",
        ),
        "policy_known": isinstance(payload.get("unknown_policy"), dict),
    }


def _metrics(overview: dict[str, object] | None) -> list[dict[str, object]]:
    if overview is None:
        return []
    rows: list[dict[str, object]] = []
    nested = (
        ("calibration_validity", "shot", "calibration-shot", "标定有效率（镜头）"),
        ("calibration_validity", "frame", "calibration-frame", "标定有效率（帧）"),
        ("calibration_validity", "point", "calibration-point", "标定有效率（点）"),
        ("coordinate_coverage", "overall", "coverage-overall", "真实坐标覆盖（全部）"),
        ("coordinate_coverage", "players", "coverage-players", "真实坐标覆盖（球员）"),
        ("coordinate_coverage", "ball", "coverage-ball", "真实坐标覆盖（球）"),
    )
    for parent_key, child_key, key, label in nested:
        parent = overview.get(parent_key)
        if isinstance(parent, dict) and child_key in parent:
            rows.append(_metric(key, label, parent.get(child_key)))
    if "speed_caution" in overview:
        rows.append(_metric("speed-caution", "速度提示", overview.get("speed_caution")))
    short = overview.get("short_track")
    if isinstance(short, dict):
        if "short_supporting_path" in short:
            rows.append(_metric("short-supporting", "短支撑轨迹", short.get("short_supporting_path")))
        if "short_visible_track" in short:
            rows.append(_metric("short-visible", "短可见轨迹", short.get("short_visible_track")))
    missing = overview.get("no_coordinates")
    if isinstance(missing, dict):
        for child_key, key, label in (
            ("point", "no-coord-point", "无坐标（点）"),
            ("frame", "no-coord-frame", "无坐标（帧）"),
            ("player", "no-coord-player", "无坐标（球员）"),
        ):
            if child_key in missing:
                rows.append(_metric(key, label, missing.get(child_key)))
    return rows


def _metric(key: str, label: str, block: object) -> dict[str, object]:
    parts = _ratio_view(block)
    return {"key": key, "label": label, **parts}


def _ratio_view(block: object) -> dict[str, object]:
    """Show a stored ratio. A 0 or null denominator leaves the ratio empty.

    The ratio is not recomputed from the numerator and denominator.
    """

    if not isinstance(block, dict):
        return {
            "numerator": dict(_ABSENT),
            "denominator": dict(_ABSENT),
            "ratio": dict(_ABSENT),
            "note": "",
        }
    ratio = _number_cell(block, "ratio")
    if "denominator" in block:
        raw_denominator = block.get("denominator")
        if raw_denominator is None or _is_zero(raw_denominator):
            ratio = dict(_NULL)
    return {
        "numerator": _number_cell(block, "numerator"),
        "denominator": _number_cell(block, "denominator"),
        "ratio": ratio,
        "note": _ratio_note(block),
    }


def _ratio_note(block: dict[str, object]) -> str:
    if "enabled" in block and block.get("enabled") is False:
        return "未启用"
    if "denominator" in block and (block.get("denominator") is None or _is_zero(block.get("denominator"))):
        return "不可计算"
    if "threshold_sec" not in block:
        return ""
    number = _finite(block.get("threshold_sec"))
    if number is None:
        return ""
    return f"阈值 {_format_number(number)} 秒"


def _jersey_view(overview: dict[str, object] | None) -> dict[str, object] | None:
    if overview is None or "jersey" not in overview:
        return None
    jersey = overview.get("jersey")
    if not isinstance(jersey, dict):
        return {"readable": False}
    status = _text(jersey.get("status")) or ""
    label = _text(jersey.get("label")) or ""
    acceptance = _ratio_view(jersey.get("acceptance")) if "acceptance" in jersey else None
    return {
        "readable": True,
        "backend": _text_cell(jersey, "backend_used"),
        "status": _text_cell(jersey, "status"),
        "label": _text_cell(jersey, "label"),
        "players": _number_cell(jersey, "players"),
        "average_confidence": _number_cell(jersey, "average_confidence"),
        "confidence_samples": _number_cell(jersey, "confidence_samples"),
        "acceptance": acceptance,
        "not_run": status == "not_run" or bool(label),
        "measured": status == "measured",
    }


def _warnings(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    rows: list[dict[str, object]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        kind = _text(item.get("type")) or ""
        time_range = item.get("time_range") if isinstance(item.get("time_range"), dict) else None
        player_key = _text(item.get("player_key")) or ""
        shot = _id_cell(item, "shot_id")
        rows.append(
            {
                "type": kind,
                "label": _WARNING_LABELS.get(kind, kind),
                "player_key": player_key,
                "player_href": "",
                "shot_id": shot,
                "shot_href": f"#shot-{shot['value']}" if shot["value"] else "",
                "text": _text_cell(item, "text"),
                "reason": _text_cell(item, "reason"),
                "jersey_votes": _number_cell(item, "jersey_votes"),
                "max_speed_mps": _number_cell(item, "max_speed_mps"),
                "start": _number_cell(time_range, "start_timestamp_sec"),
                "end": _number_cell(time_range, "end_timestamp_sec"),
                "frame_start": _number_cell(time_range, "frame_start"),
                "frame_end": _number_cell(time_range, "frame_end"),
            }
        )
    return rows


def _link_warnings(warnings: list[dict[str, object]], players: list[dict[str, object]]) -> None:
    anchors: dict[str, str] = {}
    for player in players:
        key = player.get("key")
        anchor = player.get("anchor")
        if isinstance(key, str) and key and isinstance(anchor, str) and key not in anchors:
            anchors[key] = anchor
    for warning in warnings:
        key = warning.get("player_key")
        if isinstance(key, str) and key in anchors:
            warning["player_href"] = "#" + anchors[key]


def _shots(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    rows: list[dict[str, object]] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            continue
        shot_id = _id_cell(item, "shot_id")
        rows.append(
            {
                "anchor": f"shot-{shot_id['value']}" if shot_id["value"] else f"shot-n{index}",
                "shot_id": shot_id,
                "valid": _flag_cell(item, "valid"),
                "quality": _number_cell(item, "quality"),
                "reason": _text_cell(item, "reason"),
                "start": _number_cell(item, "start_timestamp_sec"),
                "end": _number_cell(item, "end_timestamp_sec"),
                "frame_start": _number_cell(item, "frame_start"),
                "frame_end": _number_cell(item, "frame_end"),
                "frames_evaluated": _number_cell(item, "frames_evaluated"),
                "frames_valid": _number_cell(item, "frames_valid"),
                "spans": _spans(item.get("spans")),
            }
        )
    return rows


def _spans(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    rows: list[dict[str, object]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        kind = _text(item.get("kind")) or ""
        rows.append(
            {
                "kind": kind,
                "kind_label": _SPAN_LABELS.get(kind, kind),
                "start": _number_cell(item, "start_timestamp_sec"),
                "end": _number_cell(item, "end_timestamp_sec"),
                "frame_start": _number_cell(item, "frame_start"),
                "frame_end": _number_cell(item, "frame_end"),
            }
        )
    return rows


def _players(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    rows: list[dict[str, object]] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            continue
        time_range = item.get("visible_time_range") if isinstance(item.get("visible_time_range"), dict) else None
        distance = _number_cell(item, "distance_m")
        speed = _number_cell(item, "max_speed_mps")
        sprint_count = _number_cell(item, "sprint_count")
        sprint_distance = _number_cell(item, "sprint_distance_m")
        sprint_duration = _number_cell(item, "sprint_duration_sec")
        rows.append(
            {
                "anchor": f"player-{index}",
                "key": _text(item.get("player_key")) or "",
                "team_id": _id_cell(item, "team_id"),
                "jersey_number": _id_cell(item, "jersey_number"),
                "jersey_confidence": _number_cell(item, "jersey_confidence"),
                "jersey_votes": _number_cell(item, "jersey_votes"),
                "frames_seen": _number_cell(item, "frames_seen"),
                "calibrated_frames": _number_cell(item, "calibrated_frames"),
                "calibration_coverage": _number_cell(item, "calibration_coverage"),
                "distance_m": distance,
                "distance_credibility": _credibility(distance),
                "max_speed_mps": speed,
                "speed_credibility": _credibility(speed),
                "sprint_count": sprint_count,
                "sprint_count_credibility": _credibility(sprint_count),
                "sprint_distance_m": sprint_distance,
                "sprint_distance_credibility": _credibility(sprint_distance),
                "sprint_duration_sec": sprint_duration,
                "sprint_duration_credibility": _credibility(sprint_duration),
                "supporting_samples": _number_cell(item, "supporting_samples"),
                "supporting_duration_sec": _number_cell(item, "supporting_duration_sec"),
                "no_coordinates": _flag_cell(item, "no_coordinates"),
                "short_supporting_path": _flag_cell(item, "short_supporting_path"),
                "short_visible_track": _flag_cell(item, "short_visible_track"),
                "visible_duration_sec": _number_cell(item, "visible_duration_sec"),
                "visible_start": _number_cell(time_range, "start_timestamp_sec"),
                "visible_end": _number_cell(time_range, "end_timestamp_sec"),
                "missing_ratio": {"text": "不可计算", "value": "", "state": "null"},
                "interruptions": {"text": "不可计算", "value": "", "state": "null"},
                "speed_caution": _text_cell(item, "speed_caution"),
            }
        )
    return rows


def _balls(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    rows: list[dict[str, object]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        rows.append(
            {
                "entity_id": _id_cell(item, "entity_id"),
                "track_id": _id_cell(item, "track_id"),
                "frames_seen": _number_cell(item, "frames_seen"),
                "calibrated_frames": _number_cell(item, "calibrated_frames"),
                "calibration_coverage": _number_cell(item, "calibration_coverage"),
                "no_coordinates": _flag_cell(item, "no_coordinates"),
            }
        )
    return rows


def _notes(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [note.strip() for note in value if isinstance(note, str) and note.strip()]


def _thresholds(value: object) -> list[dict[str, object]]:
    if not isinstance(value, dict):
        return []
    rows: list[dict[str, object]] = []
    numbers = (
        ("min_speed_samples", "速度样本下限"),
        ("sprint_min_duration_sec", "冲刺最短时长（秒）"),
        ("short_visible_track_sec", "短可见轨迹（秒）"),
    )
    for key, label in numbers:
        if key not in value:
            continue
        cell = _number_cell(value, key)
        rows.append({"key": key, "label": label, "text": cell["text"], "value": cell["value"]})
    if "short_visible_track_enabled" in value:
        cell = _flag_cell(value, "short_visible_track_enabled")
        rows.append(
            {
                "key": "short_visible_track_enabled",
                "label": "短可见轨迹已启用",
                "text": cell["text"],
                "value": cell["value"],
            }
        )
    return rows


def _window_view(window: dict[str, object] | None) -> dict[str, dict[str, str]]:
    return {
        "start_sec": _number_cell(window, "start_sec"),
        "duration_sec": _number_cell(window, "duration_sec"),
        "effective_start_sec": _number_cell(window, "effective_start_sec"),
        "effective_duration_sec": _number_cell(window, "effective_duration_sec"),
    }


def _video_name(video: dict[str, object] | None) -> str:
    """File name only. A full path inside the report is not shown."""

    if video is None or "path" not in video:
        return ""
    return video_filename(video.get("path")) or ""


def _list_state(payload: dict[str, object], key: str) -> str:
    if key not in payload:
        return "absent"
    if isinstance(payload.get(key), list):
        return "present"
    return "unreadable"


def _read_report(path: Path) -> tuple[str, dict[str, object] | None]:
    state = _file_state(path)
    if state != "present":
        return state, None
    payload = _read_json_value(path)
    if not isinstance(payload, dict):
        return "unreadable", None
    return "present", payload


def _read_json_value(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None


def _file_kind(state: str) -> str:
    if state == "present":
        return "ok"
    if state == "unreadable":
        return "bad"
    return "no"


def _file_state(path: Path) -> str:
    try:
        if path.is_symlink():
            return "unreadable"
        if not path.exists():
            return "absent"
        if not path.is_file():
            return "unreadable"
    except OSError:
        return "unreadable"
    return "present"


def _is_regular_file(path: Path) -> bool:
    try:
        if path.is_symlink() or not path.is_file():
            return False
    except OSError:
        return False
    return True


def _not_in_report() -> dict[str, dict[str, str]]:
    """Labels for facts the quality report does not store.

    These stay empty. The page does not estimate them from tracks.
    """

    return {
        key: {"text": label, "value": "", "state": "null" if label == "不可计算" else "absent"}
        for key, label in _NOT_IN_REPORT.items()
    }


def _credibility(cell: dict[str, str]) -> dict[str, str]:
    """Say whether a stored running-metric value can be shown.

    A number, including 0, was recorded. Null means the report left it
    uncomputable. A missing key was not in the report at all.
    """

    if cell.get("state") == "value":
        return {"text": "已记录", "value": "recorded"}
    if cell.get("state") == "null":
        return {"text": "不可计算", "value": "not_computable"}
    return {"text": "未知", "value": "unknown"}


def _number_cell(mapping: dict[str, object] | None, key: str) -> dict[str, str]:
    if mapping is None or key not in mapping:
        return dict(_ABSENT)
    number = _finite(mapping.get(key))
    if number is None:
        return dict(_NULL)
    rendered = _format_number(number)
    return {"text": rendered, "value": rendered, "state": "value"}


def _format_cell(number: float | None) -> dict[str, str]:
    if number is None:
        return dict(_NULL)
    rendered = _format_number(number)
    return {"text": rendered, "value": rendered, "state": "value"}


def _id_cell(mapping: dict[str, object] | None, key: str) -> dict[str, str]:
    """An identifier. ``0`` is a real id. Null and booleans stay empty."""

    if mapping is None or key not in mapping:
        return dict(_ABSENT)
    value = mapping.get(key)
    if value is None:
        return dict(_NULL)
    if isinstance(value, bool):
        return dict(_NULL)
    if isinstance(value, int):
        rendered = str(value)
        return {"text": rendered, "value": rendered, "state": "value"}
    if isinstance(value, str) and value.strip():
        rendered = value.strip()
        return {"text": rendered, "value": rendered, "state": "value"}
    return dict(_NULL)


def _text_cell(mapping: dict[str, object] | None, key: str) -> dict[str, str]:
    if mapping is None or key not in mapping:
        return dict(_ABSENT)
    text = _text(mapping.get(key))
    if text is None:
        return dict(_NULL)
    return {"text": text, "value": text, "state": "value"}


def _flag_cell(mapping: dict[str, object] | None, key: str) -> dict[str, str]:
    if mapping is None or key not in mapping:
        return dict(_ABSENT)
    value = mapping.get(key)
    if value is True:
        return {"text": "是", "value": "true", "state": "value"}
    if value is False:
        return {"text": "否", "value": "false", "state": "value"}
    return dict(_NULL)


def _format_number(value: float) -> str:
    if isinstance(value, float):
        number = round(value, 6)
        if number == 0:
            return "0"
        if number.is_integer():
            return str(int(number))
        rendered = f"{number:.6f}".rstrip("0").rstrip(".")
        return rendered or "0"
    return str(value)


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def _is_zero(value: object) -> bool:
    number = _finite(value)
    return number is not None and number == 0.0


def _text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None
