"""Read-only match results for the local workbench.

The page reads artifacts the engine already wrote. It does not recompute
distance, redraw heatmaps, encode a video, or write a run directory.
Pitch coordinates in ``tracks.jsonl`` use the near-sideline / left goal-line
corner as the origin. A center-origin pair is shown only when both metre
values exist:

``x = pitch_x_m - pitch_length_m/2``
``y = pitch_y_m - pitch_width_m/2``

Null is never substituted with 0 before that subtraction. Y is not flipped
and is not clipped to the pitch. A box in ``tracks.jsonl`` is a detection
even when its metre coordinates are null. A box marked inferred is not
labeled detected.
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from urllib.parse import quote

from football_ai.web.discovery import ANNOTATED_VIDEOS, ArtifactFlags, WorkspaceScan, find_run

_HEATMAP_NAME = re.compile(r"heatmaps/[A-Za-z0-9._-]{1,120}\.png\Z")
_MAX_TABLE_ROWS = 80
_MAX_SPECIAL_ROWS = 40
_MAX_PLOT_POINTS = 2000

_CLASS_LABELS = {
    "player": "球员",
    "goalkeeper": "门将",
    "referee": "裁判",
    "staff": "场边人员",
    "ball": "球",
}
_SOURCE_LABELS = {
    "detected": "检测",
    "inferred": "推断",
    "not_detected": "不是检测",
    "other": "其他",
}
_TEAM_FILLS = {"0": "#1A1D21", "1": "#8E96A3"}


def results_href(relative_path: str) -> str:
    return "/results/view?path=" + quote(relative_path, safe="")


def media_href(relative_path: str, name: str) -> str:
    return (
        "/results/media?path="
        + quote(relative_path, safe="")
        + "&name="
        + quote(name, safe="/")
    )


def has_result_artifacts(flags: ArtifactFlags) -> bool:
    """True when the run has something the results page can show."""

    return bool(
        flags.tracks_jsonl
        or flags.metrics_summary
        or flags.players_summary
        or flags.heatmaps_index
        or flags.report_json
        or flags.report_html
        or flags.annotated
    )


def results_link_for_directory(scan: WorkspaceScan, output_dir: object) -> str | None:
    """Link a job output directory to its results view, when artifacts exist."""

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
    if run is None or not has_result_artifacts(run.artifacts):
        return None
    return results_href(run.relative_path)


def run_directory(scan: WorkspaceScan, relative_path: str) -> Path | None:
    """Resolve a discovered run directory. Symlinks and escapes are refused."""

    try:
        root = scan.root.resolve()
    except OSError:
        return None
    candidate = root if relative_path == "." else root.joinpath(*relative_path.split("/"))
    try:
        if candidate.is_symlink():
            return None
        resolved = candidate.resolve()
        resolved.relative_to(root)
    except (OSError, ValueError):
        return None
    if not resolved.is_dir():
        return None
    return resolved


def center_xy(
    pitch_x: float | None,
    pitch_y: float | None,
    length_m: float | None,
    width_m: float | None,
) -> tuple[float | None, float | None]:
    """Shift a corner-origin point to the pitch center.

    Both metre coordinates and both pitch dimensions are required. A missing
    value stays missing. The result is not clipped and y is not negated.
    """

    if pitch_x is None or pitch_y is None or length_m is None or width_m is None:
        return None, None
    if length_m <= 0 or width_m <= 0:
        return None, None
    return (
        _round_meters(pitch_x - (length_m / 2.0)),
        _round_meters(pitch_y - (width_m / 2.0)),
    )


def load_result(run_dir: Path, *, relative_path: str, video: str | None = None) -> dict[str, object]:
    """Build the template view for one run. This function only reads."""

    calibration = _read_json_object(run_dir / "calibration.json")
    report = _read_json_object(run_dir / "report.json")
    heatmap_payload = _read_json_object(run_dir / "heatmaps" / "index.json")
    length_m, width_m = _pitch_size(calibration, heatmap_payload, report)
    identities = _read_identities(run_dir / "identities.json")
    tracks = _read_tracks(
        run_dir / "tracks.jsonl",
        length_m=length_m,
        width_m=width_m,
        identities=identities,
    )
    players, physical_source, units, physical_notes = _load_players(run_dir)
    heatmaps = _heatmaps(run_dir, heatmap_payload, relative_path)
    videos = _annotated_videos(run_dir)
    selected = video if video in videos else (videos[0] if videos else None)
    plot = None
    if length_m is not None and width_m is not None:
        plot = _svg_pitch(length_m, width_m, tracks["plot_points"])
    totals = _totals(report)
    return {
        "pitch_length_m": _metric(length_m),
        "pitch_width_m": _metric(width_m),
        "pitch_known": length_m is not None and width_m is not None,
        "formula_x": "x = pitch_x_m - pitch_length_m/2",
        "formula_y": "y = pitch_y_m - pitch_width_m/2",
        "y_flipped": False,
        "clips_y": False,
        "tracks_state": tracks["state"],
        "track_note": tracks["note"],
        "detected": tracks["detected"],
        "inferred": tracks["inferred"],
        "other_sources": tracks["other_sources"],
        "with_coordinates": tracks["with_coordinates"],
        "without_coordinates": tracks["without_coordinates"],
        "table_truncated": tracks["table_truncated"],
        "plot_truncated": tracks["plot_truncated"],
        "points": tracks["points"],
        "plot": plot,
        "players": players,
        "physical_source": physical_source,
        "physical_notes": physical_notes,
        "distance_unit": units[0],
        "speed_unit": units[1],
        "distance_header": "距离（米）" if units[0] == "m" else f"距离（{units[0]}）",
        "speed_header": "最高速度（米/秒）" if units[1] == "m/s" else f"最高速度（{units[1]}）",
        "totals": totals,
        "heatmaps_state": heatmaps["state"],
        "heatmaps": heatmaps["items"],
        "videos": [
            {
                "name": name,
                "href": media_href(relative_path, name),
                "view_href": results_href(relative_path) + "&video=" + quote(name, safe=""),
                "selected": name == selected,
            }
            for name in videos
        ],
        "video": None
        if selected is None
        else {"name": selected, "href": media_href(relative_path, selected)},
        "video_missing": selected is None,
        "report_html": _is_regular_file(run_dir / "report.html"),
        "report_json": isinstance(report, dict),
    }


def resolve_media(run_dir: Path, raw_name: object) -> Path | None:
    """Return one heatmap PNG or annotated video inside the run, else None.

    Quality reports, track exports, and the source video are not served.
    """

    if not isinstance(raw_name, str):
        return None
    name = raw_name.strip().replace("\\", "/")
    if name in ANNOTATED_VIDEOS:
        allowed = True
    elif _HEATMAP_NAME.fullmatch(name) and name in _indexed_heatmap_paths(run_dir):
        allowed = True
    else:
        return None
    if not allowed:
        return None
    path = run_dir.joinpath(*name.split("/"))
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


def media_type_for(path: Path) -> str:
    if path.suffix.lower() == ".png":
        return "image/png"
    if path.suffix.lower() == ".mp4":
        return "video/mp4"
    return "application/octet-stream"


def _read_tracks(
    path: Path,
    *,
    length_m: float | None,
    width_m: float | None,
    identities: tuple[dict[str, dict[str, object]], dict[int, dict[str, object]]],
) -> dict[str, object]:
    empty = {
        "state": "absent",
        "note": "",
        "detected": 0,
        "inferred": 0,
        "other_sources": 0,
        "with_coordinates": 0,
        "without_coordinates": 0,
        "table_truncated": False,
        "plot_truncated": False,
        "points": [],
        "plot_points": [],
    }
    if not path.exists():
        return empty
    if not _is_regular_file(path):
        empty["state"] = "unreadable"
        return empty
    by_key, by_entity = identities
    detected = 0
    inferred = 0
    other_sources = 0
    with_coordinates = 0
    without_coordinates = 0
    bad_lines = 0
    points: list[dict[str, object]] = []
    specials = 0
    plot_points: list[dict[str, object]] = []
    table_truncated = False
    plot_truncated = False
    try:
        handle = path.open(encoding="utf-8")
    except OSError:
        empty["state"] = "unreadable"
        return empty
    with handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                bad_lines += 1
                continue
            if not isinstance(payload, dict):
                bad_lines += 1
                continue
            boxes = payload.get("tracks")
            if not isinstance(boxes, list):
                continue
            frame = _optional_int(payload.get("frame_idx"))
            timestamp = _finite_number(payload.get("timestamp_sec"))
            for box in boxes:
                if not isinstance(box, dict):
                    continue
                source = _box_source(box)
                if source == "detected":
                    detected += 1
                elif source == "inferred":
                    inferred += 1
                else:
                    other_sources += 1
                pitch_x = _coord(box.get("pitch_x_m")) if "pitch_x_m" in box else None
                pitch_y = _coord(box.get("pitch_y_m")) if "pitch_y_m" in box else None
                paired = pitch_x is not None and pitch_y is not None
                if paired:
                    with_coordinates += 1
                else:
                    without_coordinates += 1
                center_x, center_y = center_xy(pitch_x, pitch_y, length_m, width_m)
                outside = _outside(pitch_x, pitch_y, length_m, width_m)
                identity = _identity_for(box, by_key, by_entity)
                row = _point_row(
                    frame=frame,
                    timestamp=timestamp,
                    box=box,
                    source=source,
                    pitch_x=pitch_x,
                    pitch_y=pitch_y,
                    center_x=center_x,
                    center_y=center_y,
                    outside=outside,
                    identity=identity,
                )
                special = source != "detected" or not paired or outside
                if len(points) < _MAX_TABLE_ROWS or (special and specials < _MAX_SPECIAL_ROWS):
                    points.append(row)
                    if special:
                        specials += 1
                else:
                    table_truncated = True
                if center_x is not None and center_y is not None:
                    if len(plot_points) < _MAX_PLOT_POINTS:
                        plot_points.append(
                            {
                                "x": center_x,
                                "y": center_y,
                                "source": source,
                                "x_value": row["x"]["value"],
                                "y_value": row["y"]["value"],
                                "fill": _dot_fill(source, box.get("class_name"), box.get("team_id")),
                                "outside": outside,
                            }
                        )
                    else:
                        plot_truncated = True
    note = ""
    if bad_lines:
        note = f"有 {bad_lines} 行无法读取，这些行没有被当成坐标 0。"
    return {
        "state": "present",
        "note": note,
        "detected": detected,
        "inferred": inferred,
        "other_sources": other_sources,
        "with_coordinates": with_coordinates,
        "without_coordinates": without_coordinates,
        "table_truncated": table_truncated,
        "plot_truncated": plot_truncated,
        "points": points,
        "plot_points": plot_points,
    }


def _point_row(
    *,
    frame: int | None,
    timestamp: float | None,
    box: dict[str, object],
    source: str,
    pitch_x: float | None,
    pitch_y: float | None,
    center_x: float | None,
    center_y: float | None,
    outside: bool,
    identity: dict[str, object] | None,
) -> dict[str, object]:
    player_key = _text(box.get("player_key"))
    if player_key is None and identity is not None:
        player_key = _text(identity.get("player_key"))
    jersey = _jersey(box.get("jersey_number")) if "jersey_number" in box else None
    if jersey is None and identity is not None:
        jersey = _jersey(identity.get("jersey_number"))
    class_name = _text(box.get("class_name")) or ""
    return {
        "source": source,
        "source_label": _SOURCE_LABELS.get(source, "其他"),
        "class_label": _CLASS_LABELS.get(class_name, class_name or "未知"),
        "player": player_key or "",
        "jersey": _metric_text(jersey),
        "frame": _metric(frame),
        "time": _metric(timestamp),
        "pitch_x": _metric(pitch_x),
        "pitch_y": _metric(pitch_y),
        "x": _metric(center_x),
        "y": _metric(center_y),
        "outside": outside,
    }


def _box_source(box: dict[str, object]) -> str:
    """A tracks.jsonl box is a detection unless it says otherwise.

    ``inferred`` is never returned as ``detected``, even if another flag conflicts.
    """

    source = box.get("source")
    source_text = source.strip() if isinstance(source, str) else ""
    if source_text == "inferred":
        return "inferred"
    if box.get("is_detected") is False:
        return "not_detected"
    if source_text and source_text != "detected":
        return "other"
    return "detected"


def _outside(
    pitch_x: float | None,
    pitch_y: float | None,
    length_m: float | None,
    width_m: float | None,
) -> bool:
    if length_m is None or width_m is None:
        return False
    if pitch_x is not None and (pitch_x < 0 or pitch_x > length_m):
        return True
    if pitch_y is not None and (pitch_y < 0 or pitch_y > width_m):
        return True
    return False


def _dot_fill(source: str, class_name: object, team_id: object) -> str:
    if source == "inferred":
        return "#8C3A3A"
    if class_name == "ball":
        return "#3A414A"
    if isinstance(team_id, int) and not isinstance(team_id, bool):
        return _TEAM_FILLS.get(str(team_id), "#6A7380")
    return "#6A7380"


def _svg_pitch(
    length_m: float,
    width_m: float,
    dots: list[dict[str, object]],
) -> dict[str, object]:
    """Draw +y toward the top of the figure. Stored y is not negated."""

    half_l = length_m / 2.0
    half_w = width_m / 2.0
    xs = [-half_l, half_l]
    ys = [-half_w, half_w]
    for dot in dots:
        xs.append(float(dot["x"]))
        ys.append(float(dot["y"]))
    min_x = min(xs)
    max_x = max(xs)
    min_y = min(ys)
    max_y = max(ys)
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)
    pad_x = max(span_x * 0.06, 1.0)
    pad_y = max(span_y * 0.08, 1.0)
    min_x -= pad_x
    max_x += pad_x
    min_y -= pad_y
    max_y += pad_y
    span_x = max_x - min_x
    span_y = max_y - min_y
    width_px = 720.0
    height_px = max(220.0, width_px * span_y / span_x)

    def sx(value: float) -> float:
        return (value - min_x) / span_x * width_px

    def sy(value: float) -> float:
        return (max_y - value) / span_y * height_px

    def rectangle(x0: float, y0: float, x1: float, y1: float) -> dict[str, float]:
        left = sx(x0)
        right = sx(x1)
        top = sy(max(y0, y1))
        bottom = sy(min(y0, y1))
        return {
            "x": round(min(left, right), 2),
            "y": round(min(top, bottom), 2),
            "w": round(abs(right - left), 2),
            "h": round(abs(bottom - top), 2),
        }

    boxes: list[dict[str, float]] = []
    box_depth = 16.5
    box_half = 20.16
    if box_depth < length_m and box_half <= half_w:
        boxes.append(rectangle(-half_l, -box_half, -half_l + box_depth, box_half))
        boxes.append(rectangle(half_l - box_depth, -box_half, half_l, box_half))
    circle = None
    if 9.15 < half_l and 9.15 < half_w:
        circle = {
            "cx": round(sx(0.0), 2),
            "cy": round(sy(0.0), 2),
            "r": round(abs(sx(9.15) - sx(0.0)), 2),
        }
    rendered = []
    for dot in dots:
        rendered.append(
            {
                "cx": round(sx(float(dot["x"])), 2),
                "cy": round(sy(float(dot["y"])), 2),
                "source": dot["source"],
                "x_value": dot["x_value"],
                "y_value": dot["y_value"],
                "fill": dot["fill"],
                "outside": dot["outside"],
            }
        )
    halfway = {
        "x1": round(sx(0.0), 2),
        "y1": round(sy(-half_w), 2),
        "x2": round(sx(0.0), 2),
        "y2": round(sy(half_w), 2),
    }
    return {
        "width": round(width_px, 2),
        "height": round(height_px, 2),
        "pitch": rectangle(-half_l, -half_w, half_l, half_w),
        "halfway": halfway,
        "circle": circle,
        "boxes": boxes,
        "dots": rendered,
    }


def _load_players(
    run_dir: Path,
) -> tuple[list[dict[str, object]], str | None, tuple[str, str], list[str]]:
    notes: list[str] = []
    metrics_path = run_dir / "metrics_summary.json"
    if metrics_path.exists():
        payload = _read_json_object(metrics_path)
        rows = None if not isinstance(payload, dict) else _players_from_object(payload)
        if rows is not None:
            return rows, "metrics_summary.json", _units(payload), notes
        notes.append("metrics_summary.json 无法读取，没有把空跑动写成 0。")
    report_path = run_dir / "report.json"
    if report_path.exists():
        payload = _read_json_object(report_path)
        rows = None if not isinstance(payload, dict) else _players_from_object(payload)
        if rows is not None:
            return rows, "report.json", _units(payload if isinstance(payload, dict) else {}), notes
        notes.append("report.json 无法读取，没有把空跑动写成 0。")
    csv_path = run_dir / "players_summary.csv"
    if csv_path.exists():
        rows = _players_from_csv(csv_path)
        if rows is not None:
            notes.append("跑动数字来自 players_summary.csv。空单元格仍是空的。")
            return rows, "players_summary.csv", ("m", "m/s"), notes
        notes.append("players_summary.csv 无法读取，没有把空跑动写成 0。")
    return [], None, ("m", "m/s"), notes


def _players_from_object(payload: dict[str, object]) -> list[dict[str, object]] | None:
    players = payload.get("players")
    if not isinstance(players, list):
        return None
    return [_player_from_mapping(item) for item in players if isinstance(item, dict)]


def _players_from_csv(path: Path) -> list[dict[str, object]] | None:
    if not _is_regular_file(path):
        return None
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            return [_player_from_csv(row) for row in reader]
    except (OSError, UnicodeError, csv.Error):
        return None


def _player_from_mapping(item: dict[str, object]) -> dict[str, object]:
    return _player_row(
        player_key=_text(item.get("player_key")),
        entity_id=_optional_int(item.get("entity_id")),
        track_id=_optional_int(item.get("track_id")),
        team=_team(item.get("team")),
        jersey=_jersey(item.get("jersey_number")),
        distance_m=_non_negative(item.get("distance_m")),
        max_speed_mps=_non_negative(item.get("max_speed_mps")),
        sprint_count=_count(item.get("sprint_count")),
        sprint_distance_m=_non_negative(item.get("sprint_distance_m")),
        sprint_duration_sec=_non_negative(item.get("sprint_duration_sec")),
        speed_caution=_text(item.get("speed_caution")),
    )


def _player_from_csv(item: dict[str, str]) -> dict[str, object]:
    return _player_row(
        player_key=_text(item.get("player_key")),
        entity_id=_csv_int(item.get("entity_id")),
        track_id=_csv_int(item.get("track_id")),
        team=_text(item.get("team")),
        jersey=_text(item.get("jersey_number")),
        distance_m=_csv_non_negative(item.get("distance_m")),
        max_speed_mps=_csv_non_negative(item.get("max_speed_mps")),
        sprint_count=_csv_int(item.get("sprint_count")),
        sprint_distance_m=_csv_non_negative(item.get("sprint_distance_m")),
        sprint_duration_sec=_csv_non_negative(item.get("sprint_duration_sec")),
        speed_caution=None,
    )


def _player_row(
    *,
    player_key: str | None,
    entity_id: int | None,
    track_id: int | None,
    team: str | None,
    jersey: str | None,
    distance_m: float | None,
    max_speed_mps: float | None,
    sprint_count: int | None,
    sprint_distance_m: float | None,
    sprint_duration_sec: float | None,
    speed_caution: str | None,
) -> dict[str, object]:
    if player_key:
        key = player_key
    elif entity_id is not None:
        key = f"E{entity_id}"
    elif track_id is not None:
        key = f"track-{track_id}"
    else:
        key = "未知"
    return {
        "key": key,
        "team": team or "",
        "jersey": _metric_text(jersey),
        "distance_m": _metric(distance_m),
        "max_speed_mps": _metric(max_speed_mps),
        "sprint_count": _metric(sprint_count),
        "sprint_distance_m": _metric(sprint_distance_m),
        "sprint_duration_sec": _metric(sprint_duration_sec),
        "speed_caution": speed_caution or "",
    }


def _totals(report: dict[str, object] | str | None) -> dict[str, object] | None:
    if not isinstance(report, dict):
        return None
    totals = report.get("totals")
    if not isinstance(totals, dict):
        return None
    return {
        "distance_m": _metric(_non_negative(totals.get("distance_m"))),
        "max_speed_mps": _metric(_non_negative(totals.get("max_speed_mps"))),
        "sprint_count": _metric(_count(totals.get("sprint_count"))),
        "sprint_distance_m": _metric(_non_negative(totals.get("sprint_distance_m"))),
        "sprint_duration_sec": _metric(_non_negative(totals.get("sprint_duration_sec"))),
    }


def _heatmaps(run_dir: Path, payload: dict[str, object] | str | None, relative_path: str) -> dict[str, object]:
    index = run_dir / "heatmaps" / "index.json"
    if not index.exists():
        return {"state": "absent", "items": []}
    if not isinstance(payload, dict):
        return {"state": "unreadable", "items": []}
    items = payload.get("heatmaps")
    if not isinstance(items, list):
        return {"state": "unreadable", "items": []}
    rows: list[dict[str, object]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_path = item.get("path")
        name = raw_path if isinstance(raw_path, str) else ""
        safe = name.strip().replace("\\", "/")
        if _HEATMAP_NAME.fullmatch(safe) is None:
            continue
        label = _text(item.get("name")) or safe.rsplit("/", 1)[-1]
        kind = _text(item.get("kind")) or ""
        exists = _is_regular_file(run_dir / safe)
        rows.append(
            {
                "name": label,
                "kind": kind,
                "file": safe,
                "exists": exists,
                "href": media_href(relative_path, safe) if exists else "",
                "alt": _heatmap_alt(label, kind),
            }
        )
    return {"state": "present", "items": rows}


def _heatmap_alt(name: str, kind: str) -> str:
    if kind == "overview":
        return "全场热力图"
    if kind == "team":
        return f"队伍热力图 {name}"
    if kind == "player":
        return f"球员热力图 {name}"
    return f"热力图 {name}"


def _indexed_heatmap_paths(run_dir: Path) -> set[str]:
    payload = _read_json_object(run_dir / "heatmaps" / "index.json")
    if not isinstance(payload, dict) or not isinstance(payload.get("heatmaps"), list):
        return set()
    found: set[str] = set()
    for item in payload["heatmaps"]:
        if not isinstance(item, dict):
            continue
        raw_path = item.get("path")
        if not isinstance(raw_path, str):
            continue
        safe = raw_path.strip().replace("\\", "/")
        if _HEATMAP_NAME.fullmatch(safe):
            found.add(safe)
    return found


def _annotated_videos(run_dir: Path) -> list[str]:
    found: list[str] = []
    for name in ANNOTATED_VIDEOS:
        if _is_regular_file(run_dir / name):
            found.append(name)
    return found


def _pitch_size(
    calibration: dict[str, object] | str | None,
    heatmaps: dict[str, object] | str | None,
    report: dict[str, object] | str | None,
) -> tuple[float | None, float | None]:
    for source in (calibration, heatmaps, report):
        if not isinstance(source, dict):
            continue
        length_m = _positive(source.get("pitch_length_m"))
        width_m = _positive(source.get("pitch_width_m"))
        if length_m is not None and width_m is not None:
            return length_m, width_m
    return None, None


def _read_identities(
    path: Path,
) -> tuple[dict[str, dict[str, object]], dict[int, dict[str, object]]]:
    payload = _read_json_value(path)
    by_key: dict[str, dict[str, object]] = {}
    by_entity: dict[int, dict[str, object]] = {}
    if not isinstance(payload, list):
        return by_key, by_entity
    for item in payload:
        if not isinstance(item, dict):
            continue
        key = _text(item.get("player_key"))
        if key:
            by_key[key] = item
        entities = item.get("entity_ids")
        if isinstance(entities, list):
            for entity in entities:
                entity_id = _optional_int(entity)
                if entity_id is not None:
                    by_entity[entity_id] = item
    return by_key, by_entity


def _identity_for(
    box: dict[str, object],
    by_key: dict[str, dict[str, object]],
    by_entity: dict[int, dict[str, object]],
) -> dict[str, object] | None:
    key = _text(box.get("player_key"))
    if key is not None and key in by_key:
        return by_key[key]
    entity_id = _optional_int(box.get("entity_id"))
    if entity_id is not None and entity_id in by_entity:
        return by_entity[entity_id]
    return None


def _read_json_object(path: Path) -> dict[str, object] | str | None:
    if not path.exists():
        return None
    payload = _read_json_value(path)
    if isinstance(payload, dict):
        return payload
    return "unreadable"


def _read_json_value(path: Path) -> object:
    if not _is_regular_file(path):
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None


def _is_regular_file(path: Path) -> bool:
    try:
        if path.is_symlink() or not path.is_file():
            return False
    except OSError:
        return False
    return True


def _units(payload: dict[str, object]) -> tuple[str, str]:
    distance = payload.get("distance_unit")
    speed = payload.get("speed_unit")
    distance_text = distance.strip() if isinstance(distance, str) and distance.strip() else "m"
    speed_text = speed.strip() if isinstance(speed, str) and speed.strip() else "m/s"
    return distance_text, speed_text


def _metric(value: float | int | None) -> dict[str, str]:
    if value is None or isinstance(value, bool):
        return {"text": "—", "value": ""}
    if isinstance(value, float):
        value = _round_meters(value)
        if value == 0:
            rendered = "0"
        elif value.is_integer():
            rendered = str(int(value))
        else:
            rendered = f"{value:.6f}".rstrip("0").rstrip(".") or "0"
    else:
        rendered = str(value)
    return {"text": rendered, "value": rendered}


def _metric_text(value: str | None) -> dict[str, str]:
    if not value:
        return {"text": "—", "value": ""}
    return {"text": value, "value": value}


def _round_meters(value: float) -> float:
    number = round(float(value), 6)
    if number == 0:
        return 0.0
    return number


def _coord(value: object) -> float | None:
    return _finite_number(value)


def _positive(value: object) -> float | None:
    number = _finite_number(value)
    if number is None or number <= 0:
        return None
    return number


def _non_negative(value: object) -> float | None:
    number = _finite_number(value)
    if number is None or number < 0:
        return None
    return number


def _count(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _optional_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def _csv_number(value: object) -> float | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or text.lower() in {"null", "none", "nan"}:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    return number


def _csv_non_negative(value: object) -> float | None:
    number = _csv_number(value)
    if number is None or number < 0:
        return None
    return number


def _csv_int(value: object) -> int | None:
    number = _csv_number(value)
    if number is None or number < 0 or not float(number).is_integer():
        return None
    return int(number)


def _text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def _team(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return None


def _jersey(value: object) -> str | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return str(int(value))
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None
