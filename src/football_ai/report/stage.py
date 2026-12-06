"""Report stage: write ``report.json`` and a local ``report.html``.

Player distance, speed, and sprint numbers are copied from
``metrics_summary.json`` after checking ``players_summary.csv``. They are not
computed again. A short or thinly sampled path can add a caution beside
``max_speed_mps``; the number stays as the metrics stage wrote it.
"""

from __future__ import annotations

import csv
import math
from typing import Any

import numpy as np

from football_ai.calibration.stage import load_track_rows
from football_ai.config import RunConfig
from football_ai.errors import CalibrationError, ReportError
from football_ai.io import read_json, write_json
from football_ai.metrics.running import (
    Sample,
    capped_peak_mps,
    group_samples,
    samples_from_rows,
    speeds_mps,
    split_segments,
)
from football_ai.metrics.smooth import smooth_series
from football_ai.pipeline import StageOutcome
from football_ai.report.html import render_html
from football_ai.schemas import (
    DISTANCE_UNIT,
    SPEED_UNIT,
    MatchReport,
    ReportCalibrationCounts,
    ReportHeatmap,
    ReportPlayer,
    STATUS_SUCCEEDED,
    derive_report_totals,
)

_REQUIRED_CSV_COLUMNS = (
    "track_id",
    "team",
    "jersey_number",
    "distance_m",
    "max_speed_mps",
    "sprint_count",
    "player_key",
    "entity_id",
    "sprint_distance_m",
)
_OPTIONAL_CSV_COLUMNS = ("sprint_duration_sec",)
_COMPARED_FIELDS = _REQUIRED_CSV_COLUMNS + _OPTIONAL_CSV_COLUMNS
_POINT_CLASSES = frozenset({"player", "goalkeeper"})


class ReportStage:
    """Write the match report from artifacts already in the run directory."""

    name = "report"

    def is_enabled(self, config: RunConfig) -> bool:
        return config.stages.is_enabled(self.name)

    def run(self, context: Any) -> StageOutcome:
        report = build_match_report(context)
        try:
            write_json(context.paths.report_json, report.to_dict())
            context.paths.report_html.write_text(render_html(report), encoding="utf-8")
        except OSError as exc:
            raise ReportError(f"Could not write the match report in {context.paths.root}. ({exc})") from exc
        cautions = sum(1 for player in report.players if player.speed_caution)
        metrics = {
            "players": len(report.players),
            "players_with_distance": report.totals.players_with_distance,
            "players_without_distance": report.totals.players_without_distance,
            "shots_calibrated": report.calibration.shots_calibrated,
            "shots_left_null": report.calibration.shots_left_null,
            "points_calibrated": report.calibration.points_calibrated,
            "points_left_null": report.calibration.points_left_null,
            "heatmaps_linked": len(report.heatmaps),
            "speed_cautions": cautions,
            "report_json": "report.json",
            "report_html": "report.html",
        }
        message = (
            "Match report completed: "
            f"{metrics['players']} players, "
            f"{metrics['players_with_distance']} with distance, "
            f"{metrics['players_without_distance']} without meter metrics, "
            f"{metrics['shots_calibrated']} calibrated shots, "
            f"{metrics['points_left_null']} points left null, "
            f"{cautions} speed cautions. "
            "Wrote report.json and report.html."
        )
        return StageOutcome(status=STATUS_SUCCEEDED, message=message, metrics=metrics)


def build_match_report(context: Any) -> MatchReport:
    """Read the run directory and return the report. Do not rewrite metrics."""

    paths = context.paths
    _require_file(paths.tracks, "tracks.jsonl")
    _require_file(paths.identities, "identities.json")
    _require_file(paths.calibration, "calibration.json")
    _require_file(paths.metrics_summary, "metrics_summary.json")
    _require_file(paths.players_summary, "players_summary.csv")

    try:
        rows = load_track_rows(paths.tracks)
    except CalibrationError as exc:
        raise ReportError(f"Could not read tracks.jsonl. {exc}") from exc
    identities = _read_identities(paths.identities)
    calibration = _read_object(paths.calibration, "calibration.json")
    summary = _read_object(paths.metrics_summary, "metrics_summary.json")
    header, csv_rows = _read_players_csv(paths.players_summary)
    metrics_players = _metrics_players(summary)
    _require_csv_columns(header)
    _agree(metrics_players, csv_rows, "sprint_duration_sec" in header)

    samples = samples_from_rows(rows)
    groups = group_samples(samples)
    identity_rows = [item for item in identities if isinstance(item, dict)]
    heatmaps, heatmap_note = _load_heatmaps(paths.root, paths.heatmaps)
    settings = context.config.metrics
    min_samples = context.config.report.min_speed_samples
    players = [
        _report_player(raw, groups, identity_rows, heatmaps, settings, min_samples)
        for raw in metrics_players
    ]
    players.sort(
        key=lambda player: (
            player.distance_m is None,
            -(player.distance_m or 0.0),
            player.max_speed_mps is None,
            -(player.max_speed_mps or 0.0),
            player.player_key or "",
            player.track_id,
        )
    )
    shot_calibrated, shot_left = _count_shots(calibration)
    point_calibrated, point_left = _count_points(rows, context.config.calibration.project_ball)
    length_m, width_m, fitted = _pitch_size(calibration, context.config)
    notes = _notes(
        settings.sprint_min_duration_sec,
        min_samples,
        fitted=fitted,
        heatmap_note=heatmap_note,
        empty_summary=not metrics_players and bool(samples),
    )
    metadata = context.metadata
    return MatchReport(
        run_id=str(context.run_id),
        video_path=str(metadata.path),
        video_width=int(metadata.width),
        video_height=int(metadata.height),
        video_fps=float(metadata.fps),
        video_duration_sec=float(metadata.duration_sec),
        window=context.window,
        pitch_length_m=length_m,
        pitch_width_m=width_m,
        min_speed_samples=min_samples,
        min_path_duration_sec=float(settings.sprint_min_duration_sec),
        calibration=ReportCalibrationCounts(
            shots_evaluated=shot_calibrated + shot_left,
            shots_calibrated=shot_calibrated,
            shots_left_null=shot_left,
            points_calibrated=point_calibrated,
            points_left_null=point_left,
        ),
        totals=derive_report_totals(players),
        players=tuple(players),
        heatmaps=tuple(heatmaps),
        notes=tuple(notes),
    )


def _report_player(
    raw: dict[str, Any],
    groups: dict[tuple[str, object], list[Sample]],
    identities: list[dict[str, Any]],
    heatmaps: list[ReportHeatmap],
    settings: Any,
    min_samples: int,
) -> ReportPlayer:
    player_key = raw["player_key"]
    entity_id = raw["entity_id"]
    group = _group_for(groups, player_key, entity_id)
    identity = _identity_for(player_key, entity_id, identities)
    entity_ids = _collect_ids(
        (sample.entity_id for sample in group),
        None if identity is None else identity.get("entity_ids"),
        entity_id,
    )
    track_ids = _collect_ids(
        (sample.track_id for sample in group),
        None if identity is None else identity.get("track_ids"),
        raw["track_id"],
    )
    frames_seen, calibrated_frames, coverage = _coverage(group)
    distance = raw["distance_m"]
    speed = raw["max_speed_mps"]
    sprint_count = raw["sprint_count"]
    sprint_distance = raw["sprint_distance_m"]
    sprint_duration = raw["sprint_duration_sec"]
    if distance is None:
        dirty = [
            name
            for name in ("max_speed_mps", "sprint_count", "sprint_distance_m", "sprint_duration_sec")
            if raw[name] is not None
        ]
        if dirty:
            label = player_key or f"entity {entity_id}"
            raise ReportError(
                f"metrics_summary.json player {label} has null distance_m and also "
                + ", ".join(dirty)
                + ". A player with no calibrated path must keep speed and sprint fields null. "
                "The report will not turn them into zeros or drop them."
            )
    span = _supporting_span(group, settings) if speed is not None else None
    caution = _speed_caution(speed, span, settings.sprint_min_duration_sec, min_samples)
    supporting_samples = None if span is None or speed is None else span[0]
    supporting_duration = None if span is None or speed is None else round(span[1], 4)
    return ReportPlayer(
        track_id=raw["track_id"],
        player_key=player_key,
        entity_ids=entity_ids,
        track_ids=track_ids,
        team=_known_team(raw["team"], identity),
        jersey_number=_known_jersey(raw["jersey_number"], identity),
        frames_seen=frames_seen,
        calibrated_frames=calibrated_frames,
        calibration_coverage=coverage,
        distance_m=distance,
        max_speed_mps=speed,
        sprint_count=sprint_count,
        sprint_distance_m=sprint_distance,
        sprint_duration_sec=sprint_duration,
        supporting_samples=supporting_samples,
        supporting_duration_sec=supporting_duration,
        speed_caution=caution,
        heatmap=_heatmap_for(heatmaps, player_key, entity_ids),
    )


def _group_for(
    groups: dict[tuple[str, object], list[Sample]],
    player_key: str | None,
    entity_id: int | None,
) -> list[Sample]:
    if player_key:
        found = groups.get(("player_key", player_key))
        if found is not None:
            return found
    if entity_id is not None:
        return groups.get(("entity", entity_id), [])
    return []


def _identity_for(
    player_key: str | None,
    entity_id: int | None,
    identities: list[dict[str, Any]],
) -> dict[str, Any] | None:
    indexed: dict[str, dict[str, Any]] = {}
    for item in identities:
        key = item.get("player_key")
        if isinstance(key, str) and key.strip():
            indexed.setdefault(key.strip(), item)
    if player_key and player_key in indexed:
        return indexed[player_key]
    if entity_id is None:
        return None
    fallback = indexed.get(f"E{entity_id}")
    if fallback is not None:
        return fallback
    for item in identities:
        values = item.get("entity_ids")
        if isinstance(values, list) and entity_id in values:
            return item
    return None


def _collect_ids(samples: Any, extra: Any, required: int | None) -> tuple[int, ...]:
    found: set[int] = set()
    for value in samples:
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            found.add(value)
    if isinstance(extra, list):
        for value in extra:
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                found.add(value)
    if isinstance(required, int) and not isinstance(required, bool) and required >= 0:
        found.add(required)
    return tuple(sorted(found))


def _coverage(group: list[Sample]) -> tuple[int | None, int | None, float | None]:
    if not group:
        return None, None, None
    frames = {sample.frame_idx for sample in group}
    calibrated = {sample.frame_idx for sample in group if sample.calibrated}
    if not frames:
        return None, None, None
    return len(frames), len(calibrated), round(len(calibrated) / len(frames), 4)


def _supporting_span(samples: list[Sample], settings: Any) -> tuple[int, float] | None:
    """Return samples and seconds for the segment that holds the peak speed.

    This only chooses which path the caution describes. The reported speed
    remains the value stored by the metrics stage. A step faster than
    ``max_step_speed_mps`` is not part of that path.
    """

    best_peak: float | None = None
    best: tuple[int, float] | None = None
    limit = float(settings.max_step_speed_mps)
    for segment in split_segments(samples, settings.max_gap_sec, limit):
        times = np.array([sample.timestamp_sec for sample in segment], dtype=np.float64)
        raw_x = np.array([sample.x_m for sample in segment], dtype=np.float64)
        raw_y = np.array([sample.y_m for sample in segment], dtype=np.float64)
        xs = smooth_series(raw_x, settings.smooth_window, settings.smooth_polyorder)
        ys = smooth_series(raw_y, settings.smooth_window, settings.smooth_polyorder)
        peak = capped_peak_mps(speeds_mps(xs, ys, times), limit)
        if peak is None:
            continue
        if best_peak is None or peak > best_peak:
            best_peak = peak
            best = (len(segment), float(times[-1] - times[0]))
    return best


def _speed_caution(
    speed: float | None,
    span: tuple[int, float] | None,
    min_duration: float,
    min_samples: int,
) -> str | None:
    if speed is None:
        return None
    reasons: list[str] = []
    if span is None:
        reasons.append("no supporting calibrated path with at least two samples was found")
    else:
        samples, duration = span
        if duration < min_duration - 1e-9:
            reasons.append(
                "the supporting path lasts "
                f"{duration:.3f} s, shorter than sprint_min_duration_sec ({_trim(min_duration)} s)"
            )
        if samples < min_samples:
            reasons.append(
                "the supporting path has "
                f"{samples} calibrated samples, fewer than min_speed_samples ({min_samples})"
            )
    if not reasons:
        return None
    return (
        "max_speed_mps is shown but is not a confident match fact: "
        + "; ".join(reasons)
        + ". The value was not changed."
    )


def _known_jersey(summary_value: str | None, identity: dict[str, Any] | None) -> str | None:
    if summary_value:
        return summary_value
    if identity is None:
        return None
    number = identity.get("jersey_number")
    if isinstance(number, int) and not isinstance(number, bool) and number > 0:
        return str(number)
    if isinstance(number, str) and number.strip():
        return number.strip()
    return None


def _known_team(summary_value: str | None, identity: dict[str, Any] | None) -> str | None:
    if summary_value:
        return summary_value
    if identity is None:
        return None
    team = identity.get("team_id")
    if isinstance(team, int) and not isinstance(team, bool) and team >= 0:
        return str(team)
    return None


def _heatmap_for(
    heatmaps: list[ReportHeatmap],
    player_key: str | None,
    entity_ids: tuple[int, ...],
) -> str | None:
    for heatmap in heatmaps:
        if heatmap.kind == "player" and player_key and heatmap.player_key == player_key:
            return heatmap.path
    for heatmap in heatmaps:
        if heatmap.kind == "player" and heatmap.entity_id is not None and heatmap.entity_id in entity_ids:
            return heatmap.path
    return None


def _notes(
    min_duration: float,
    min_samples: int,
    *,
    fitted: bool,
    heatmap_note: str | None,
    empty_summary: bool,
) -> list[str]:
    notes = [
        "Distance and speed are meters and meters per second, copied from "
        "metrics_summary.json and players_summary.csv.",
        "A player with no calibrated path keeps distance_m, max_speed_mps, sprint_count, "
        "sprint_distance_m, and sprint_duration_sec null. They are not zero.",
        (
            "A max speed is marked with a caution when its supporting path is shorter than "
            f"sprint_min_duration_sec ({_trim(min_duration)} s) or has fewer than "
            f"min_speed_samples ({min_samples}) calibrated samples. The value is not rewritten."
        ),
        "Heatmaps, when present, are the pitch-plane images already written by the metrics stage.",
    ]
    if not fitted:
        notes.append(
            "calibration.json has no homography. Shot counts follow that file. "
            "Pitch length and width are the configured standard pitch when that file does not record them."
        )
    if heatmap_note:
        notes.append(heatmap_note)
    if empty_summary:
        notes.append(
            "metrics_summary.json has no players. This report does not invent distances from tracks.jsonl."
        )
    return notes


def _metrics_players(summary: dict[str, Any]) -> list[dict[str, Any]]:
    if summary.get("distance_unit") != DISTANCE_UNIT or summary.get("speed_unit") != SPEED_UNIT:
        raise ReportError(
            "metrics_summary.json must use meters and meters per second "
            f"(distance_unit {summary.get('distance_unit')!r}, speed_unit {summary.get('speed_unit')!r}). "
            "The report does not convert another unit."
        )
    raw_players = summary.get("players")
    if not isinstance(raw_players, list):
        raise ReportError("metrics_summary.json must contain a players list.")
    declared = summary.get("player_count")
    if declared is not None and declared != len(raw_players):
        raise ReportError(
            "metrics_summary.json player_count does not match the players list "
            f"({declared} != {len(raw_players)})."
        )
    parsed: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for index, raw in enumerate(raw_players):
        if not isinstance(raw, dict):
            raise ReportError(f"metrics_summary.json players[{index}] must be an object.")
        label = f"metrics_summary.json players[{index}]"
        player = {
            "track_id": _required_int(raw.get("track_id"), "track_id", label),
            "team": _json_text(raw.get("team"), "team", label),
            "jersey_number": _json_text(raw.get("jersey_number"), "jersey_number", label),
            "distance_m": _json_number(raw.get("distance_m"), "distance_m", label),
            "max_speed_mps": _json_number(raw.get("max_speed_mps"), "max_speed_mps", label),
            "sprint_count": _optional_int(raw.get("sprint_count"), "sprint_count", label),
            "player_key": _json_text(raw.get("player_key"), "player_key", label),
            "entity_id": _optional_int(raw.get("entity_id"), "entity_id", label),
            "sprint_distance_m": _json_number(raw.get("sprint_distance_m"), "sprint_distance_m", label),
            "sprint_duration_sec": _json_number(
                raw.get("sprint_duration_sec"),
                "sprint_duration_sec",
                label,
            )
            if "sprint_duration_sec" in raw
            else None,
        }
        key = (player["player_key"] or "", player["entity_id"], player["track_id"])
        if key in seen:
            raise ReportError(f"{label} repeats player {key!r}. The report will not merge those rows.")
        seen.add(key)
        parsed.append(player)
    return parsed


def _agree(metrics_players: list[dict[str, Any]], csv_rows: list[dict[str, str]], duration_column: bool) -> None:
    parsed = [_csv_player(row, index, duration_column) for index, row in enumerate(csv_rows)]
    if len(parsed) != len(metrics_players):
        raise ReportError(
            "players_summary.csv and metrics_summary.json list different players "
            f"({len(parsed)} rows and {len(metrics_players)} players). "
            "The report will not invent a third table."
        )
    by_key = {_player_key(player): player for player in parsed}
    if len(by_key) != len(parsed):
        raise ReportError("players_summary.csv repeats a player. The report will not choose one row.")
    fields = list(_COMPARED_FIELDS if duration_column else _REQUIRED_CSV_COLUMNS)
    for player in metrics_players:
        key = _player_key(player)
        other = by_key.get(key)
        label = player["player_key"] or f"entity {player['entity_id']}" or f"track {player['track_id']}"
        if other is None:
            raise ReportError(
                f"players_summary.csv has no row for {label}. "
                "The report will not invent values that are missing from the CSV."
            )
        for field in fields:
            if not _same(player[field], other[field]):
                raise ReportError(
                    f"players_summary.csv and metrics_summary.json disagree on {field} for {label}. "
                    f"CSV has {other[field]!r} and metrics_summary.json has {player[field]!r}. "
                    "The report will not invent a third value."
                )


def _csv_player(row: dict[str, str], index: int, duration_column: bool) -> dict[str, Any]:
    label = f"players_summary.csv row {index + 1}"
    player = {
        "track_id": _csv_int(row.get("track_id"), "track_id", label, required=True),
        "team": _csv_text(row.get("team")),
        "jersey_number": _csv_text(row.get("jersey_number")),
        "distance_m": _csv_float(row.get("distance_m"), "distance_m", label),
        "max_speed_mps": _csv_float(row.get("max_speed_mps"), "max_speed_mps", label),
        "sprint_count": _csv_int(row.get("sprint_count"), "sprint_count", label, required=False),
        "player_key": _csv_text(row.get("player_key")),
        "entity_id": _csv_int(row.get("entity_id"), "entity_id", label, required=False),
        "sprint_distance_m": _csv_float(row.get("sprint_distance_m"), "sprint_distance_m", label),
        "sprint_duration_sec": _csv_float(row.get("sprint_duration_sec"), "sprint_duration_sec", label)
        if duration_column
        else None,
    }
    return player


def _player_key(player: dict[str, Any]) -> tuple[Any, ...]:
    return (player["player_key"] or "", player["entity_id"], player["track_id"])


def _count_shots(calibration: dict[str, Any]) -> tuple[int, int]:
    shots = calibration.get("shots")
    if not isinstance(shots, list):
        raise ReportError(
            "calibration.json is missing a shots list. "
            "The report needs that list to count calibrated and uncalibrated shots."
        )
    calibrated = 0
    left = 0
    for index, shot in enumerate(shots):
        if not isinstance(shot, dict):
            raise ReportError(f"calibration.json shots[{index}] must be an object.")
        if shot.get("valid") is True:
            calibrated += 1
        else:
            left += 1
    return calibrated, left


def _count_points(rows: list[dict[str, Any]], project_ball: bool) -> tuple[int, int]:
    classes = set(_POINT_CLASSES)
    if project_ball:
        classes.add("ball")
    calibrated = 0
    left = 0
    for row in rows:
        for track in row["tracks"]:
            if not isinstance(track, dict) or track.get("class_name") not in classes:
                continue
            if _is_number(track.get("pitch_x_m")) and _is_number(track.get("pitch_y_m")):
                calibrated += 1
            else:
                left += 1
    return calibrated, left


def _pitch_size(calibration: dict[str, Any], config: RunConfig) -> tuple[float, float, bool]:
    length = calibration.get("pitch_length_m")
    width = calibration.get("pitch_width_m")
    method = calibration.get("method")
    fitted = isinstance(method, str) and bool(method.strip())
    if _is_number(length) and float(length) > 0 and _is_number(width) and float(width) > 0:
        return float(length), float(width), fitted
    return float(config.calibration.pitch_length_m), float(config.calibration.pitch_width_m), False


def _load_heatmaps(root: Any, index_path: Any) -> tuple[list[ReportHeatmap], str | None]:
    if not index_path.is_file():
        return [], "No heatmap index was found. The report still lists players without images."
    try:
        payload = read_json(index_path)
    except (OSError, ValueError):
        return [], "heatmaps/index.json could not be read. Heatmap images were skipped."
    if not isinstance(payload, dict):
        return [], "heatmaps/index.json is not an object. Heatmap images were skipped."
    entries = payload.get("heatmaps", [])
    if not isinstance(entries, list):
        return [], "heatmaps/index.json heatmaps is not a list. Heatmap images were skipped."
    loaded: list[ReportHeatmap] = []
    skipped = 0
    for entry in entries:
        if not isinstance(entry, dict):
            skipped += 1
            continue
        path = entry.get("path")
        name = entry.get("name")
        if not isinstance(path, str) or not isinstance(name, str) or not name.strip():
            skipped += 1
            continue
        if not _file_inside(root, path):
            skipped += 1
            continue
        kind = entry.get("kind")
        kind_text = kind.strip() if isinstance(kind, str) and kind.strip() else "heatmap"
        player_key = entry.get("player_key")
        entity_id = entry.get("entity_id")
        key = player_key.strip() if isinstance(player_key, str) and player_key.strip() else None
        entity = entity_id if isinstance(entity_id, int) and not isinstance(entity_id, bool) and entity_id >= 0 else None
        loaded.append(
            ReportHeatmap(
                name=name.strip(),
                path=path.replace("\\", "/"),
                kind=kind_text,
                player_key=key,
                entity_id=entity,
            )
        )
    if skipped:
        return loaded, (
            f"{skipped} heatmap index entries were skipped because the image was missing "
            "or the path was not inside the run directory."
        )
    if not loaded:
        return loaded, "The heatmap index listed no images that are present in this run directory."
    return loaded, None


def _file_inside(root: Any, relative: str) -> bool:
    text = relative.replace("\\", "/").strip()
    if not text or text.startswith("/") or ".." in text.split("/"):
        return False
    candidate = (root / text).resolve()
    root_resolved = root.resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        return False
    return candidate.is_file()


def _read_identities(path: Any) -> list[Any]:
    try:
        payload = read_json(path)
    except OSError as exc:
        raise ReportError(f"Could not read identities.json. ({exc})") from exc
    except ValueError as exc:
        raise ReportError(f"identities.json is not valid JSON. ({exc})") from exc
    if not isinstance(payload, list):
        raise ReportError(
            "identities.json must be a JSON list. An empty list is valid when no shirt number was read."
        )
    return payload


def _read_object(path: Any, name: str) -> dict[str, Any]:
    try:
        payload = read_json(path)
    except OSError as exc:
        raise ReportError(f"Could not read {name}. ({exc})") from exc
    except ValueError as exc:
        raise ReportError(f"{name} is not valid JSON. ({exc})") from exc
    if not isinstance(payload, dict):
        raise ReportError(f"{name} must be a JSON object.")
    return payload


def _read_players_csv(path: Any) -> tuple[list[str], list[dict[str, str]]]:
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            header = list(reader.fieldnames or [])
            rows = [{key: value for key, value in row.items()} for row in reader]
    except OSError as exc:
        raise ReportError(f"Could not read players_summary.csv. ({exc})") from exc
    return header, rows


def _require_csv_columns(header: list[str]) -> None:
    missing = [name for name in _REQUIRED_CSV_COLUMNS if name not in header]
    if missing:
        raise ReportError(
            "players_summary.csv is missing columns: "
            + ", ".join(missing)
            + ". Expected the metrics player table. An empty distance cell means null, not zero."
        )


def _require_file(path: Any, name: str) -> None:
    if not path.is_file():
        raise ReportError(
            f"Missing {name}. The report stage needs this artifact from an earlier stage. "
            "An empty initialized file is valid; a missing file is not."
        )


def _json_text(value: Any, field: str, label: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ReportError(f"{label} field {field} must be a string or null, got {value!r}.")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ReportError(f"{label} field {field} must be null when unknown, not blank.")
        return stripped
    raise ReportError(f"{label} field {field} must be a string or null, got {value!r}.")


def _json_number(value: Any, field: str, label: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReportError(f"{label} field {field} must be a number or null, got {value!r}.")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ReportError(f"{label} field {field} must be finite and >= 0, got {value!r}.")
    return number


def _optional_int(value: Any, field: str, label: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ReportError(f"{label} field {field} must be an integer >= 0 or null, got {value!r}.")
    return value


def _required_int(value: Any, field: str, label: str) -> int:
    parsed = _optional_int(value, field, label)
    if parsed is None:
        raise ReportError(f"{label} field {field} is required.")
    return parsed


def _csv_text(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = str(value).strip()
    return stripped or None


def _csv_float(value: str | None, field: str, label: str) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        number = float(str(value).strip())
    except ValueError as exc:
        raise ReportError(f"{label} field {field} is not a number: {value!r}.") from exc
    if not math.isfinite(number) or number < 0:
        raise ReportError(f"{label} field {field} must be finite and >= 0, got {value!r}.")
    return number


def _csv_int(value: str | None, field: str, label: str, *, required: bool) -> int | None:
    if value is None or str(value).strip() == "":
        if required:
            raise ReportError(f"{label} field {field} is required.")
        return None
    text = str(value).strip()
    if not text.isdigit():
        raise ReportError(f"{label} field {field} must be an integer >= 0 or empty, got {value!r}.")
    return int(text)


def _same(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) <= 1e-4
    return left == right


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _trim(value: float) -> str:
    return f"{value:g}"
