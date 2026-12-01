"""Quality stage: write ``quality_report.json`` and ``quality_report.html``.

Numbers already stored by the report stage are copied. A null distance, speed,
jersey confidence, or coordinate stays null. An empty span is a period with no
meter coordinates. It is not an inferred track and not an off-screen track.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

from football_ai.config import RunConfig
from football_ai.errors import QualityError
from football_ai.io import RunPaths, read_json, read_jsonl, write_json
from football_ai.pipeline import StageOutcome
from football_ai.quality.html import render_quality_html
from football_ai.schemas import QUALITY_SCHEMA_VERSION, STATUS_SUCCEEDED

PLAYER_CLASSES = frozenset({"player", "goalkeeper"})
_JERSEY_UNKNOWN_LABEL = "recognition not run / confidence unknown"
_COORDINATE_NOTE = (
    "The pitch origin is the near-sideline / left goal-line corner of a 105 x 68 m "
    "FIFA-style pitch. The center of that pitch is (52.5, 34). "
    "This is not SkillCorner's pitch-center origin. This phase does not convert coordinates."
)
_SUPPORTING_NOTE = (
    "supporting_samples and supporting_duration_sec describe the peak-speed segment, "
    "not the player's full visible duration."
)
_UNKNOWN_POLICY = {
    "unknown": None,
    "never_write_unknown_as_zero": True,
    "empty_spans_are": "no_coordinates",
    "extrapolated_tracks": False,
    "team_id_zero_is_valid": True,
    "note": (
        "Unknown is null. Never write unknown as 0. Never treat an empty span as an "
        "inferred or off-screen track. team_id 0 is a valid team id. "
        "sprint_count, sprint_distance_m, and sprint_duration_sec are 0 when a path "
        "was measured and no sprint occurred, and null when there is no calibrated path."
    ),
}

_REQUIRED = (
    ("report.json", "report_json"),
    ("calibration.json", "calibration"),
    ("tracks.jsonl", "tracks"),
    ("identities.json", "identities"),
    ("metrics_summary.json", "metrics_summary"),
    ("video_meta.json", "video_meta"),
)


class QualityStage:
    """Write the quality report from artifacts already in the run directory."""

    name = "quality"

    def is_enabled(self, config: RunConfig) -> bool:
        return config.stages.is_enabled(self.name)

    def run(self, context: Any) -> StageOutcome:
        live_backend = _backend_from_stages(getattr(context, "completed_stages", None))
        try:
            payload = build_quality_report(
                context.paths.root,
                project_ball=bool(context.config.calibration.project_ball),
                short_visible_track_sec=context.config.quality.short_visible_track_sec,
                backend_used=live_backend,
                backend_source="jersey_ocr" if live_backend else None,
                run_id=str(context.run_id),
            )
            write_quality_reports(context.paths.root, payload)
        except OSError as exc:
            raise QualityError(
                f"Could not write the quality report in {context.paths.root}. ({exc})"
            ) from exc
        validity = payload["overview"]["calibration_validity"]
        metrics = {
            "shots": validity["shot"]["denominator"],
            "shot_validity_ratio": validity["shot"]["ratio"],
            "frame_validity_ratio": validity["frame"]["ratio"],
            "point_validity_ratio": validity["point"]["ratio"],
            "warnings": len(payload["warnings"]),
            "quality_json": "quality_report.json",
            "quality_html": "quality_report.html",
        }
        message = (
            "Data quality report completed: "
            f"shot ratio {metrics['shot_validity_ratio']}, "
            f"frame ratio {metrics['frame_validity_ratio']}, "
            f"point ratio {metrics['point_validity_ratio']}, "
            f"{metrics['warnings']} warnings. "
            "Wrote quality_report.json and quality_report.html. "
            "A ratio is null when its denominator is 0."
        )
        return StageOutcome(status=STATUS_SUCCEEDED, message=message, metrics=metrics)


def write_quality_reports(run_dir: str | Path, payload: Mapping[str, Any]) -> tuple[Path, Path]:
    """Write the two quality artifacts and leave every other run file untouched."""

    paths = RunPaths.for_root(Path(run_dir))
    write_json(paths.quality_json, payload)
    paths.quality_html.write_text(render_quality_html(payload), encoding="utf-8")
    return paths.quality_json, paths.quality_html


def build_quality_report(
    run_dir: str | Path,
    *,
    project_ball: bool = True,
    short_visible_track_sec: float | None = None,
    backend_used: str | None = None,
    backend_source: str | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Read one finished run directory and return the quality report.

    ``players_summary.csv`` is not read. Empty CSV cells are not numbers, and
    this report keeps the JSON nulls instead. ``max_speed_mps`` is copied from
    ``report.json`` and is not computed again.
    """

    root = Path(run_dir)
    paths = RunPaths.for_root(root)
    _require_inputs(root, paths)
    report = _read_object(paths.report_json, "report.json")
    calibration = _read_object(paths.calibration, "calibration.json")
    identities = _read_identities(paths.identities)
    tracks = _read_tracks(paths.tracks)
    summary = _read_object(paths.metrics_summary, "metrics_summary.json")
    _reject_foreign_units(summary)
    video_meta = _read_object(paths.video_meta, "video_meta.json")
    manifest = _read_optional_object(paths.run_manifest, "run_manifest.json")

    if not backend_used:
        file_backend = _backend_from_stages(None if manifest is None else manifest.get("stages"))
        if file_backend:
            backend_used = file_backend
            backend_source = "run_manifest.json"
    resolved_run_id = _first_text(
        report.get("run_id"),
        None if manifest is None else manifest.get("run_id"),
        run_id,
    )
    if resolved_run_id is None:
        raise QualityError(
            "run_id is missing from report.json and run_manifest.json. "
            "The quality report does not invent an id."
        )

    frame_rows = [_frame_row(row) for row in tracks]
    counts = _point_counts(tracks, project_ball)
    shots, shot_rates = _shots(calibration, frame_rows, project_ball)
    point_rate = _calibration_point_rate(report, counts)
    coverage = {
        "overall": _ratio(counts["overall_hit"], counts["overall_total"]),
        "players": _ratio(counts["player_hit"], counts["player_total"]),
        "ball": _ratio(counts["ball_hit"], counts["ball_total"]),
    }
    no_coordinates = {
        "point": _ratio(counts["overall_total"] - counts["overall_hit"], counts["overall_total"]),
        "frame": _ratio(counts["frame_without"], counts["frame_total"]),
        "player": None,
    }
    thresholds = _thresholds(report)
    players, player_no_coord = _players(
        report,
        identities,
        tracks,
        min_samples=thresholds["min_speed_samples"],
        min_duration=thresholds["sprint_min_duration_sec"],
        short_visible_sec=short_visible_track_sec,
    )
    no_coordinates["player"] = player_no_coord
    balls = _balls(tracks, project_ball)
    jersey = _jersey_summary(players, backend_used)
    warnings = _warnings(shots, players)
    length_m, width_m = _pitch_size(calibration, report)
    return {
        "schema_version": QUALITY_SCHEMA_VERSION,
        "run_id": resolved_run_id,
        "window": _window(report, manifest),
        "video": _video(report, video_meta),
        "backend_used": backend_used,
        "backend_source": backend_source,
        "project_ball": bool(project_ball),
        "coordinate_system": _coordinate_system(length_m, width_m),
        "sources": {
            "report": "report.json",
            "calibration": "calibration.json",
            "tracks": "tracks.jsonl",
            "identities": "identities.json",
            "metrics_summary": "metrics_summary.json",
            "run_manifest": "run_manifest.json",
            "video_meta": "video_meta.json",
        },
        "unknown_policy": dict(_UNKNOWN_POLICY),
        "thresholds": {
            "min_speed_samples": thresholds["min_speed_samples"],
            "sprint_min_duration_sec": thresholds["sprint_min_duration_sec"],
            "short_visible_track_sec": short_visible_track_sec,
            "short_visible_track_enabled": short_visible_track_sec is not None,
        },
        "frame_count_source": "tracks.jsonl record count. Not video_fps times duration.",
        "overview": {
            "calibration_validity": {
                "shot": shot_rates["shot"],
                "frame": shot_rates["frame"],
                "point": point_rate,
            },
            "coordinate_coverage": coverage,
            "jersey": jersey,
            "speed_caution": _speed_ratio(players),
            "short_track": _short_ratio(players, short_visible_track_sec),
            "no_coordinates": no_coordinates,
        },
        "shots": shots,
        "players": players,
        "balls": balls,
        "warnings": warnings,
        "notes": _notes(short_visible_track_sec),
    }


def _require_inputs(root: Path, paths: RunPaths) -> None:
    if not root.is_dir():
        raise QualityError(
            f"Run directory not found: {root}. "
            "Pass the existing analysis folder. The quality report does not create a run."
        )
    missing = [name for name, attr in _REQUIRED if not getattr(paths, attr).is_file()]
    if missing:
        raise QualityError(
            "Missing "
            + ", ".join(missing)
            + f" in {root}. The quality report only reads an existing run. "
            "It does not re-run detection, tracking, calibration, metrics, or the match report."
        )


def _read_object(path: Path, name: str) -> dict[str, Any]:
    try:
        payload = read_json(path)
    except OSError as exc:
        raise QualityError(f"Could not read {name}. ({exc})") from exc
    except ValueError as exc:
        raise QualityError(f"{name} is not valid JSON. ({exc})") from exc
    if not isinstance(payload, dict):
        raise QualityError(f"{name} must be a JSON object.")
    return payload


def _read_optional_object(path: Path, name: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return _read_object(path, name)


def _read_identities(path: Path) -> list[dict[str, Any]]:
    try:
        payload = read_json(path)
    except OSError as exc:
        raise QualityError(f"Could not read identities.json. ({exc})") from exc
    except ValueError as exc:
        raise QualityError(f"identities.json is not valid JSON. ({exc})") from exc
    if not isinstance(payload, list):
        raise QualityError(
            "identities.json must be a JSON list. An empty list is valid when no shirt number was read."
        )
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise QualityError(f"identities.json[{index}] must be an object.")
        rows.append(item)
    return rows


def _read_tracks(path: Path) -> list[dict[str, Any]]:
    try:
        payload = read_jsonl(path)
    except OSError as exc:
        raise QualityError(f"Could not read tracks.jsonl. ({exc})") from exc
    except ValueError as exc:
        raise QualityError(f"tracks.jsonl is not valid JSONL. ({exc})") from exc
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise QualityError(f"tracks.jsonl record {index + 1} must be an object.")
        rows.append(item)
    return rows


def _reject_foreign_units(summary: Mapping[str, Any]) -> None:
    distance = summary.get("distance_unit")
    speed = summary.get("speed_unit")
    if distance is not None and distance != "m":
        raise QualityError(
            "metrics_summary.json distance_unit must be meters when it is set, "
            f"got {distance!r}. The quality report does not convert another unit."
        )
    if speed is not None and speed != "m/s":
        raise QualityError(
            "metrics_summary.json speed_unit must be meters per second when it is set, "
            f"got {speed!r}. The quality report does not convert another unit."
        )


def _frame_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "frame_idx": _optional_int(row.get("frame_idx")),
        "timestamp_sec": _finite_number(row.get("timestamp_sec")),
        "shot_id": _optional_int(row.get("shot_id")),
        "tracks": row.get("tracks") if isinstance(row.get("tracks"), list) else [],
    }


def _point_counts(rows: list[Mapping[str, Any]], project_ball: bool) -> dict[str, int]:
    classes = set(PLAYER_CLASSES)
    if project_ball:
        classes.add("ball")
    player_hit = player_total = ball_hit = ball_total = frame_without = 0
    for row in rows:
        tracks = row.get("tracks") if isinstance(row.get("tracks"), list) else []
        included = [track for track in tracks if isinstance(track, dict) and track.get("class_name") in classes]
        any_coord = False
        for track in included:
            has = _coords(track) is not None
            any_coord = any_coord or has
            if track.get("class_name") == "ball":
                ball_total += 1
                ball_hit += int(has)
            else:
                player_total += 1
                player_hit += int(has)
        if not any_coord:
            frame_without += 1
    return {
        "player_hit": player_hit,
        "player_total": player_total,
        "ball_hit": ball_hit,
        "ball_total": ball_total,
        "overall_hit": player_hit + ball_hit,
        "overall_total": player_total + ball_total,
        "frame_without": frame_without,
        "frame_total": len(rows),
    }


def _shots(
    calibration: Mapping[str, Any],
    frames: list[dict[str, Any]],
    project_ball: bool,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    raw = calibration.get("shots")
    if not isinstance(raw, list):
        raise QualityError(
            "calibration.json is missing a shots list. "
            "Shot-level and frame-level rates need that list."
        )
    grouped: dict[int, list[dict[str, Any]]] = {}
    for frame in frames:
        shot_id = frame["shot_id"]
        if shot_id is not None:
            grouped.setdefault(shot_id, []).append(frame)
    built: list[dict[str, Any]] = []
    valid_shots = 0
    valid_frames: list[int] = []
    evaluated_frames: list[int] = []
    frame_unknown = False
    for index, shot in enumerate(raw):
        if not isinstance(shot, dict):
            raise QualityError(f"calibration.json shots[{index}] must be an object.")
        shot_id = _optional_int(shot.get("shot_id")) if "shot_id" in shot else None
        track_frames = [] if shot_id is None else grouped.get(shot_id, [])
        record, frame_valid, frame_evaluated = _one_shot(shot, track_frames, project_ball)
        built.append(record)
        if shot.get("valid") is True:
            valid_shots += 1
        if frame_valid is None or frame_evaluated is None:
            frame_unknown = True
        else:
            valid_frames.append(frame_valid)
            evaluated_frames.append(frame_evaluated)
    if frame_unknown:
        frame_rate = _ratio(None, sum(evaluated_frames) if evaluated_frames else None)
    else:
        frame_rate = _ratio(sum(valid_frames), sum(evaluated_frames))
    return built, {"shot": _ratio(valid_shots, len(raw)), "frame": frame_rate}


def _one_shot(
    shot: Mapping[str, Any],
    frames: list[dict[str, Any]],
    project_ball: bool,
) -> tuple[dict[str, Any], int | None, int | None]:
    ordered = sorted(
        (frame for frame in frames if frame["frame_idx"] is not None),
        key=lambda frame: int(frame["frame_idx"]),
    )
    evaluated = _optional_int(shot.get("frames_evaluated")) if "frames_evaluated" in shot else None
    valid = _optional_int(shot.get("frames_valid")) if "frames_valid" in shot else None
    if evaluated is None:
        evaluated = len(ordered)
    if valid is None:
        indexes = shot.get("valid_frame_idxs")
        if isinstance(indexes, list):
            valid = len([item for item in indexes if isinstance(item, int) and not isinstance(item, bool)])
        elif shot.get("valid") is False:
            valid = 0
    valid_flag = shot.get("valid")
    if not isinstance(valid_flag, bool):
        valid_flag = None
    copied_indexes: list[int] | None
    if isinstance(shot.get("valid_frame_idxs"), list):
        copied_indexes = [
            item
            for item in shot["valid_frame_idxs"]
            if isinstance(item, int) and not isinstance(item, bool)
        ]
    else:
        copied_indexes = None
    time_start, time_end, frame_start, frame_end = _span_bounds(ordered)
    return (
        {
            "shot_id": _optional_int(shot.get("shot_id")) if "shot_id" in shot else None,
            "valid": valid_flag,
            "quality": _finite_number(shot.get("quality")) if "quality" in shot else None,
            "reason": _text(shot.get("reason")),
            "frame_start": frame_start,
            "frame_end": frame_end,
            "start_timestamp_sec": time_start,
            "end_timestamp_sec": time_end,
            "frames_evaluated": evaluated,
            "frames_valid": valid,
            "valid_frame_idxs": copied_indexes,
            "spans": _coordinate_spans(ordered, project_ball),
        },
        valid,
        evaluated,
    )


def _coordinate_spans(frames: list[dict[str, Any]], project_ball: bool) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for frame in frames:
        kind = (
            "with_meter_coordinates"
            if _frame_has_coordinates(frame, project_ball)
            else "without_meter_coordinates"
        )
        if current is None or current["kind"] != kind:
            if current is not None:
                spans.append(current)
            current = {
                "kind": kind,
                "start_timestamp_sec": frame["timestamp_sec"],
                "end_timestamp_sec": frame["timestamp_sec"],
                "frame_start": frame["frame_idx"],
                "frame_end": frame["frame_idx"],
            }
        else:
            current["end_timestamp_sec"] = frame["timestamp_sec"]
            current["frame_end"] = frame["frame_idx"]
    if current is not None:
        spans.append(current)
    return spans


def _frame_has_coordinates(frame: Mapping[str, Any], project_ball: bool) -> bool:
    classes = set(PLAYER_CLASSES)
    if project_ball:
        classes.add("ball")
    for track in frame["tracks"]:
        if not isinstance(track, dict) or track.get("class_name") not in classes:
            continue
        if _coords(track) is not None:
            return True
    return False


def _span_bounds(
    frames: list[dict[str, Any]],
) -> tuple[float | None, float | None, int | None, int | None]:
    if not frames:
        return None, None, None, None
    timestamps = [frame["timestamp_sec"] for frame in frames if frame["timestamp_sec"] is not None]
    start = min(timestamps) if timestamps else None
    end = max(timestamps) if timestamps else None
    return start, end, frames[0]["frame_idx"], frames[-1]["frame_idx"]


def _calibration_point_rate(report: Mapping[str, Any], counts: Mapping[str, int]) -> dict[str, Any]:
    calibration = report.get("calibration")
    if isinstance(calibration, dict) and "points_calibrated" in calibration and "points_left_null" in calibration:
        calibrated = _optional_int(calibration.get("points_calibrated"))
        left = _optional_int(calibration.get("points_left_null"))
        if calibrated is None or left is None:
            return _ratio(None, None)
        return _ratio(calibrated, calibrated + left)
    return _ratio(counts["overall_hit"], counts["overall_total"])


def _players(
    report: Mapping[str, Any],
    identities: list[Mapping[str, Any]],
    tracks: list[Mapping[str, Any]],
    *,
    min_samples: int,
    min_duration: float,
    short_visible_sec: float | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_players = report.get("players")
    if not isinstance(raw_players, list):
        raise QualityError("report.json must contain a players list.")
    indexed = _index_identities(identities)
    built: list[dict[str, Any]] = []
    no_coord = 0
    for index, raw in enumerate(raw_players):
        if not isinstance(raw, dict):
            raise QualityError(f"report.json players[{index}] must be an object.")
        identity = _identity_for(raw, indexed, identities)
        player = _one_player(
            raw,
            identity,
            tracks,
            min_samples=min_samples,
            min_duration=min_duration,
            short_visible_sec=short_visible_sec,
        )
        built.append(player)
        if player["no_coordinates"] is True:
            no_coord += 1
    known_flags = [player["no_coordinates"] for player in built if player["no_coordinates"] is not None]
    if built and len(known_flags) != len(built):
        ratio = _ratio(None, len(built))
    else:
        ratio = _ratio(no_coord, len(built))
    return built, ratio


def _one_player(
    raw: Mapping[str, Any],
    identity: Mapping[str, Any] | None,
    tracks: list[Mapping[str, Any]],
    *,
    min_samples: int,
    min_duration: float,
    short_visible_sec: float | None,
) -> dict[str, Any]:
    player_key = _text(raw.get("player_key"))
    if player_key is None and identity is not None:
        player_key = _text(identity.get("player_key"))
    entity_ids = _id_list(
        raw.get("entity_ids"),
        None if identity is None else identity.get("entity_ids"),
        raw.get("entity_id"),
    )
    track_ids = _id_list(
        raw.get("track_ids"),
        None if identity is None else identity.get("track_ids"),
        raw.get("track_id"),
    )
    distance = _copied_number(raw, "distance_m")
    speed = _copied_number(raw, "max_speed_mps")
    calibrated = _copied_int(raw, "calibrated_frames")
    frames_seen = _copied_int(raw, "frames_seen")
    coverage = _copied_number(raw, "calibration_coverage")
    samples = _copied_int(raw, "supporting_samples")
    support_duration = _copied_number(raw, "supporting_duration_sec")
    no_coordinates = _no_coordinates(distance, calibrated)
    jersey_number = _jersey_number(None if identity is None else identity.get("jersey_number"))
    jersey_confidence = _confidence(None if identity is None else identity.get("jersey_confidence"))
    jersey_votes = _votes(None if identity is None else identity.get("jersey_votes"))
    if jersey_number is None or jersey_confidence is None:
        jersey_status = "unknown"
    else:
        jersey_status = "accepted"
    visible = _visibility(tracks, player_key, entity_ids, track_ids)
    short_path = _short_supporting_path(
        no_coordinates,
        samples,
        support_duration,
        min_samples=min_samples,
        min_duration=min_duration,
    )
    short_visible = _short_visible(
        no_coordinates,
        visible["visible_duration_sec"],
        short_visible_sec,
    )
    return {
        "player_key": player_key,
        "entity_ids": entity_ids,
        "track_ids": track_ids,
        "class_name": _player_class(tracks, player_key, entity_ids, track_ids),
        "team_id": _team_id(identity, raw.get("team")),
        "jersey_number": jersey_number,
        "jersey_confidence": jersey_confidence,
        "jersey_votes": jersey_votes,
        "jersey_status": jersey_status,
        "frames_seen": frames_seen,
        "calibrated_frames": calibrated,
        "calibration_coverage": coverage,
        "distance_m": distance,
        "max_speed_mps": speed,
        "sprint_count": _copied_int(raw, "sprint_count"),
        "sprint_distance_m": _copied_number(raw, "sprint_distance_m"),
        "sprint_duration_sec": _copied_number(raw, "sprint_duration_sec"),
        "supporting_samples": samples,
        "supporting_duration_sec": support_duration,
        "speed_caution": _text(raw.get("speed_caution")),
        "no_coordinates": no_coordinates,
        "short_supporting_path": short_path,
        "short_visible_track": short_visible,
        "visible_duration_sec": visible["visible_duration_sec"],
        "visible_time_range": visible["time_range"],
    }


def _no_coordinates(distance: float | None, calibrated: int | None) -> bool | None:
    """A measured zero calibrated-frame count is no coordinates, not unknown.

    ``distance_m is None`` is the same fact in the match report. A positive
    calibrated-frame count is a measured path even when other fields are absent.
    """

    if calibrated == 0:
        return True
    if calibrated is not None and calibrated > 0:
        return False
    if distance is None:
        return True
    return False


def _short_supporting_path(
    no_coordinates: bool | None,
    samples: int | None,
    duration: float | None,
    *,
    min_samples: int,
    min_duration: float,
) -> bool:
    if no_coordinates is not False:
        return False
    short = False
    if duration is not None and duration < min_duration - 1e-9:
        short = True
    if samples is not None and samples < min_samples:
        short = True
    return short


def _short_visible(
    no_coordinates: bool | None,
    duration: float | None,
    threshold: float | None,
) -> bool | None:
    if threshold is None:
        return None
    if no_coordinates is not False:
        return False
    if duration is None:
        return None
    return duration < threshold - 1e-9


def _balls(rows: list[Mapping[str, Any]], project_ball: bool) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int], dict[str, Any]] = {}
    for row in rows:
        frame_idx = _optional_int(row.get("frame_idx"))
        tracks = row.get("tracks") if isinstance(row.get("tracks"), list) else []
        for track in tracks:
            if not isinstance(track, dict) or track.get("class_name") != "ball":
                continue
            entity_id = _optional_int(track.get("entity_id"))
            track_id = _optional_int(track.get("track_id"))
            if entity_id is not None:
                key = ("entity", entity_id)
            elif track_id is not None:
                key = ("track", track_id)
            else:
                continue
            bucket = grouped.setdefault(
                key,
                {
                    "frames": set(),
                    "calibrated": set(),
                    "track_ids": set(),
                    "entity_ids": set(),
                },
            )
            if frame_idx is not None:
                bucket["frames"].add(frame_idx)
                if _coords(track) is not None:
                    bucket["calibrated"].add(frame_idx)
            if track_id is not None:
                bucket["track_ids"].add(track_id)
            if entity_id is not None:
                bucket["entity_ids"].add(entity_id)
    balls: list[dict[str, Any]] = []
    for bucket in grouped.values():
        seen = len(bucket["frames"])
        calibrated = len(bucket["calibrated"])
        coverage: float | None
        if seen == 0:
            coverage = None
        else:
            coverage = round(calibrated / seen, 6)
        balls.append(
            {
                "player_key": None,
                "entity_id": min(bucket["entity_ids"]) if bucket["entity_ids"] else None,
                "entity_ids": sorted(bucket["entity_ids"]),
                "track_id": min(bucket["track_ids"]) if bucket["track_ids"] else None,
                "track_ids": sorted(bucket["track_ids"]),
                "class_name": "ball",
                "frames_seen": seen,
                "calibrated_frames": calibrated,
                "calibration_coverage": coverage,
                "distance_m": None,
                "max_speed_mps": None,
                "no_coordinates": calibrated == 0,
                "included_in_coverage": bool(project_ball),
                "jersey_number": None,
                "jersey_confidence": None,
            }
        )
    balls.sort(key=lambda item: (item["entity_id"] is None, item["entity_id"] or 0, item["track_id"] or 0))
    return balls


def _jersey_summary(players: list[Mapping[str, Any]], backend: str | None) -> dict[str, Any]:
    confidences = [player["jersey_confidence"] for player in players if player["jersey_confidence"] is not None]
    not_run = backend == "noop" or not confidences
    accepted = sum(1 for player in players if player["jersey_status"] == "accepted")
    if not_run:
        acceptance = _ratio(None, len(players))
        average = None
        samples = None
        label = _JERSEY_UNKNOWN_LABEL
        status = "not_run"
    else:
        acceptance = _ratio(accepted, len(players))
        average = round(sum(confidences) / len(confidences), 6)
        samples = len(confidences)
        label = None
        status = "measured"
    return {
        "backend_used": backend,
        "status": status,
        "label": label,
        "players": len(players),
        "acceptance": acceptance,
        "average_confidence": average,
        "confidence_samples": samples,
    }


def _speed_ratio(players: list[Mapping[str, Any]]) -> dict[str, Any]:
    measured = [player for player in players if player["max_speed_mps"] is not None]
    cautioned = [
        player
        for player in measured
        if player["speed_caution"] and player["max_speed_mps"] is not None
    ]
    return _ratio(len(cautioned), len(measured))


def _short_ratio(players: list[Mapping[str, Any]], threshold: float | None) -> dict[str, Any]:
    measured = [player for player in players if player["no_coordinates"] is False]
    supporting = [player for player in measured if player["short_supporting_path"]]
    visible_rate: dict[str, Any]
    if threshold is None:
        visible_rate = {
            "numerator": None,
            "denominator": None,
            "ratio": None,
            "threshold_sec": None,
            "enabled": False,
        }
    else:
        known = [player for player in measured if player["visible_duration_sec"] is not None]
        short = [player for player in known if player["short_visible_track"] is True]
        visible_rate = _ratio(len(short), len(known))
        visible_rate["threshold_sec"] = threshold
        visible_rate["enabled"] = True
    return {
        "short_supporting_path": _ratio(len(supporting), len(measured)),
        "short_visible_track": visible_rate,
    }


def _warnings(shots: list[Mapping[str, Any]], players: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    warnings: list[dict[str, Any]] = []
    for shot in shots:
        if shot["valid"] is True:
            continue
        time_range = None
        if shot["start_timestamp_sec"] is not None or shot["frame_start"] is not None:
            time_range = {
                "start_timestamp_sec": shot["start_timestamp_sec"],
                "end_timestamp_sec": shot["end_timestamp_sec"],
                "frame_start": shot["frame_start"],
                "frame_end": shot["frame_end"],
            }
        warnings.append(
            {
                "type": "calibration_invalid",
                "time_range": time_range,
                "shot_id": shot["shot_id"],
                "player_key": None,
                "entity_ids": [],
                "track_ids": [],
                "reason": shot["reason"],
                "text": None,
            }
        )
    for player in players:
        identity = {
            "player_key": player["player_key"],
            "entity_ids": list(player["entity_ids"]),
            "track_ids": list(player["track_ids"]),
            "class_name": player["class_name"],
        }
        if player["max_speed_mps"] is not None and player["speed_caution"]:
            warnings.append(
                {
                    "type": "speed_caution",
                    "time_range": None,
                    **identity,
                    "max_speed_mps": player["max_speed_mps"],
                    "supporting_samples": player["supporting_samples"],
                    "supporting_duration_sec": player["supporting_duration_sec"],
                    "text": player["speed_caution"],
                    "note": _SUPPORTING_NOTE,
                }
            )
        if player["short_supporting_path"]:
            warnings.append(
                {
                    "type": "short_supporting_path",
                    "time_range": None,
                    **identity,
                    "supporting_samples": player["supporting_samples"],
                    "supporting_duration_sec": player["supporting_duration_sec"],
                    "text": player["speed_caution"],
                    "note": (
                        "The peak-speed segment is shorter than sprint_min_duration_sec or has "
                        "fewer than min_speed_samples. This player has meter coordinates, so this "
                        "is not a no-coordinate span. " + _SUPPORTING_NOTE
                    ),
                }
            )
        if player["short_visible_track"] is True:
            warnings.append(
                {
                    "type": "short_visible_track",
                    "time_range": player["visible_time_range"],
                    **identity,
                    "visible_duration_sec": player["visible_duration_sec"],
                    "text": None,
                    "note": (
                        "Visible duration is the span of frames where this player was tracked. "
                        "It is not sprint_min_duration_sec and not the peak-speed segment."
                    ),
                }
            )
        if player["jersey_status"] == "unknown":
            warnings.append(
                {
                    "type": "jersey_unknown",
                    "time_range": None,
                    **identity,
                    "jersey_number": player["jersey_number"],
                    "jersey_confidence": player["jersey_confidence"],
                    "jersey_votes": player["jersey_votes"],
                    "text": None,
                    "note": (
                        "Jersey confidence is unknown. A null confidence is not 0. "
                        "jersey_votes 0 means no accepted votes, not 0% confidence. "
                        "Failed reads are not localized to a timestamp."
                    ),
                }
            )
    return warnings


def _index_identities(identities: list[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    indexed: dict[str, Mapping[str, Any]] = {}
    for item in identities:
        key = _text(item.get("player_key"))
        if key is not None:
            indexed.setdefault(key, item)
    return indexed


def _identity_for(
    player: Mapping[str, Any],
    indexed: Mapping[str, Mapping[str, Any]],
    identities: list[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    key = _text(player.get("player_key"))
    if key is not None and key in indexed:
        return indexed[key]
    entity_ids = set(_id_list(player.get("entity_ids"), player.get("entity_id")))
    if not entity_ids:
        return None
    for item in identities:
        values = _id_list(item.get("entity_ids"))
        if entity_ids.intersection(values):
            return item
    return None


def _visibility(
    rows: list[Mapping[str, Any]],
    player_key: str | None,
    entity_ids: list[int],
    track_ids: list[int],
) -> dict[str, Any]:
    entities = set(entity_ids)
    tracks = set(track_ids)
    timestamps: list[float] = []
    frames: list[int] = []
    for row in rows:
        frame_idx = _optional_int(row.get("frame_idx"))
        timestamp = _finite_number(row.get("timestamp_sec"))
        boxes = row.get("tracks") if isinstance(row.get("tracks"), list) else []
        matched = False
        for box in boxes:
            if not isinstance(box, dict) or box.get("class_name") not in PLAYER_CLASSES:
                continue
            key = _text(box.get("player_key"))
            entity_id = _optional_int(box.get("entity_id"))
            track_id = _optional_int(box.get("track_id"))
            if player_key is not None and key == player_key:
                matched = True
            elif entity_id is not None and entity_id in entities:
                matched = True
            elif track_id is not None and track_id in tracks:
                matched = True
            if matched:
                break
        if not matched:
            continue
        if timestamp is not None:
            timestamps.append(timestamp)
        if frame_idx is not None:
            frames.append(frame_idx)
    if not timestamps and not frames:
        return {"visible_duration_sec": None, "time_range": None}
    time_range = {
        "start_timestamp_sec": min(timestamps) if timestamps else None,
        "end_timestamp_sec": max(timestamps) if timestamps else None,
        "frame_start": min(frames) if frames else None,
        "frame_end": max(frames) if frames else None,
    }
    duration = None if not timestamps else round(max(timestamps) - min(timestamps), 6)
    return {"visible_duration_sec": duration, "time_range": time_range}


def _player_class(
    rows: list[Mapping[str, Any]],
    player_key: str | None,
    entity_ids: list[int],
    track_ids: list[int],
) -> str:
    entities = set(entity_ids)
    tracks = set(track_ids)
    names: set[str] = set()
    for row in rows:
        boxes = row.get("tracks") if isinstance(row.get("tracks"), list) else []
        for box in boxes:
            if not isinstance(box, dict) or box.get("class_name") not in PLAYER_CLASSES:
                continue
            key = _text(box.get("player_key"))
            entity_id = _optional_int(box.get("entity_id"))
            track_id = _optional_int(box.get("track_id"))
            matched = (player_key is not None and key == player_key) or (
                entity_id is not None and entity_id in entities
            ) or (track_id is not None and track_id in tracks)
            if matched and isinstance(box.get("class_name"), str):
                names.add(box["class_name"])
    if names == {"goalkeeper"}:
        return "goalkeeper"
    return "player"


def _team_id(identity: Mapping[str, Any] | None, report_team: Any) -> int | None:
    if identity is not None and "team_id" in identity:
        return _optional_int(identity.get("team_id"))
    if isinstance(report_team, str) and report_team.strip().isdigit():
        return int(report_team.strip())
    return _optional_int(report_team)


def _thresholds(report: Mapping[str, Any]) -> dict[str, float | int]:
    rule = report.get("speed_caution_rule")
    samples = None
    duration = None
    if isinstance(rule, dict):
        if "min_samples" in rule:
            samples = _optional_int(rule.get("min_samples"))
        if "min_path_duration_sec" in rule:
            duration = _finite_number(rule.get("min_path_duration_sec"))
    if samples is None or samples < 2:
        samples = 4
    if duration is None or duration <= 0:
        duration = 1.0
    return {"min_speed_samples": samples, "sprint_min_duration_sec": duration}


def _window(report: Mapping[str, Any], manifest: Mapping[str, Any] | None) -> dict[str, Any] | None:
    for source in (report, manifest):
        if not isinstance(source, Mapping):
            continue
        window = source.get("window")
        if isinstance(window, dict):
            return {
                "start_sec": _finite_number(window.get("start_sec")),
                "duration_sec": _finite_number(window.get("duration_sec"))
                if window.get("duration_sec") is not None
                else None,
                "effective_start_sec": _finite_number(window.get("effective_start_sec")),
                "effective_duration_sec": _finite_number(window.get("effective_duration_sec")),
            }
    return None


def _video(report: Mapping[str, Any], video_meta: Mapping[str, Any]) -> dict[str, Any]:
    video = report.get("video") if isinstance(report.get("video"), dict) else {}
    def pick(name: str) -> Any:
        if name in video and video.get(name) is not None:
            return video.get(name)
        return video_meta.get(name)

    return {
        "path": _first_text(pick("path"), video_meta.get("path")),
        "width": _optional_int(pick("width")),
        "height": _optional_int(pick("height")),
        "fps": _finite_number(pick("fps")),
        "duration_sec": _finite_number(pick("duration_sec")),
    }


def _pitch_size(
    calibration: Mapping[str, Any],
    report: Mapping[str, Any],
) -> tuple[float | None, float | None]:
    for source in (calibration, report):
        length = _finite_number(source.get("pitch_length_m"))
        width = _finite_number(source.get("pitch_width_m"))
        if length is not None and length > 0 and width is not None and width > 0:
            return length, width
    return None, None


def _coordinate_system(length: float | None, width: float | None) -> dict[str, Any]:
    center = None
    if length is not None and width is not None:
        center = [round(length / 2.0, 4), round(width / 2.0, 4)]
    note = _COORDINATE_NOTE
    if length is not None and width is not None and (abs(length - 105.0) > 1e-6 or abs(width - 68.0) > 1e-6):
        note += f" This run recorded a pitch of {length:g} x {width:g} m with center ({center[0]:g}, {center[1]:g}). Coordinates were not converted."
    return {
        "origin": "near_sideline_left_goal_line",
        "standard_length_m": 105.0,
        "standard_width_m": 68.0,
        "standard_center_m": [52.5, 34.0],
        "pitch_length_m": length,
        "pitch_width_m": width,
        "center_m": center,
        "converts_coordinates": False,
        "note": note,
    }


def _notes(short_visible_sec: float | None) -> list[str]:
    notes = [
        _COORDINATE_NOTE,
        _UNKNOWN_POLICY["note"],
        "max_speed_mps is copied from report.json and is not rewritten.",
        _SUPPORTING_NOTE,
        "Frame denominators are the number of tracks.jsonl records, not video_fps times duration.",
        "Shot-level validity counts a shot as soon as one frame passes. Frame-level and point-level rates include the uncalibrated frames inside that shot.",
        "This phase does not report an off-screen or extrapolated-track ratio.",
        "Jersey confidence cannot be placed on a timestamp: tracks.jsonl has no jersey_confidence and there is no per-crop OCR log.",
    ]
    if short_visible_sec is None:
        notes.append(
            "short_visible_track is off. quality.short_visible_track_sec is null, so the "
            "speed-caution thresholds are not reused as a visible-duration limit."
        )
    else:
        notes.append(
            "short_visible_track uses quality.short_visible_track_sec "
            f"({short_visible_sec:g} s). Players with calibrated_frames == 0 stay under no coordinates."
        )
    return notes


def _backend_from_stages(stages: Any) -> str | None:
    if not isinstance(stages, (list, tuple)):
        return None
    for stage in stages:
        if isinstance(stage, Mapping):
            name = stage.get("name")
            metrics = stage.get("metrics")
        else:
            name = getattr(stage, "name", None)
            metrics = getattr(stage, "metrics", None)
        if name != "jersey_ocr" or not isinstance(metrics, Mapping):
            continue
        backend = metrics.get("backend_used")
        if isinstance(backend, str) and backend.strip():
            return backend.strip()
    return None


def _ratio(numerator: int | None, denominator: int | None) -> dict[str, Any]:
    if numerator is None or denominator is None or denominator == 0:
        return {"numerator": numerator, "denominator": denominator, "ratio": None}
    if numerator < 0 or denominator < 0:
        return {"numerator": None, "denominator": None, "ratio": None}
    return {
        "numerator": numerator,
        "denominator": denominator,
        "ratio": round(numerator / denominator, 6),
    }


def _coords(track: Mapping[str, Any]) -> tuple[float, float] | None:
    if "pitch_x_m" not in track or "pitch_y_m" not in track:
        return None
    x_coord = _finite_number(track.get("pitch_x_m"))
    y_coord = _finite_number(track.get("pitch_y_m"))
    if x_coord is None or y_coord is None:
        return None
    return x_coord, y_coord


def _copied_number(raw: Mapping[str, Any], field: str) -> float | None:
    if field not in raw:
        return None
    return _finite_number(raw.get(field))


def _copied_int(raw: Mapping[str, Any], field: str) -> int | None:
    if field not in raw:
        return None
    return _optional_int(raw.get(field))


def _finite_number(value: Any) -> float | None:
    """Return a finite number. Strings, blanks, and booleans stay unknown."""

    if value is None or isinstance(value, bool) or isinstance(value, str):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if math.isfinite(number):
            return number
    return None


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool) or isinstance(value, str):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and math.isfinite(value) and value >= 0 and value.is_integer():
        return int(value)
    return None


def _confidence(value: Any) -> float | None:
    number = _finite_number(value)
    if number is None or not 0.0 <= number <= 1.0:
        return None
    return number


def _jersey_number(value: Any) -> int | str | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return None


def _votes(value: Any) -> int | None:
    if value is None:
        return None
    return _optional_int(value)


def _text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _first_text(*values: Any) -> str | None:
    for value in values:
        text = _text(value)
        if text is not None:
            return text
    return None


def _id_list(*groups: Any) -> list[int]:
    found: list[int] = []
    seen: set[int] = set()
    for group in groups:
        if isinstance(group, bool):
            continue
        items = [group] if isinstance(group, int) else group
        if isinstance(items, (str, bytes)) or not isinstance(items, (list, tuple)):
            continue
        for value in items:
            parsed = _optional_int(value)
            if parsed is None or parsed in seen:
                continue
            seen.add(parsed)
            found.append(parsed)
    found.sort()
    return found
