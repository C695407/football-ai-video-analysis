"""Distance, speed, and sprints on the pitch plane.

Only samples with both pitch coordinates are used. A shot change, an
uncalibrated sample, a time gap longer than ``max_gap_sec``, or a single
step faster than ``max_step_speed_mps`` ends the current path. The jump
across that break is not displacement. Speed and sprints use Savitzky-Golay
smoothed positions inside each remaining path. A speed sample still faster
than the cap is not a max speed. A player with no two-point path keeps null
distance, speed, and sprint fields instead of zeros.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from football_ai.config import MetricsConfig
from football_ai.metrics.smooth import smooth_series
from football_ai.schemas import PlayerSummary

_MEASURED_CLASSES = frozenset({"player", "goalkeeper"})
# A step this close to the cap is the same step, not a faster one.
_STEP_CAP_TOLERANCE_MPS = 1e-4


@dataclass(frozen=True)
class Sample:
    """One tracked person on one frame. Coordinates are meters or both null."""

    frame_idx: int
    timestamp_sec: float
    shot_id: int
    x_m: float | None
    y_m: float | None
    track_id: int
    entity_id: int
    team_id: int | None
    jersey_number: str | None
    player_key: str | None
    class_name: str

    @property
    def calibrated(self) -> bool:
        return self.x_m is not None and self.y_m is not None


@dataclass(frozen=True)
class RunningTotals:
    """What one identity accumulated, plus the points drawn on a heatmap."""

    summary: PlayerSummary
    points_m: tuple[tuple[float, float], ...]
    team_id: int | None


def samples_from_rows(rows: list[dict[str, object]]) -> list[Sample]:
    """Read player and goalkeeper samples. The ball is not a runner."""

    samples: list[Sample] = []
    for row in rows:
        shot_id = int(row["shot_id"])  # type: ignore[arg-type]
        frame_idx = int(row["frame_idx"])  # type: ignore[arg-type]
        timestamp = float(row["timestamp_sec"])  # type: ignore[arg-type]
        tracks = row["tracks"]
        if not isinstance(tracks, list):
            continue
        for track in tracks:
            if not isinstance(track, dict) or track.get("class_name") not in _MEASURED_CLASSES:
                continue
            samples.append(_sample(track, frame_idx, timestamp, shot_id))
    return samples


def group_samples(samples: list[Sample]) -> dict[tuple[str, object], list[Sample]]:
    """Group by ``player_key`` when any sample of that entity has one.

    Otherwise each ``entity_id`` stays its own group. ``summarize`` and the
    match report both use this rule, so a report row lines up with one
    metrics row and does not merge two different people.
    """

    key_by_entity: dict[int, str] = {}
    for sample in samples:
        if sample.player_key:
            key_by_entity.setdefault(sample.entity_id, sample.player_key)
    groups: dict[tuple[str, object], list[Sample]] = defaultdict(list)
    for sample in samples:
        key = key_by_entity.get(sample.entity_id)
        if key:
            identity: tuple[str, object] = ("player_key", key)
        else:
            identity = ("entity", sample.entity_id)
        groups[identity].append(sample)
    return groups


def summarize(samples: list[Sample], settings: MetricsConfig) -> list[RunningTotals]:
    """One row per ``player_key``, or per ``entity_id`` when no key exists.

    Entities that share a ``player_key`` are the same person. Different keys
    and different entity ids are never stitched together.
    """

    groups = group_samples(samples)
    totals = [_summarize_group(identity, group, settings) for identity, group in groups.items()]
    totals.sort(
        key=lambda item: (
            item.summary.player_key or "",
            item.summary.entity_id if item.summary.entity_id is not None else -1,
            item.summary.track_id,
        )
    )
    return totals


def split_segments(
    samples: list[Sample],
    max_gap_sec: float,
    max_step_speed_mps: float | None = None,
) -> list[list[Sample]]:
    """Maximal calibrated runs. The sample that breaks a run is not a step.

    ``max_step_speed_mps`` drops a single step that is too fast to be running.
    ``None`` leaves that check off. The jump itself is not displacement.
    """

    ordered = sorted(samples, key=lambda sample: (sample.timestamp_sec, sample.frame_idx, sample.track_id))
    segments: list[list[Sample]] = []
    current: list[Sample] = []
    previous: Sample | None = None
    for sample in ordered:
        broken = not _continues(previous, sample, max_gap_sec) or _step_too_fast(
            previous,
            sample,
            max_step_speed_mps,
        )
        if broken:
            if len(current) >= 2:
                segments.append(current)
            current = [sample] if sample.calibrated else []
        else:
            current.append(sample)
        previous = sample
    if len(current) >= 2:
        segments.append(current)
    return segments


def capped_peak_mps(speed: np.ndarray, max_step_speed_mps: float) -> float | None:
    """Highest finite speed at or under one allowed step, or null when none remain."""

    limit = max_step_speed_mps + _STEP_CAP_TOLERANCE_MPS
    usable = speed[np.isfinite(speed) & (speed <= limit)]
    if usable.size == 0:
        return None
    return float(np.max(usable))


def speeds_mps(xs: np.ndarray, ys: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Central differences inside one segment. Endpoints use one-sided steps."""

    count = len(times)
    speed = np.full(count, np.nan, dtype=np.float64)
    if count < 2:
        return speed
    speed[0] = _step_speed(xs[0], ys[0], times[0], xs[1], ys[1], times[1])
    speed[-1] = _step_speed(xs[-2], ys[-2], times[-2], xs[-1], ys[-1], times[-1])
    for index in range(1, count - 1):
        speed[index] = _step_speed(
            xs[index - 1],
            ys[index - 1],
            times[index - 1],
            xs[index + 1],
            ys[index + 1],
            times[index + 1],
        )
    return speed


def sprint_stats(
    times: np.ndarray,
    speed: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    threshold_mps: float,
    min_duration_sec: float,
) -> tuple[int, float, float]:
    """Count runs at or above ``threshold_mps`` lasting at least ``min_duration_sec``.

    The third value is the summed duration of accepted sprints, in seconds.
    Duration is the time from the first fast sample to the last. A missing
    sample never reaches this function: the caller already split the path.
    """

    count = 0
    distance = 0.0
    duration = 0.0
    start: int | None = None

    def close(end: int) -> None:
        nonlocal count, distance, duration, start
        if start is None:
            return
        span = float(times[end] - times[start])
        if span >= min_duration_sec - 1e-9:
            count += 1
            distance += _path_length(xs[start : end + 1], ys[start : end + 1])
            duration += span
        start = None

    for index, value in enumerate(speed):
        # 1e-4 m/s absorbs a Savitzky-Golay rounding error on an exact threshold.
        fast = bool(np.isfinite(value) and value >= threshold_mps - 1e-4)
        if fast and start is None:
            start = index
        elif not fast and start is not None:
            close(index - 1)
    if start is not None:
        close(len(speed) - 1)
    return count, distance, duration


def _summarize_group(
    identity: tuple[str, object],
    samples: list[Sample],
    settings: MetricsConfig,
) -> RunningTotals:
    segments = split_segments(samples, settings.max_gap_sec, settings.max_step_speed_mps)
    points = [
        (float(sample.x_m), float(sample.y_m))
        for sample in samples
        if sample.calibrated and sample.x_m is not None and sample.y_m is not None
    ]
    distance = 0.0
    peak: float | None = None
    sprint_count = 0
    sprint_distance = 0.0
    sprint_duration = 0.0
    measured = False
    for segment in segments:
        times = np.array([sample.timestamp_sec for sample in segment], dtype=np.float64)
        raw_x = np.array([sample.x_m for sample in segment], dtype=np.float64)
        raw_y = np.array([sample.y_m for sample in segment], dtype=np.float64)
        xs = smooth_series(raw_x, settings.smooth_window, settings.smooth_polyorder)
        ys = smooth_series(raw_y, settings.smooth_window, settings.smooth_polyorder)
        distance += _path_length(xs, ys)
        measured = True
        speed = speeds_mps(xs, ys, times)
        local_peak = capped_peak_mps(speed, settings.max_step_speed_mps)
        if local_peak is not None:
            peak = local_peak if peak is None else max(peak, local_peak)
        bursts, burst_distance, burst_duration = sprint_stats(
            times,
            speed,
            xs,
            ys,
            threshold_mps=settings.sprint_speed_mps,
            min_duration_sec=settings.sprint_min_duration_sec,
        )
        sprint_count += bursts
        sprint_distance += burst_distance
        sprint_duration += burst_duration
    kind, value = identity
    player_key = str(value) if kind == "player_key" else None
    summary = PlayerSummary(
        track_id=min(sample.track_id for sample in samples),
        team=_majority_team(samples),
        jersey_number=_majority_jersey(samples),
        distance_m=None if not measured else round(distance, 4),
        max_speed_mps=None if peak is None else round(peak, 4),
        sprint_count=None if not measured else sprint_count,
        player_key=player_key,
        entity_id=min(sample.entity_id for sample in samples),
        sprint_distance_m=None if not measured else round(sprint_distance, 4),
        sprint_duration_sec=None if not measured else round(sprint_duration, 4),
    )
    team_votes = [sample.team_id for sample in samples if sample.team_id is not None]
    team_id = Counter(team_votes).most_common(1)[0][0] if team_votes else None
    return RunningTotals(summary=summary, points_m=tuple(points), team_id=team_id)


def _step_too_fast(previous: Sample | None, sample: Sample, max_step_speed_mps: float | None) -> bool:
    """True when the step from ``previous`` to ``sample`` cannot be running."""

    if max_step_speed_mps is None or previous is None:
        return False
    if not previous.calibrated or not sample.calibrated:
        return False
    if previous.x_m is None or previous.y_m is None or sample.x_m is None or sample.y_m is None:
        return False
    dt = sample.timestamp_sec - previous.timestamp_sec
    if dt <= 0.0:
        return sample.x_m != previous.x_m or sample.y_m != previous.y_m
    speed = _step_speed(
        previous.x_m,
        previous.y_m,
        previous.timestamp_sec,
        sample.x_m,
        sample.y_m,
        sample.timestamp_sec,
    )
    return bool(np.isfinite(speed) and speed > max_step_speed_mps + _STEP_CAP_TOLERANCE_MPS)


def _continues(previous: Sample | None, sample: Sample, max_gap_sec: float) -> bool:
    if previous is None or not sample.calibrated or not previous.calibrated:
        return False
    if sample.shot_id != previous.shot_id:
        return False
    gap = sample.timestamp_sec - previous.timestamp_sec
    return 0.0 <= gap <= max_gap_sec


def _path_length(xs: np.ndarray, ys: np.ndarray) -> float:
    if len(xs) < 2:
        return 0.0
    return float(np.sum(np.hypot(np.diff(xs), np.diff(ys))))


def _step_speed(x0: float, y0: float, t0: float, x1: float, y1: float, t1: float) -> float:
    dt = t1 - t0
    if dt <= 0.0:
        return float("nan")
    return float(np.hypot(x1 - x0, y1 - y0) / dt)


def _majority_team(samples: list[Sample]) -> str | None:
    votes = [sample.team_id for sample in samples if sample.team_id is not None]
    if not votes:
        return None
    ranked = Counter(votes).most_common(2)
    if len(ranked) == 2 and ranked[0][1] == ranked[1][1]:
        return None
    return str(ranked[0][0])


def _majority_jersey(samples: list[Sample]) -> str | None:
    votes = [sample.jersey_number for sample in samples if sample.jersey_number]
    if not votes:
        return None
    return str(Counter(votes).most_common(1)[0][0])


def _sample(track: dict[str, object], frame_idx: int, timestamp: float, shot_id: int) -> Sample:
    x_value = track.get("pitch_x_m")
    y_value = track.get("pitch_y_m")
    x_m = float(x_value) if isinstance(x_value, (int, float)) and not isinstance(x_value, bool) else None
    y_m = float(y_value) if isinstance(y_value, (int, float)) and not isinstance(y_value, bool) else None
    if (x_m is None) != (y_m is None):
        x_m = None
        y_m = None
    jersey = track.get("jersey_number")
    jersey_text = str(jersey) if isinstance(jersey, int) and not isinstance(jersey, bool) else None
    if isinstance(jersey, str) and jersey.strip():
        jersey_text = jersey.strip()
    player_key = track.get("player_key")
    key = player_key.strip() if isinstance(player_key, str) and player_key.strip() else None
    team = track.get("team_id")
    team_id = team if isinstance(team, int) and not isinstance(team, bool) and team >= 0 else None
    return Sample(
        frame_idx=frame_idx,
        timestamp_sec=timestamp,
        shot_id=shot_id,
        x_m=x_m,
        y_m=y_m,
        track_id=int(track["track_id"]),  # type: ignore[arg-type]
        entity_id=int(track["entity_id"]),  # type: ignore[arg-type]
        team_id=team_id,
        jersey_number=jersey_text,
        player_key=key,
        class_name=str(track.get("class_name")),
    )
