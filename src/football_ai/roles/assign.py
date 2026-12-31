"""Separate outfield players, goalkeepers, referees, and sideline staff.

The default COCO detector labels every person as ``player``. This module
keeps a box as a player when its shirt matches one of the two team colors.
A shirt that matches neither team is not deleted. Near either end of the
visible formation it is a goalkeeper. Inside the formation it is a referee.
Outside the formation it is sideline staff.

A detector that already emitted ``goalkeeper`` or ``referee`` is left
unchanged. When the two team colors cannot be separated, every label stays
as the detector wrote it.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from football_ai.tracking.reid import _cosine, _two_means

_LOCKED = frozenset({"goalkeeper", "referee", "ball", "staff"})
_ROLE_RANK = {"goalkeeper": 0, "player": 1, "referee": 2, "staff": 3}


@dataclass(frozen=True)
class RoleObservation:
    """One person box and the shirt feature used to assign its role."""

    frame_idx: int
    box_index: int
    class_name: str
    bbox_xyxy: tuple[float, float, float, float]
    feature: np.ndarray | None


def assign_roles(
    observations: Sequence[RoleObservation],
    *,
    team_similarity_thresh: float,
    min_feature_boxes: int,
    end_zone_fraction: float,
    link_iou: float,
) -> dict[tuple[int, int], str]:
    """Return ``(frame_idx, box_index) -> class_name`` for boxes that change.

    Boxes that should keep the detector label are omitted.
    """

    candidates = [
        item
        for item in observations
        if item.class_name == "player" and item.feature is not None
    ]
    if len(candidates) < max(2, int(min_feature_boxes)):
        return {}
    centers = _team_centers(
        [item.feature for item in candidates if item.feature is not None],
        team_similarity_thresh=team_similarity_thresh,
    )
    if centers is None:
        return {}

    by_frame: dict[int, list[RoleObservation]] = defaultdict(list)
    for item in observations:
        by_frame[item.frame_idx].append(item)

    raw: dict[tuple[int, int], str] = {}
    for frame_idx, items in by_frame.items():
        raw.update(
            _label_frame(
                items,
                centers=centers,
                team_similarity_thresh=team_similarity_thresh,
                end_zone_fraction=end_zone_fraction,
            )
        )
    voted = _vote_links(observations, raw, link_iou=link_iou)
    changed: dict[tuple[int, int], str] = {}
    for item in observations:
        key = (item.frame_idx, item.box_index)
        label = voted.get(key)
        if label is not None and label != item.class_name:
            changed[key] = label
    return changed


def _team_centers(
    features: Sequence[np.ndarray],
    *,
    team_similarity_thresh: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    labels = _two_means(features)
    if not labels or len(set(labels)) < 2:
        return None
    matrix = np.stack([np.asarray(feature, dtype=np.float64).reshape(-1) for feature in features])
    assigned = np.asarray(labels)
    centers: list[np.ndarray] = []
    for label in (0, 1):
        members = matrix[assigned == label]
        if len(members) == 0:
            return None
        center = members.mean(axis=0)
        norm = float(np.linalg.norm(center))
        if norm <= 1e-8:
            return None
        center = center / norm
        kept = [row for row in members if _cosine(row, center) >= team_similarity_thresh]
        if len(kept) < 2:
            return None
        cleaned = np.stack(kept).mean(axis=0)
        cleaned_norm = float(np.linalg.norm(cleaned))
        if cleaned_norm <= 1e-8:
            return None
        centers.append(cleaned / cleaned_norm)
    if _cosine(centers[0], centers[1]) >= 0.92:
        return None
    return centers[0], centers[1]


def _label_frame(
    items: Sequence[RoleObservation],
    *,
    centers: tuple[np.ndarray, np.ndarray],
    team_similarity_thresh: float,
    end_zone_fraction: float,
) -> dict[tuple[int, int], str]:
    team_feet: list[tuple[float, float]] = []
    odd: list[RoleObservation] = []
    for item in items:
        if item.class_name in _LOCKED or item.class_name != "player" or item.feature is None:
            continue
        score = max(_cosine(item.feature, centers[0]), _cosine(item.feature, centers[1]))
        if score >= team_similarity_thresh:
            team_feet.append(_foot(item.bbox_xyxy))
        else:
            odd.append(item)
    if len(team_feet) < 4 or not odd:
        return {}

    axis = _formation_axis(team_feet)
    projections = [float(np.dot(np.asarray(foot), axis)) for foot in team_feet]
    low = min(projections)
    high = max(projections)
    span = high - low
    if span <= 1.0:
        return {}
    xs = [foot[0] for foot in team_feet]
    ys = [foot[1] for foot in team_feet]
    margin_x = max(12.0, 0.08 * (max(xs) - min(xs)))
    margin_y = max(12.0, 0.08 * (max(ys) - min(ys)))
    left, right = min(xs) - margin_x, max(xs) + margin_x
    top, bottom = min(ys) - margin_y, max(ys) + margin_y
    perpendicular = np.array([-axis[1], axis[0]])
    laterals = [float(np.dot(np.asarray(foot), perpendicular)) for foot in team_feet]
    lat_low, lat_high = min(laterals), max(laterals)
    lat_margin = max(12.0, 0.12 * max(1.0, lat_high - lat_low))

    labels: dict[tuple[int, int], str] = {}
    for item in odd:
        foot = _foot(item.bbox_xyxy)
        projected = float(np.dot(np.asarray(foot), axis))
        lateral = float(np.dot(np.asarray(foot), perpendicular))
        near_end = (
            projected <= low
            or projected >= high
            or min(abs(projected - low), abs(projected - high)) <= end_zone_fraction * span
        )
        in_lane = lat_low - lat_margin <= lateral <= lat_high + lat_margin
        # A goalkeeper often stands behind the outfield pack, so an odd shirt
        # at or beyond either end stays a goalkeeper even when it sits outside that pack.
        if near_end and in_lane:
            labels[(item.frame_idx, item.box_index)] = "goalkeeper"
            continue
        if foot[0] < left or foot[0] > right or foot[1] < top or foot[1] > bottom:
            labels[(item.frame_idx, item.box_index)] = "staff"
            continue
        labels[(item.frame_idx, item.box_index)] = "referee"
    return labels


def _vote_links(
    observations: Sequence[RoleObservation],
    raw: dict[tuple[int, int], str],
    *,
    link_iou: float,
) -> dict[tuple[int, int], str]:
    """Majority-vote a role along short IoU links. Ties keep the goalkeeper."""

    by_frame: dict[int, list[RoleObservation]] = defaultdict(list)
    for item in observations:
        if item.class_name == "player":
            by_frame[item.frame_idx].append(item)
    parent: dict[tuple[int, int], tuple[int, int]] = {}

    def find(key: tuple[int, int]) -> tuple[int, int]:
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    frames = sorted(by_frame)
    for previous, current in zip(frames, frames[1:]):
        pairs: list[tuple[float, tuple[int, int], tuple[int, int]]] = []
        for left in by_frame[previous]:
            for right in by_frame[current]:
                score = _iou(left.bbox_xyxy, right.bbox_xyxy)
                if score >= link_iou:
                    pairs.append((score, (left.frame_idx, left.box_index), (right.frame_idx, right.box_index)))
        pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
        used_left: set[tuple[int, int]] = set()
        used_right: set[tuple[int, int]] = set()
        for _score, left_key, right_key in pairs:
            if left_key in used_left or right_key in used_right:
                continue
            used_left.add(left_key)
            used_right.add(right_key)
            root_left, root_right = find(left_key), find(right_key)
            if root_left != root_right:
                parent[root_right] = root_left

    groups: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for item in observations:
        if item.class_name != "player":
            continue
        key = (item.frame_idx, item.box_index)
        groups[find(key)].append(key)

    voted: dict[tuple[int, int], str] = {}
    for members in groups.values():
        labels = [raw[key] for key in members if key in raw]
        if not labels:
            continue
        counts = Counter(labels)
        best = sorted(counts, key=lambda name: (-counts[name], _ROLE_RANK.get(name, 9)))[0]
        for key in members:
            if key in raw:
                voted[key] = best
    return voted


def _formation_axis(feet: Sequence[tuple[float, float]]) -> np.ndarray:
    matrix = np.asarray(feet, dtype=np.float64)
    centered = matrix - matrix.mean(axis=0)
    if len(centered) < 2:
        return np.array([1.0, 0.0])
    covariance = centered.T @ centered
    values, vectors = np.linalg.eigh(covariance)
    axis = vectors[:, int(np.argmax(values))]
    norm = float(np.linalg.norm(axis))
    if norm <= 1e-8:
        return np.array([1.0, 0.0])
    return axis / norm


def _foot(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    x1, _y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, y2)


def _iou(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_left = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    area_right = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = area_left + area_right - inter
    if union <= 0.0:
        return 0.0
    return inter / union
