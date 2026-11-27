"""Lightweight jersey appearance, two-team colors, and cross-shot ids.

``AppearanceExtractor`` is the plug-in point for a later deep Re-ID model.
The default ``ColorHistogramExtractor`` uses the upper-torso HSV hue, masks
saturated grass when the jersey is still visible, and adds a small spatial
strip so it runs on CPU with NumPy only.

Cross-shot linking keeps ``track_id`` local to a shot and assigns a stable
``entity_id``. Players are matched inside the same team. Two tracks that
coexist in one shot are never merged, even when their shirts match.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

import numpy as np

from football_ai.tracking.bytetrack import PERSON_CLASSES, motion_group
from football_ai.tracking.shot_cut import as_bgr_image, bgr_to_hsv

_HUE_BINS = 24
_STRIP_BINS = 8
_STRIPS = 3
_SPATIAL_WEIGHT = 0.35
_LOW_SATURATION = 40
_DARK_VALUE = 80
_GRASS_HUE_MIN = 35
_GRASS_HUE_MAX = 90
_MIN_KEPT_FRACTION = 0.12


class AppearanceExtractor(Protocol):
    """Feature function a future Re-ID network can replace.

    ``image`` is a BGR frame (the OpenCV layout). ``bbox_xyxy`` is in pixels.
    Return a 1-D feature, or ``None`` when the crop cannot be described.
    Features for the same person should have a high cosine similarity.
    """

    def extract(self, image: Any, bbox_xyxy: Sequence[float]) -> Any | None:
        """Describe the person inside ``bbox_xyxy``."""


def _l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-8:
        return vector
    return vector / norm


def _mean_feature(features: Sequence[np.ndarray]) -> np.ndarray | None:
    if not features:
        return None
    stacked = np.stack([np.asarray(feature, dtype=np.float64).reshape(-1) for feature in features])
    if stacked.ndim != 2 or stacked.shape[1] == 0:
        return None
    mean = stacked.mean(axis=0)
    if not np.isfinite(mean).all():
        return None
    norm = float(np.linalg.norm(mean))
    if norm <= 1e-8:
        return None
    return mean / norm


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    if left.shape != right.shape:
        return 0.0
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom <= 1e-8:
        return 0.0
    return float(np.dot(left, right) / denom)


def _histogram(hsv: np.ndarray, mask: np.ndarray, hue_bins: int) -> np.ndarray:
    """Hue histogram plus two achromatic bins (dark, light)."""

    hist = np.zeros(hue_bins + 2, dtype=np.float64)
    if hsv.size == 0 or not np.any(mask):
        return hist
    hue = hsv[..., 0][mask]
    saturation = hsv[..., 1][mask]
    value = hsv[..., 2][mask]
    colorful = saturation >= _LOW_SATURATION
    if np.any(colorful):
        bins = np.clip((hue[colorful].astype(np.int32) * hue_bins) // 180, 0, hue_bins - 1)
        hist[:hue_bins] += np.bincount(bins, minlength=hue_bins)
    gray = ~colorful
    if np.any(gray):
        dark = value[gray] < _DARK_VALUE
        hist[hue_bins] += float(np.count_nonzero(dark))
        hist[hue_bins + 1] += float(np.count_nonzero(~dark))
    return hist


class ColorHistogramExtractor:
    """Jersey color feature from the upper torso. No model weights are loaded.

    Grass-green pixels are ignored when enough non-green pixels remain, so a
    box that includes the pitch does not look like a green shirt. A crop that
    is almost entirely green is kept as-is, which preserves a green kit.
    """

    def extract(self, image: Any, bbox_xyxy: Sequence[float]) -> np.ndarray | None:
        bgr = as_bgr_image(image)
        if bgr is None or len(bbox_xyxy) != 4:
            return None
        height, width = bgr.shape[:2]
        try:
            x1, y1, x2, y2 = (float(value) for value in bbox_xyxy)
        except (TypeError, ValueError):
            return None
        left = max(0, min(width - 1, int(math_floor(x1))))
        top = max(0, min(height - 1, int(math_floor(y1))))
        right = max(left + 1, min(width, int(math_ceil(x2))))
        bottom = max(top + 1, min(height, int(math_ceil(y2))))
        if right - left < 4 or bottom - top < 8:
            return None
        crop = bgr[top:bottom, left:right]
        crop_h, crop_w = crop.shape[:2]
        y0 = int(crop_h * 0.15)
        y1 = max(y0 + 1, int(crop_h * 0.60))
        x0 = int(crop_w * 0.15)
        x1 = max(x0 + 1, int(crop_w * 0.85))
        torso = crop[y0:y1, x0:x1]
        if torso.shape[0] < 2 or torso.shape[1] < 2:
            torso = crop
        hsv = bgr_to_hsv(torso)
        grass = (
            (hsv[..., 0] >= _GRASS_HUE_MIN)
            & (hsv[..., 0] <= _GRASS_HUE_MAX)
            & (hsv[..., 1] >= _LOW_SATURATION)
            & (hsv[..., 2] >= _DARK_VALUE)
        )
        kept = ~grass
        minimum = max(8, int(_MIN_KEPT_FRACTION * kept.size))
        if int(np.count_nonzero(kept)) < minimum:
            kept = np.ones(kept.shape, dtype=bool)
        global_hist = _l2_normalize(_histogram(hsv, kept, _HUE_BINS))
        strips: list[np.ndarray] = []
        torso_h = hsv.shape[0]
        for index in range(_STRIPS):
            start = index * torso_h // _STRIPS
            end = torso_h if index == _STRIPS - 1 else (index + 1) * torso_h // _STRIPS
            if end <= start:
                strips.append(np.zeros(_STRIP_BINS + 2, dtype=np.float64))
                continue
            strips.append(_histogram(hsv[start:end], kept[start:end], _STRIP_BINS))
        spatial = _l2_normalize(np.concatenate(strips))
        feature = _l2_normalize(np.concatenate((global_hist, _SPATIAL_WEIGHT * spatial)))
        if float(np.linalg.norm(feature)) <= 1e-8:
            return None
        return feature


def math_floor(value: float) -> int:
    return int(np.floor(value))


def math_ceil(value: float) -> int:
    return int(np.ceil(value))


@dataclass
class Tracklet:
    """Appearance collected for one within-shot ``track_id``."""

    track_id: int
    shot_id: int
    class_name: str
    first_frame: int
    features: list[np.ndarray] = field(default_factory=list)
    team_id: int | None = None
    entity_id: int | None = None

    def add_feature(self, feature: Any, limit: int) -> None:
        if feature is None or limit < 1:
            return
        vector = np.asarray(feature, dtype=np.float64).reshape(-1)
        if vector.size == 0 or not np.isfinite(vector).all():
            return
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-8:
            return
        self.features.append(vector / norm)
        if len(self.features) > limit:
            del self.features[: len(self.features) - limit]


def _two_means(features: Sequence[np.ndarray]) -> list[int]:
    """Cluster rows into two groups. Labels are ordered by the center, so they are stable."""

    count = len(features)
    if count == 0:
        return []
    if count == 1:
        return [0]
    matrix = np.stack([np.asarray(feature, dtype=np.float64).reshape(-1) for feature in features])
    squared = np.sum(matrix * matrix, axis=1, keepdims=True)
    distance = squared + squared.T - 2.0 * (matrix @ matrix.T)
    np.fill_diagonal(distance, -1.0)
    flat = int(np.argmax(distance))
    left_index, right_index = np.unravel_index(flat, distance.shape)
    center_a = matrix[int(left_index)].copy()
    center_b = matrix[int(right_index)].copy()
    labels = np.zeros(count, dtype=np.int64)
    for _ in range(25):
        dist_a = np.sum((matrix - center_a) ** 2, axis=1)
        dist_b = np.sum((matrix - center_b) ** 2, axis=1)
        updated = (dist_b < dist_a).astype(np.int64)
        if np.array_equal(updated, labels):
            break
        labels = updated
        if np.any(labels == 0):
            center_a = matrix[labels == 0].mean(axis=0)
        if np.any(labels == 1):
            center_b = matrix[labels == 1].mean(axis=0)
    centers = (center_a, center_b)
    order = sorted((0, 1), key=lambda index: tuple(np.round(centers[index], 5).tolist()))
    remap = {order[0]: 0, order[1]: 1}
    return [remap[int(label)] for label in labels]


def assign_team_ids(tracklets: Sequence[Tracklet], *, enabled: bool) -> None:
    """Set ``team_id`` to 0 or 1 for outfield players and goalkeepers.

    Referees, the ball, and tracks with no appearance stay ``None``. With
    fewer than two described players the two team colors cannot be separated,
    so every ``team_id`` stays ``None`` instead of inventing a split.
    """

    for tracklet in tracklets:
        tracklet.team_id = None
    if not enabled:
        return
    eligible = [
        tracklet
        for tracklet in tracklets
        if tracklet.class_name in {"player", "goalkeeper"} and tracklet.features
    ]
    means: list[np.ndarray] = []
    usable: list[Tracklet] = []
    for tracklet in eligible:
        mean = _mean_feature(tracklet.features)
        if mean is None:
            continue
        usable.append(tracklet)
        means.append(mean)
    if len(usable) < 2:
        return
    for tracklet, label in zip(usable, _two_means(means), strict=True):
        tracklet.team_id = int(label)


def _classes_compatible(left: str, right: str) -> bool:
    if left == "referee" or right == "referee":
        return left == right
    people = {"player", "goalkeeper"}
    if left in people and right in people:
        return True
    return left == right


def _teams_compatible(left: int | None, right: int | None, *, use_team: bool) -> bool:
    if not use_team:
        return True
    if left is None or right is None:
        return left is None and right is None
    return left == right


class _EntityGallery:
    def __init__(self, tracklet: Tracklet, limit: int) -> None:
        self.entity_id = int(tracklet.entity_id or 0)
        self.class_name = tracklet.class_name
        self.team_id = tracklet.team_id
        self.features: list[np.ndarray] = []
        self.mean: np.ndarray | None = None
        self.add(tracklet, limit)

    def add(self, tracklet: Tracklet, limit: int) -> None:
        self.class_name = tracklet.class_name
        if tracklet.team_id is not None:
            self.team_id = tracklet.team_id
        self.features.extend(tracklet.features)
        if len(self.features) > limit:
            self.features = self.features[-limit:]
        self.mean = _mean_feature(self.features)


def link_entities(
    tracklets: Sequence[Tracklet],
    *,
    similarity_thresh: float,
    use_team: bool,
    max_gallery: int,
    link_across_shots: bool,
) -> None:
    """Assign ``entity_id``. Linking looks only at earlier shots, one match each.

    The ball is not appearance-linked: each ball track keeps its own entity.
    Person tracks with an empty gallery also stay unlinked, which is the
    detections-only fallback.
    """

    ordered = sorted(tracklets, key=lambda item: (item.shot_id, item.first_frame, item.track_id))
    by_shot: dict[int, list[Tracklet]] = {}
    for tracklet in ordered:
        by_shot.setdefault(tracklet.shot_id, []).append(tracklet)
    galleries: list[_EntityGallery] = []
    next_id = 1
    limit = max(1, int(max_gallery))
    for shot_id in sorted(by_shot):
        group = by_shot[shot_id]
        claimed: set[int] = set()
        if link_across_shots and galleries:
            pairs: list[tuple[float, int, int]] = []
            for index, tracklet in enumerate(group):
                if motion_group(tracklet.class_name) != "person" or tracklet.class_name not in PERSON_CLASSES:
                    continue
                current = _mean_feature(tracklet.features)
                if current is None:
                    continue
                for entity_index, gallery in enumerate(galleries):
                    if gallery.mean is None:
                        continue
                    if not _classes_compatible(gallery.class_name, tracklet.class_name):
                        continue
                    if not _teams_compatible(gallery.team_id, tracklet.team_id, use_team=use_team):
                        continue
                    score = _cosine(current, gallery.mean)
                    if score >= similarity_thresh:
                        pairs.append((score, index, entity_index))
            pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
            used_galleries: set[int] = set()
            for _score, index, entity_index in pairs:
                if index in claimed or entity_index in used_galleries:
                    continue
                tracklet = group[index]
                gallery = galleries[entity_index]
                tracklet.entity_id = gallery.entity_id
                gallery.add(tracklet, limit)
                claimed.add(index)
                used_galleries.add(entity_index)
        for index, tracklet in enumerate(group):
            if index in claimed:
                continue
            tracklet.entity_id = next_id
            next_id += 1
            if (
                link_across_shots
                and motion_group(tracklet.class_name) == "person"
                and tracklet.features
            ):
                galleries.append(_EntityGallery(tracklet, limit))
