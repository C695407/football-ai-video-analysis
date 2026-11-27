"""Within-shot multi-object tracker.

The association order follows the ByteTrack idea: match high-confidence boxes
first, then let low-confidence boxes recover tracks the first pass missed, and
keep an unmatched track for ``track_buffer`` frames so a short occlusion does
not start a new id. Motion is constant velocity in image pixels.

Player, goalkeeper, and referee share one pool. The ball uses a second pool,
so a player id is never handed to the ball. This file is an original
implementation of that method. It does not vendor ByteTrack or any other
tracker.
"""

from __future__ import annotations

from dataclasses import dataclass

PERSON_CLASSES = frozenset({"player", "goalkeeper", "referee"})
BALL_CLASSES = frozenset({"ball"})


def motion_group(class_name: str) -> str | None:
    """Return ``person``, ``ball``, or ``None`` when the class is not tracked."""

    if class_name in PERSON_CLASSES:
        return "person"
    if class_name in BALL_CLASSES:
        return "ball"
    return None


@dataclass(frozen=True)
class TrackDetection:
    """One detector box the tracker may associate. Coordinates are pixels."""

    class_name: str
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float


@dataclass(frozen=True)
class TrackHit:
    """A track that was updated on this frame. The box is the matched detection."""

    track_id: int
    class_name: str
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float


def iou(left: tuple[float, float, float, float], right: tuple[float, float, float, float]) -> float:
    """Intersection over union of two ``xyxy`` boxes. Non-overlapping boxes are 0."""

    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    width = x2 - x1
    height = y2 - y1
    if width <= 0.0 or height <= 0.0:
        return 0.0
    intersection = width * height
    area_left = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    area_right = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = area_left + area_right - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union


def _greedy_match(
    track_boxes: list[tuple[float, float, float, float]],
    det_boxes: list[tuple[float, float, float, float]],
    min_iou: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Match by descending IoU. Each track and each detection is used at most once."""

    pairs: list[tuple[float, int, int]] = []
    for track_index, track_box in enumerate(track_boxes):
        for det_index, det_box in enumerate(det_boxes):
            score = iou(track_box, det_box)
            if score >= min_iou:
                pairs.append((score, track_index, det_index))
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_tracks: set[int] = set()
    used_dets: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _score, track_index, det_index in pairs:
        if track_index in used_tracks or det_index in used_dets:
            continue
        used_tracks.add(track_index)
        used_dets.add(det_index)
        matches.append((track_index, det_index))
    unmatched_tracks = [index for index in range(len(track_boxes)) if index not in used_tracks]
    unmatched_dets = [index for index in range(len(det_boxes)) if index not in used_dets]
    return matches, unmatched_tracks, unmatched_dets


class _MotionTrack:
    """One id with a constant-velocity pixel state."""

    def __init__(
        self,
        track_id: int,
        group: str,
        frame_idx: int,
        detection: TrackDetection,
    ) -> None:
        x1, y1, x2, y2 = detection.bbox_xyxy
        self.track_id = track_id
        self.group = group
        self.class_name = detection.class_name
        self.confidence = float(detection.confidence)
        self.cx = (x1 + x2) / 2.0
        self.cy = (y1 + y2) / 2.0
        self.w = x2 - x1
        self.h = y2 - y1
        self.vx = 0.0
        self.vy = 0.0
        self.bbox = tuple(float(value) for value in detection.bbox_xyxy)
        self.last_frame = frame_idx
        self.hits = 1

    def predict_box(self, frame_idx: int) -> tuple[float, float, float, float]:
        dt = frame_idx - self.last_frame
        if dt < 0:
            dt = 0
        cx = self.cx + self.vx * dt
        cy = self.cy + self.vy * dt
        return (cx - self.w / 2.0, cy - self.h / 2.0, cx + self.w / 2.0, cy + self.h / 2.0)

    def update(self, frame_idx: int, detection: TrackDetection) -> None:
        x1, y1, x2, y2 = detection.bbox_xyxy
        ncx = (x1 + x2) / 2.0
        ncy = (y1 + y2) / 2.0
        dt = frame_idx - self.last_frame
        if dt <= 0:
            dt = 1
        inst_vx = (ncx - self.cx) / dt
        inst_vy = (ncy - self.cy) / dt
        self.vx = 0.75 * inst_vx + 0.25 * self.vx
        self.vy = 0.75 * inst_vy + 0.25 * self.vy
        self.cx = ncx
        self.cy = ncy
        self.w = x2 - x1
        self.h = y2 - y1
        self.bbox = tuple(float(value) for value in detection.bbox_xyxy)
        self.last_frame = frame_idx
        self.class_name = detection.class_name
        self.confidence = float(detection.confidence)
        self.hits += 1

    def as_hit(self) -> TrackHit:
        return TrackHit(
            track_id=self.track_id,
            class_name=self.class_name,
            bbox_xyxy=self.bbox,
            confidence=self.confidence,
        )


class ByteTracker:
    """Associate detections inside one camera shot.

    ``on_shot_cut`` drops every live and lost track. The next ``update`` cannot
    continue an id by pixel IoU across a camera change. Ids are not reused.
    """

    def __init__(
        self,
        *,
        track_high_thresh: float = 0.5,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.55,
        ball_new_track_thresh: float = 0.25,
        match_thresh: float = 0.3,
        track_buffer: int = 30,
    ) -> None:
        self.track_high_thresh = float(track_high_thresh)
        self.track_low_thresh = float(track_low_thresh)
        self.new_track_thresh = float(new_track_thresh)
        # Ball boxes on a broadcast are often below the player spawn threshold.
        # They use this lower bar so a ball near 0.3 still starts a track.
        self.ball_new_track_thresh = float(ball_new_track_thresh)
        self.match_thresh = float(match_thresh)
        self.track_buffer = int(track_buffer)
        self._tracks: list[_MotionTrack] = []
        self._next_id = 1

    def on_shot_cut(self) -> None:
        """Forget spatial state. Cross-shot identity is handled outside this class."""

        self._tracks.clear()

    def update(self, frame_idx: int, detections: list[TrackDetection]) -> list[TrackHit]:
        """Match ``detections`` at ``frame_idx`` and return the tracks seen this frame."""

        self._tracks = [
            track
            for track in self._tracks
            if frame_idx - track.last_frame <= self.track_buffer
        ]
        grouped: dict[str, list[TrackDetection]] = {"person": [], "ball": []}
        for detection in detections:
            group = motion_group(detection.class_name)
            if group is None:
                continue
            if detection.confidence < self.track_low_thresh:
                continue
            grouped[group].append(detection)
        hits: list[TrackHit] = []
        for group, group_dets in grouped.items():
            hits.extend(self._update_group(frame_idx, group, group_dets))
        self._tracks = [
            track
            for track in self._tracks
            if frame_idx - track.last_frame <= self.track_buffer
        ]
        hits.sort(key=lambda hit: hit.track_id)
        return hits

    def _update_group(
        self,
        frame_idx: int,
        group: str,
        detections: list[TrackDetection],
    ) -> list[TrackHit]:
        pool = [track for track in self._tracks if track.group == group]
        # Players spawn only from the high-confidence pass. The ball uses a
        # lower spawn bar so a broadcast box around 0.3 is not discarded, but
        # it still matches high boxes before low ones.
        spawn_thresh = self.ball_new_track_thresh if group == "ball" else self.new_track_thresh
        high = [det for det in detections if det.confidence >= self.track_high_thresh]
        low = [
            det
            for det in detections
            if self.track_low_thresh <= det.confidence < self.track_high_thresh
        ]
        predicted = [track.predict_box(frame_idx) for track in pool]
        matches, unmatched_tracks, unmatched_high = _greedy_match(
            predicted,
            [det.bbox_xyxy for det in high],
            self.match_thresh,
        )
        for track_index, det_index in matches:
            pool[track_index].update(frame_idx, high[det_index])

        remaining = [pool[index] for index in unmatched_tracks]
        remaining_boxes = [predicted[index] for index in unmatched_tracks]
        low_matches, _still_open, unused_low = _greedy_match(
            remaining_boxes,
            [det.bbox_xyxy for det in low],
            self.match_thresh,
        )
        for track_index, det_index in low_matches:
            remaining[track_index].update(frame_idx, low[det_index])

        spawned: list[_MotionTrack] = []

        def spawn_from(detection: TrackDetection) -> None:
            if detection.confidence < spawn_thresh:
                return
            track = _MotionTrack(self._next_id, group, frame_idx, detection)
            self._next_id += 1
            spawned.append(track)

        for det_index in unmatched_high:
            spawn_from(high[det_index])
        if group == "ball":
            for det_index in unused_low:
                spawn_from(low[det_index])
        self._tracks.extend(spawned)

        hits: list[TrackHit] = []
        for track in pool:
            if track.last_frame == frame_idx:
                hits.append(track.as_hit())
        hits.extend(track.as_hit() for track in spawned)
        return hits
