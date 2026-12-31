"""Role labels that keep goalkeepers and take referees out of player stats."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from football_ai.config import RunConfig
from football_ai.io import jsonl_writer, prepare_run_dir, read_jsonl
from football_ai.roles.assign import RoleObservation, assign_roles
from football_ai.roles.stage import RoleStage
from football_ai.schemas import DetectionBox, FrameDetections

_TEAM_A = np.array([1.0, 0.0, 0.0])
_TEAM_B = np.array([0.0, 1.0, 0.0])
_ODD = np.array([0.0, 0.0, 1.0])
_DEFAULTS = {
    "team_similarity_thresh": 0.62,
    "min_feature_boxes": 8,
    "end_zone_fraction": 0.18,
    "link_iou": 0.30,
}


def _box(x: float, y: float) -> tuple[float, float, float, float]:
    return (x, y, x + 24.0, y + 48.0)


def _observation(
    frame_idx: int,
    box_index: int,
    bbox: tuple[float, float, float, float],
    feature: np.ndarray,
    class_name: str = "player",
) -> RoleObservation:
    return RoleObservation(
        frame_idx=frame_idx,
        box_index=box_index,
        class_name=class_name,
        bbox_xyxy=bbox,
        feature=feature,
    )


def _formation(frame_idx: int = 0) -> list[RoleObservation]:
    items: list[RoleObservation] = []
    index = 0
    for x in (120.0, 180.0, 240.0, 300.0):
        items.append(_observation(frame_idx, index, _box(x, 140.0), _TEAM_A))
        index += 1
    for x in (150.0, 210.0, 270.0, 330.0):
        items.append(_observation(frame_idx, index, _box(x, 190.0), _TEAM_B))
        index += 1
    items.append(_observation(frame_idx, index, _box(40.0, 160.0), _ODD))
    index += 1
    items.append(_observation(frame_idx, index, _box(220.0, 165.0), _ODD))
    index += 1
    items.append(_observation(frame_idx, index, _box(220.0, 20.0), _ODD))
    return items


def test_odd_shirts_become_goalkeeper_referee_and_staff():
    changed = assign_roles(_formation(), **_DEFAULTS)
    assert changed[(0, 8)] == "goalkeeper"
    assert changed[(0, 9)] == "referee"
    assert changed[(0, 10)] == "staff"
    assert (0, 0) not in changed
    assert (0, 4) not in changed


def test_model_goalkeeper_and_referee_labels_stay():
    items = _formation()
    items[8] = _observation(0, 8, items[8].bbox_xyxy, _ODD, class_name="goalkeeper")
    items[9] = _observation(0, 9, items[9].bbox_xyxy, _ODD, class_name="referee")
    changed = assign_roles(items, **_DEFAULTS)
    assert (0, 8) not in changed
    assert (0, 9) not in changed
    assert changed[(0, 10)] == "staff"


def test_inseparable_team_colors_leave_labels_unchanged():
    items = [
        _observation(0, index, _box(80.0 + 30.0 * index, 140.0), _TEAM_A)
        for index in range(8)
    ]
    items.append(_observation(0, 8, _box(40.0, 160.0), _ODD))
    assert assign_roles(items, **_DEFAULTS) == {}


def test_linked_boxes_prefer_goalkeeper_on_a_tie():
    first = _formation(0)
    second = _formation(1)
    # Shift the outfield pack on the second frame so the same odd shirt sits
    # near an end. The two frames disagree, and the tie keeps the goalkeeper.
    for index, item in enumerate(second[:8]):
        x1, y1, x2, y2 = item.bbox_xyxy
        second[index] = _observation(1, index, (x1 + 140.0, y1, x2 + 140.0, y2), item.feature)
    changed = assign_roles(first + second, **_DEFAULTS)
    assert changed[(0, 9)] == "goalkeeper"
    assert changed[(1, 9)] == "goalkeeper"


@dataclass
class _Frame:
    index: int
    image: np.ndarray


@dataclass
class _Paths:
    detections: Path


@dataclass
class _Context:
    config: RunConfig
    paths: _Paths


def _paint(image: np.ndarray, bbox: tuple[float, float, float, float], bgr: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = (int(value) for value in bbox)
    image[y1:y2, x1:x2] = bgr


def test_role_stage_rewrites_player_boxes(tmp_path: Path):
    image = np.zeros((280, 420, 3), dtype=np.uint8)
    image[:] = (40, 140, 40)
    boxes: list[DetectionBox] = []
    colors = {
        "team_a": (30, 30, 200),
        "team_b": (200, 40, 30),
        "odd": (20, 220, 220),
    }
    items = _formation()
    palette = ["team_a"] * 4 + ["team_b"] * 4 + ["odd"] * 3
    for item, name in zip(items, palette, strict=True):
        _paint(image, item.bbox_xyxy, colors[name])
        boxes.append(
            DetectionBox(
                bbox_xyxy=item.bbox_xyxy,
                confidence=0.9,
                class_id=0,
                class_name="player",
            )
        )
    paths = prepare_run_dir(tmp_path / "run")
    with jsonl_writer(paths.detections) as write:
        write(FrameDetections(frame_idx=0, timestamp_sec=0.0, detections=tuple(boxes)).to_dict())

    def frames(_context, indexes):
        del indexes
        yield _Frame(index=0, image=image)

    outcome = RoleStage(frame_source_factory=frames).run(
        _Context(config=RunConfig(), paths=_Paths(detections=paths.detections))
    )
    assert outcome.metrics is not None
    assert outcome.metrics["relabeled"] == 3
    assert outcome.metrics["goalkeepers"] == 1
    assert outcome.metrics["referees"] == 1
    assert outcome.metrics["staff"] == 1
    written = read_jsonl(paths.detections)[0]["detections"]
    labels = [box["class_name"] for box in written]
    assert labels[8] == "goalkeeper"
    assert labels[9] == "referee"
    assert labels[10] == "staff"
    assert labels[:8] == ["player"] * 8


def test_role_stage_keeps_detector_labels_when_frames_are_missing(tmp_path: Path):
    paths = prepare_run_dir(tmp_path / "run")
    box = DetectionBox(bbox_xyxy=(10.0, 10.0, 40.0, 80.0), confidence=0.8, class_id=0, class_name="player")
    with jsonl_writer(paths.detections) as write:
        write(FrameDetections(frame_idx=0, timestamp_sec=0.0, detections=(box,)).to_dict())

    def frames(_context, indexes):
        del _context, indexes
        raise OSError("video unreadable")

    outcome = RoleStage(frame_source_factory=frames).run(
        _Context(config=RunConfig(), paths=_Paths(detections=paths.detections))
    )
    assert outcome.metrics is not None
    assert outcome.metrics["unchanged"] is True
    assert read_jsonl(paths.detections)[0]["detections"][0]["class_name"] == "player"
