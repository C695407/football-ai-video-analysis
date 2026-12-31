"""Role stage: relabel detector people before tracking."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from football_ai.config import RunConfig
from football_ai.io import jsonl_writer
from football_ai.pipeline import StageOutcome
from football_ai.roles.assign import RoleObservation, assign_roles
from football_ai.schemas import STATUS_SUCCEEDED, DetectionBox, FrameDetections
from football_ai.tracking.reid import ColorHistogramExtractor
from football_ai.tracking.stage import load_detection_frames

FrameSourceFactory = Callable[[Any, list[int]], Iterable[Any]]


class RoleStage:
    """Assign goalkeeper, referee, and staff labels on ``detections.jsonl``.

    The detector file is rewritten in place after the original boxes are read.
    Tracking then sees the role labels. If frames cannot be read, the detector
    labels stay unchanged.
    """

    name = "roles"

    def __init__(
        self,
        *,
        frame_source_factory: FrameSourceFactory | None = None,
        extractor: ColorHistogramExtractor | None = None,
    ) -> None:
        self._frame_source_factory = frame_source_factory
        self._extractor = extractor or ColorHistogramExtractor()

    def is_enabled(self, config: RunConfig) -> bool:
        return config.stages.is_enabled(self.name)

    def run(self, context: Any) -> StageOutcome:
        records = load_detection_frames(context.paths.detections)
        if not records:
            return StageOutcome(
                STATUS_SUCCEEDED,
                "No detections to relabel.",
                {"frames_processed": 0, "relabeled": 0, "goalkeepers": 0, "referees": 0, "staff": 0},
            )
        images = self._read_images(context, [record.frame_idx for record in records])
        if images is None:
            return StageOutcome(
                STATUS_SUCCEEDED,
                "Role labels were left unchanged because frames could not be read.",
                {"frames_processed": 0, "relabeled": 0, "unchanged": True},
            )

        observations: list[RoleObservation] = []
        for record in records:
            image = images.get(record.frame_idx)
            for index, box in enumerate(record.detections):
                feature = None
                if image is not None and box.class_name == "player":
                    feature = self._extractor.extract(image, box.bbox_xyxy)
                observations.append(
                    RoleObservation(
                        frame_idx=record.frame_idx,
                        box_index=index,
                        class_name=box.class_name,
                        bbox_xyxy=box.bbox_xyxy,
                        feature=feature,
                    )
                )
        roles = context.config.roles
        changed = assign_roles(
            observations,
            team_similarity_thresh=roles.team_similarity_thresh,
            min_feature_boxes=roles.min_feature_boxes,
            end_zone_fraction=roles.end_zone_fraction,
            link_iou=roles.link_iou,
        )
        rewritten: list[FrameDetections] = []
        counts = {"goalkeeper": 0, "referee": 0, "staff": 0}
        for record in records:
            boxes: list[DetectionBox] = []
            for index, box in enumerate(record.detections):
                label = changed.get((record.frame_idx, index), box.class_name)
                if label in counts and label != box.class_name:
                    counts[label] += 1
                boxes.append(
                    DetectionBox(
                        bbox_xyxy=box.bbox_xyxy,
                        confidence=box.confidence,
                        class_id=box.class_id,
                        class_name=label,
                    )
                )
            rewritten.append(
                FrameDetections(
                    frame_idx=record.frame_idx,
                    timestamp_sec=record.timestamp_sec,
                    detections=tuple(boxes),
                )
            )
        with jsonl_writer(context.paths.detections) as write:
            for record in rewritten:
                write(record.to_dict())
        return StageOutcome(
            STATUS_SUCCEEDED,
            "Role labels written.",
            {
                "frames_processed": len(rewritten),
                "relabeled": len(changed),
                "goalkeepers": counts["goalkeeper"],
                "referees": counts["referee"],
                "staff": counts["staff"],
            },
        )

    def _read_images(self, context: Any, frame_indexes: list[int]) -> dict[int, Any] | None:
        factory = self._frame_source_factory
        if factory is None:
            from football_ai.tracking.stage import build_frame_source

            factory = build_frame_source
        try:
            source = factory(context, frame_indexes)
            images: dict[int, Any] = {}
            for frame in source:
                images[int(frame.index)] = frame.image
        except Exception:
            return None
        if not images:
            return None
        return images
