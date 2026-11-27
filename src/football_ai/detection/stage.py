"""Detect stage: stream frames, run a detector, write ``detections.jsonl``."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from football_ai.config import RunConfig
from football_ai.detection.annotate import ANNOTATED_VIDEO_NAME, Cv2AnnotatedWriter
from football_ai.detection.frames import Cv2FrameReader
from football_ai.detection.types import MappedDetection, VideoFrame, iter_batches
from football_ai.detection.ultralytics_backend import UltralyticsDetector
from football_ai.errors import DetectionError
from football_ai.io import jsonl_writer
from football_ai.pipeline import StageOutcome
from football_ai.schemas import STATUS_SUCCEEDED, DetectionBox, FrameDetections

DetectorFactory = Callable[[RunConfig], Any]
FrameSourceFactory = Callable[[Any], Iterable[VideoFrame]]
WriterFactory = Callable[[Any], Any]


class DetectStage:
    """Player and ball detection for one analysis window.

    Frames are read and scored in batches of ``detection.batch_size``. Each
    processed frame becomes one ``detections.jsonl`` line. When
    ``save_annotated_video`` is true, an ``annotated_detections.mp4`` preview
    is written beside the other run files. Tracking, OCR, calibration, and
    metrics are not part of this stage.
    """

    name = "detect"

    def __init__(
        self,
        *,
        detector_factory: DetectorFactory | None = None,
        frame_source_factory: FrameSourceFactory | None = None,
        annotated_writer_factory: WriterFactory | None = None,
    ) -> None:
        self._detector_factory = detector_factory or build_detector
        self._frame_source_factory = frame_source_factory or build_frame_source
        self._annotated_writer_factory = annotated_writer_factory or build_annotated_writer

    def is_enabled(self, config: RunConfig) -> bool:
        return config.stages.is_enabled(self.name)

    def run(self, context: Any) -> StageOutcome:
        config = context.config
        detector = self._detector_factory(config)
        prepare = getattr(detector, "prepare", None)
        if callable(prepare):
            prepare()

        source = self._frame_source_factory(context)
        writer = None
        if config.detection.save_annotated_video:
            writer = self._annotated_writer_factory(context)

        counts: dict[str, int] = {}
        total = 0
        processed = 0
        iterator = iter(source)
        try:
            with jsonl_writer(context.paths.detections) as write:
                for batch in iter_batches(iterator, config.detection.batch_size):
                    detected = detector.detect_batch(batch)
                    if len(detected) != len(batch):
                        raise DetectionError(
                            f"Detector returned {len(detected)} results for a batch of {len(batch)} frames."
                        )
                    for frame, frame_detections in zip(batch, detected, strict=True):
                        boxes = tuple(_as_box(item) for item in frame_detections)
                        record = FrameDetections(
                            frame_idx=frame.index,
                            timestamp_sec=frame.timestamp_sec,
                            detections=boxes,
                        )
                        write(record.to_dict())
                        processed += 1
                        total += len(boxes)
                        for box in boxes:
                            counts[box.class_name] = counts.get(box.class_name, 0) + 1
                        if writer is not None:
                            writer.write(frame, frame_detections)
        finally:
            close_iterator = getattr(iterator, "close", None)
            if callable(close_iterator):
                close_iterator()
            if writer is not None:
                writer.close()

        metrics = {
            "frames_processed": processed,
            "total_detections": total,
            "detections_by_class": dict(sorted(counts.items())),
            "device_used": getattr(detector, "device_used", "unknown"),
            "fp16_used": bool(getattr(detector, "fp16_used", False)),
            "model": getattr(detector, "model_name", config.detection.model),
            "annotated_video": ANNOTATED_VIDEO_NAME if config.detection.save_annotated_video else None,
        }
        message = (
            "Detection completed: "
            f"{processed} frames, {total} detections, "
            f"device {metrics['device_used']}, fp16 {metrics['fp16_used']}, "
            f"model {metrics['model']}."
        )
        if config.detection.save_annotated_video:
            message += f" Annotated preview: {ANNOTATED_VIDEO_NAME}."
        return StageOutcome(status=STATUS_SUCCEEDED, message=message, metrics=metrics)


def build_detector(config: RunConfig) -> UltralyticsDetector:
    """Construct the configured backend. Only ``ultralytics`` is implemented."""

    backend = config.detection.backend
    if backend != "ultralytics":
        raise DetectionError(
            f"Unsupported detection backend {backend!r}. "
            "This phase implements the 'ultralytics' backend. "
            "The Detector protocol is the extension point for another backend."
        )
    return UltralyticsDetector(config)


def build_frame_source(context: Any) -> Cv2FrameReader:
    """Open the probed video for the manifest's effective analysis window."""

    window = context.window
    return Cv2FrameReader(
        context.metadata,
        start_sec=window.effective_start_sec,
        duration_sec=window.effective_duration_sec,
        frame_stride=context.config.detection.frame_stride,
        max_frames=context.config.detection.max_frames,
    )


def build_annotated_writer(context: Any) -> Cv2AnnotatedWriter:
    """Create the preview writer inside the run directory."""

    stride = context.config.detection.frame_stride
    fps = context.metadata.fps / stride if stride else context.metadata.fps
    path = context.paths.root / ANNOTATED_VIDEO_NAME
    return Cv2AnnotatedWriter(
        path,
        fps=fps,
        width=context.metadata.width,
        height=context.metadata.height,
    )


def _as_box(item: MappedDetection | DetectionBox) -> DetectionBox:
    if isinstance(item, DetectionBox):
        return item
    return DetectionBox(
        bbox_xyxy=item.bbox_xyxy,
        confidence=item.confidence,
        class_id=item.class_id,
        class_name=item.class_name,
    )
