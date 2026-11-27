"""Track stage: read ``detections.jsonl``, write ``tracks.jsonl``.

Frames are opened only when shot-cut detection, appearance features, or the
annotated preview needs them. The reader is the same Windows-safe OpenCV
opener used by detection, so a non-ASCII path is handled there. If frames
cannot be read and the preview was not requested, the stage still tracks from
the detection file: no shot cuts are invented, and each track keeps its own
``entity_id``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any

from football_ai.config import RunConfig
from football_ai.errors import DetectionError, TrackingError
from football_ai.io import jsonl_writer, read_jsonl
from football_ai.pipeline import StageOutcome
from football_ai.schemas import STATUS_SUCCEEDED, DetectionBox, FrameDetections, FrameTracks, TrackBox
from football_ai.tracking.annotate import ANNOTATED_TRACKS_NAME
from football_ai.tracking.bytetrack import ByteTracker, TrackDetection, motion_group
from football_ai.tracking.reid import (
    AppearanceExtractor,
    ColorHistogramExtractor,
    Tracklet,
    assign_team_ids,
    link_entities,
)
from football_ai.tracking.shot_cut import ShotCutDetector

FrameSourceFactory = Callable[[Any, Sequence[int]], Iterable[Any]]
WriterFactory = Callable[[Any], Any]
ExtractorFactory = Callable[[], AppearanceExtractor]


class TrackStage:
    """Within-shot tracks, shot ids, and cross-shot entity ids.

    ``frame_source_factory`` and ``annotated_writer_factory`` exist so tests
    can pass frames and a recorder without OpenCV. The default factories use
    the detection video reader and ``annotated_tracks.mp4``.
    """

    name = "track"

    def __init__(
        self,
        *,
        frame_source_factory: FrameSourceFactory | None = None,
        annotated_writer_factory: WriterFactory | None = None,
        extractor: AppearanceExtractor | None = None,
    ) -> None:
        self._frame_source_factory = frame_source_factory
        self._annotated_writer_factory = annotated_writer_factory or build_annotated_writer
        self._extractor = extractor or ColorHistogramExtractor()

    def is_enabled(self, config: RunConfig) -> bool:
        return config.stages.is_enabled(self.name)

    def run(self, context: Any) -> StageOutcome:
        tracking = context.config.tracking
        records = load_detection_frames(context.paths.detections)
        wants_frames = (
            bool(records)
            and (
                tracking.shot_cut_enabled
                or tracking.reid_enabled
                or tracking.team_clustering_enabled
                or tracking.save_annotated_video
            )
        )
        degraded = False
        degrade_reason = ""
        source: Iterable[Any] | None = None
        if wants_frames:
            try:
                source = self._open_frames(context, [record.frame_idx for record in records])
            except (DetectionError, OSError) as exc:
                if tracking.save_annotated_video or self._frame_source_factory is not None:
                    raise TrackingError(
                        "Tracking could not read video frames. Shot-cut detection, "
                        "appearance features, and annotated_tracks.mp4 need those frames. "
                        f"{exc}"
                    ) from exc
                degraded = True
                degrade_reason = str(exc).strip()
                source = None

        tracker = ByteTracker(
            track_high_thresh=tracking.track_high_thresh,
            track_low_thresh=tracking.track_low_thresh,
            new_track_thresh=tracking.new_track_thresh,
            ball_new_track_thresh=tracking.ball_new_track_thresh,
            match_thresh=tracking.match_thresh,
            track_buffer=tracking.track_buffer,
        )
        cutter = ShotCutDetector(
            hist_thresh=tracking.shot_cut_hist_thresh,
            min_gap_frames=tracking.shot_cut_min_gap_frames,
        )
        tracklets: dict[int, Tracklet] = {}
        pending: list[tuple[FrameDetections, int, list[Any]]] = []
        shot_id = 0
        images_seen = 0
        extract_appearance = tracking.reid_enabled or tracking.team_clustering_enabled
        for record, image in _zip_frames(records, source):
            if image is not None:
                images_seen += 1
            if image is not None and tracking.shot_cut_enabled and cutter.observe(record.frame_idx, image):
                tracker.on_shot_cut()
                shot_id += 1
            detections = [
                TrackDetection(
                    class_name=box.class_name,
                    bbox_xyxy=box.bbox_xyxy,
                    confidence=box.confidence,
                )
                for box in record.detections
                if motion_group(box.class_name) is not None
            ]
            hits = tracker.update(record.frame_idx, detections)
            for hit in hits:
                tracklet = tracklets.get(hit.track_id)
                if tracklet is None:
                    tracklet = Tracklet(
                        track_id=hit.track_id,
                        shot_id=shot_id,
                        class_name=hit.class_name,
                        first_frame=record.frame_idx,
                    )
                    tracklets[hit.track_id] = tracklet
                tracklet.class_name = hit.class_name
                if image is not None and extract_appearance and motion_group(hit.class_name) == "person":
                    feature = self._extractor.extract(image, hit.bbox_xyxy)
                    tracklet.add_feature(feature, tracking.max_reid_gallery_per_track)
            pending.append((record, shot_id, hits))

        if tracking.save_annotated_video and records and images_seen == 0:
            detail = degrade_reason or "the frame source produced no images"
            raise TrackingError(
                "tracking.save_annotated_video is true, but no video frames were read "
                f"({detail}). annotated_tracks.mp4 was not written."
            )

        assign_team_ids(
            tuple(tracklets.values()),
            enabled=tracking.team_clustering_enabled and not degraded,
        )
        link_entities(
            tuple(tracklets.values()),
            similarity_thresh=tracking.reid_similarity_thresh,
            use_team=tracking.team_clustering_enabled and not degraded,
            max_gallery=tracking.max_reid_gallery_per_track,
            link_across_shots=tracking.reid_enabled and not degraded,
        )

        written: list[FrameTracks] = []
        with jsonl_writer(context.paths.tracks) as write:
            for record, frame_shot, hits in pending:
                boxes = tuple(
                    TrackBox(
                        track_id=hit.track_id,
                        entity_id=int(tracklets[hit.track_id].entity_id or 0),
                        class_name=hit.class_name,
                        team_id=tracklets[hit.track_id].team_id,
                        bbox_xyxy=hit.bbox_xyxy,
                        confidence=hit.confidence,
                    )
                    for hit in sorted(hits, key=lambda item: item.track_id)
                )
                frame_tracks = FrameTracks(
                    frame_idx=record.frame_idx,
                    timestamp_sec=record.timestamp_sec,
                    shot_id=frame_shot,
                    tracks=boxes,
                )
                write(frame_tracks.to_dict())
                written.append(frame_tracks)

        annotated_name: str | None = None
        if tracking.save_annotated_video and written and images_seen:
            self._write_preview(context, written)
            annotated_name = ANNOTATED_TRACKS_NAME

        total_tracks = sum(len(frame.tracks) for frame in written)
        entity_ids = {box.entity_id for frame in written for box in frame.tracks}
        metrics = {
            "frames_processed": len(written),
            "total_tracks": total_tracks,
            "unique_track_ids": len(tracklets),
            "unique_entity_ids": len(entity_ids),
            "shot_cuts_detected": cutter.cuts if tracking.shot_cut_enabled and not degraded else 0,
            "annotated_video": annotated_name,
        }
        message = (
            "Tracking completed: "
            f"{metrics['frames_processed']} frames, {metrics['total_tracks']} tracks, "
            f"{metrics['unique_track_ids']} track ids, {metrics['unique_entity_ids']} entities, "
            f"{metrics['shot_cuts_detected']} shot cuts."
        )
        if degraded:
            message += (
                " Video frames were not available, so shot-cut detection and appearance "
                "Re-ID were skipped and each track kept its own entity id."
            )
        elif annotated_name is not None:
            message += f" Annotated preview: {annotated_name}."
        return StageOutcome(status=STATUS_SUCCEEDED, message=message, metrics=metrics)

    def _open_frames(self, context: Any, frame_indexes: Sequence[int]) -> Iterable[Any]:
        factory = self._frame_source_factory or build_frame_source
        return factory(context, frame_indexes)

    def _write_preview(self, context: Any, frames: Sequence[FrameTracks]) -> None:
        by_index = {frame.frame_idx: frame for frame in frames}
        writer = self._annotated_writer_factory(context)
        source = self._open_frames(context, [frame.frame_idx for frame in frames])
        iterator = iter(source)
        try:
            for video_frame in iterator:
                row = by_index.get(video_frame.index)
                if row is None:
                    continue
                writer.write(video_frame, row.tracks, row.shot_id)
        finally:
            _close_iterator(iterator)
            close = getattr(writer, "close", None)
            if callable(close):
                close()


def build_frame_source(context: Any, frame_indexes: Sequence[int]) -> Iterable[Any]:
    """Open the probed video and yield the detection frames, in index order."""

    from football_ai.detection.frames import iter_planned_frames, open_video_capture
    from football_ai.detection.types import VideoFrame
    from football_ai.video.frames import FrameRef

    indexes = [int(index) for index in frame_indexes]
    if not indexes:
        return ()
    metadata = context.metadata
    plan = [FrameRef(index=index, timestamp_sec=index / metadata.fps) for index in indexes]
    capture = open_video_capture(metadata.path)

    def generate() -> Iterator[VideoFrame]:
        try:
            for ref, image in iter_planned_frames(capture, plan):
                yield VideoFrame(index=ref.index, timestamp_sec=ref.timestamp_sec, image=image)
        finally:
            release = getattr(capture, "release", None)
            if callable(release):
                release()

    return generate()


def build_annotated_writer(context: Any) -> Any:
    """Create the track preview writer inside the run directory."""

    from football_ai.tracking.annotate import Cv2TrackWriter

    stride = context.config.detection.frame_stride
    fps = context.metadata.fps / stride if stride else context.metadata.fps
    path = context.paths.root / ANNOTATED_TRACKS_NAME
    return Cv2TrackWriter(
        path,
        fps=fps,
        width=context.metadata.width,
        height=context.metadata.height,
    )


def load_detection_frames(path: Any) -> list[FrameDetections]:
    """Read ``detections.jsonl`` into validated per-frame records."""

    try:
        rows = read_jsonl(path)
    except OSError as exc:
        raise TrackingError(f"Could not read detections from {path}. ({exc})") from exc
    except ValueError as exc:
        raise TrackingError(str(exc)) from exc
    frames: list[FrameDetections] = []
    for number, row in enumerate(rows, start=1):
        try:
            frames.append(_frame_from_row(row))
        except (KeyError, TypeError, ValueError) as exc:
            raise TrackingError(
                f"detections.jsonl line {number} is not a detection frame ({exc})."
            ) from exc
    frames.sort(key=lambda frame: (frame.frame_idx, frame.timestamp_sec))
    return frames


def _frame_from_row(row: Any) -> FrameDetections:
    if not isinstance(row, dict):
        raise TypeError("each line must be an object")
    raw_boxes = row["detections"]
    if not isinstance(raw_boxes, list):
        raise TypeError("detections must be a list")
    boxes: list[DetectionBox] = []
    for item in raw_boxes:
        if not isinstance(item, dict):
            raise TypeError("each detection must be an object")
        boxes.append(
            DetectionBox(
                bbox_xyxy=tuple(item["bbox_xyxy"]),
                confidence=item["confidence"],
                class_id=item["class_id"],
                class_name=item["class_name"],
            )
        )
    return FrameDetections(
        frame_idx=row["frame_idx"],
        timestamp_sec=row["timestamp_sec"],
        detections=tuple(boxes),
    )


def _zip_frames(
    records: Sequence[FrameDetections],
    source: Iterable[Any] | None,
) -> Iterator[tuple[FrameDetections, Any | None]]:
    if source is None:
        for record in records:
            yield record, None
        return
    iterator = iter(source)
    pending = next(iterator, None)
    try:
        for record in records:
            while pending is not None and pending.index < record.frame_idx:
                pending = next(iterator, None)
            image = None
            if pending is not None and pending.index == record.frame_idx:
                image = pending.image
                pending = next(iterator, None)
            yield record, image
    finally:
        _close_iterator(iterator)


def _close_iterator(iterator: Any) -> None:
    close = getattr(iterator, "close", None)
    if callable(close):
        close()
