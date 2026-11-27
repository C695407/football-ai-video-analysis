"""Jersey OCR stage: read ``tracks.jsonl``, write identities, enrich tracks.

Frames are opened only when a player or goalkeeper crop is needed, or when
the annotated preview was requested. The reader is the same Windows-safe
opener used by detection and tracking. If frames cannot be read and the
preview was not requested, the stage still writes identities: every player
keeps ``player_key`` ``E<entity_id>`` and ``jersey_number`` stays null. A
number is never invented to fill that gap.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from football_ai.config import JerseyOCRConfig, RunConfig
from football_ai.errors import DetectionError, JerseyOCRError
from football_ai.io import jsonl_writer, read_jsonl, write_identities
from football_ai.jersey.annotate import ANNOTATED_IDENTITIES_NAME
from football_ai.jersey.crops import (
    JERSEY_CLASSES,
    CropRequest,
    CropSettings,
    select_crops,
)
from football_ai.jersey.identity import (
    EntityObservation,
    associate_identities,
    cooccurrence_from_frames,
)
from football_ai.jersey.ocr import (
    JerseyOCRBackend,
    build_ocr_backend,
    normalize_read,
)
from football_ai.jersey.voting import NumberRead, VoteResult, filter_reads, weighted_vote
from football_ai.pipeline import StageOutcome
from football_ai.schemas import STATUS_SUCCEEDED, FrameTracks, TrackBox

FrameSourceFactory = Callable[[Any, Sequence[int]], Iterable[Any]]
WriterFactory = Callable[[Any], Any]


@dataclass(frozen=True)
class _LabeledTrack:
    """A track box plus the identity fields drawn on the preview."""

    track_id: int
    entity_id: int
    class_name: str
    team_id: int | None
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    jersey_number: int | None
    player_key: str | None


class JerseyOCRStage:
    """Vote jersey digits and attach a canonical ``player_key`` to each player.

    ``backend`` overrides ``jersey_ocr.backend`` so tests can pass a fake
    reader. ``frame_source_factory`` yields objects with ``index`` and
    ``image``, matching the detection reader. Frames are decoded once to pick
    torso crops. The annotated preview opens the reader a second time.
    """

    name = "jersey_ocr"

    def __init__(
        self,
        *,
        backend: JerseyOCRBackend | None = None,
        frame_source_factory: FrameSourceFactory | None = None,
        annotated_writer_factory: WriterFactory | None = None,
    ) -> None:
        self._backend = backend
        self._frame_source_factory = frame_source_factory
        self._annotated_writer_factory = annotated_writer_factory or build_annotated_writer

    def is_enabled(self, config: RunConfig) -> bool:
        return config.stages.is_enabled(self.name)

    def run(self, context: Any) -> StageOutcome:
        settings = context.config.jersey_ocr
        frames = load_track_frames(context.paths.tracks)
        requests = _crop_requests(frames)
        eligible = [request for request in requests if request.confidence >= settings.min_track_confidence]
        wants_frames = bool(frames) and (bool(eligible) or settings.save_annotated_video)
        crops: list[Any] = []
        saw_image = False
        degraded = False
        degrade_reason = ""
        if wants_frames:
            try:
                crops, saw_image = self._collect_crops(context, frames, requests, settings)
            except (DetectionError, OSError, JerseyOCRError) as exc:
                if settings.save_annotated_video or self._frame_source_factory is not None:
                    raise JerseyOCRError(
                        "Jersey OCR could not read video frames. Torso crops and "
                        "annotated_identities.mp4 need those frames. "
                        f"{exc}"
                    ) from exc
                degraded = True
                degrade_reason = str(exc).strip()
                crops = []
                saw_image = False

        if settings.save_annotated_video and frames and not saw_image:
            detail = degrade_reason or "the frame source produced no images"
            raise JerseyOCRError(
                "jersey_ocr.save_annotated_video is true, but no video frames were read "
                f"({detail}). annotated_identities.mp4 was not written."
            )
        backend = self._backend or build_ocr_backend(
            settings.backend,
            min_number=settings.min_number,
            max_number=settings.max_number,
        )
        reads_by_track: dict[int, list[NumberRead]] = defaultdict(list)
        reads_by_entity: dict[int, list[NumberRead]] = defaultdict(list)
        for crop in crops:
            number, confidence, _raw = normalize_read(backend.read(crop.image))
            if number is None:
                continue
            accepted = filter_reads(
                [NumberRead(number, confidence)],
                min_confidence=settings.min_ocr_confidence,
                min_number=settings.min_number,
                max_number=settings.max_number,
            )
            if not accepted:
                continue
            reads_by_track[crop.track_id].extend(accepted)
            reads_by_entity[crop.entity_id].extend(accepted)

        track_votes = {
            track_id: weighted_vote(
                reads,
                min_votes=settings.min_votes,
                min_vote_ratio=settings.min_vote_ratio,
            )
            for track_id, reads in reads_by_track.items()
        }
        observations = _entity_observations(requests, reads_by_entity, settings)
        conflicts = cooccurrence_from_frames(_frame_entities(frames))
        identities, merged = associate_identities(
            observations,
            merge_same_team_jersey=settings.merge_same_team_jersey,
            cooccurrence=conflicts,
        )
        key_by_entity = {
            entity_id: identity.player_key
            for identity in identities
            for entity_id in identity.entity_ids
        }
        number_by_entity = {
            entity_id: identity.jersey_number
            for identity in identities
            for entity_id in identity.entity_ids
        }
        labeled = _enrich_frames(frames, track_votes, key_by_entity, number_by_entity)
        _write_tracks(context.paths.tracks, labeled)
        write_identities(context.paths.identities, (identity.to_dict() for identity in identities))

        annotated_name: str | None = None
        if settings.save_annotated_video and labeled and saw_image:
            self._write_preview(context, labeled)
            annotated_name = ANNOTATED_IDENTITIES_NAME

        track_ids = {request.track_id for request in requests}
        with_jersey = {
            track.track_id
            for _frame, tracks in labeled
            for track in tracks
            if track.jersey_number is not None
        }
        backend_used = str(getattr(backend, "name", settings.backend))
        metrics = {
            "backend_used": backend_used,
            "tracks_evaluated": len(track_ids),
            "crops_evaluated": len(crops),
            "tracks_with_jersey": len(with_jersey),
            "unique_players": len(identities),
            "merged_entities_count": merged,
            "annotated_video": annotated_name,
        }
        message = (
            f"Jersey OCR completed with backend {backend_used}: "
            f"{metrics['tracks_evaluated']} tracks, {metrics['crops_evaluated']} crops, "
            f"{metrics['tracks_with_jersey']} tracks with a jersey number, "
            f"{metrics['unique_players']} players, {metrics['merged_entities_count']} entities merged."
        )
        if degraded:
            message += (
                " Video frames were not available, so no torso was read and every "
                "player kept an unrecognized jersey number."
            )
        elif annotated_name is not None:
            message += f" Annotated preview: {annotated_name}."
        return StageOutcome(status=STATUS_SUCCEEDED, message=message, metrics=metrics)

    def _open_frames(self, context: Any, frame_indexes: Sequence[int]) -> Iterable[Any]:
        factory = self._frame_source_factory or build_frame_source
        return factory(context, frame_indexes)

    def _collect_crops(
        self,
        context: Any,
        frames: Sequence[FrameTracks],
        requests: Sequence[CropRequest],
        settings: JerseyOCRConfig,
    ) -> tuple[list[Any], bool]:
        """Decode each needed frame once and keep the best torso per track.

        Full frames are not retained. Only the selected crop arrays stay in
        memory, capped at ``max_crops_per_track``.
        """

        by_frame: dict[int, list[CropRequest]] = defaultdict(list)
        for request in requests:
            by_frame[request.frame_idx].append(request)
        per_frame = _crop_settings(settings)
        per_frame = CropSettings(
            torso_y_start=per_frame.torso_y_start,
            torso_y_end=per_frame.torso_y_end,
            torso_x_margin=per_frame.torso_x_margin,
            min_crop_width=per_frame.min_crop_width,
            min_crop_height=per_frame.min_crop_height,
            min_track_confidence=per_frame.min_track_confidence,
            max_crops_per_track=max(per_frame.max_crops_per_track, 10**6),
            upscale_min_height=per_frame.upscale_min_height,
        )
        kept: dict[int, list[Any]] = defaultdict(list)
        saw_image = False
        source = self._open_frames(context, [frame.frame_idx for frame in frames])
        iterator = iter(source)
        try:
            for video_frame in iterator:
                index = getattr(video_frame, "index", None)
                if index is None:
                    continue
                saw_image = True
                frame_requests = by_frame.get(int(index))
                if not frame_requests:
                    continue
                found = select_crops(
                    frame_requests,
                    {int(index): video_frame.image},
                    per_frame,
                )
                for crop in found:
                    bucket = kept[crop.track_id]
                    bucket.append(crop)
                    if len(bucket) > settings.max_crops_per_track:
                        bucket.sort(key=lambda item: (-item.quality, item.frame_idx))
                        del bucket[settings.max_crops_per_track :]
        finally:
            close = getattr(iterator, "close", None)
            if callable(close):
                close()
        ordered: list[Any] = []
        for track_id in sorted(kept):
            ranked = sorted(kept[track_id], key=lambda item: (-item.quality, item.frame_idx))
            ordered.extend(ranked)
        return ordered, saw_image

    def _write_preview(
        self,
        context: Any,
        labeled: Sequence[tuple[FrameTracks, tuple[_LabeledTrack, ...]]],
    ) -> None:
        by_index = {frame.frame_idx: (frame, tracks) for frame, tracks in labeled}
        writer = self._annotated_writer_factory(context)
        source = self._open_frames(context, [frame.frame_idx for frame, _tracks in labeled])
        iterator = iter(source)
        try:
            for video_frame in iterator:
                row = by_index.get(getattr(video_frame, "index", None))
                if row is None:
                    continue
                frame, tracks = row
                writer.write(video_frame, tracks, frame.shot_id)
        finally:
            close = getattr(iterator, "close", None)
            if callable(close):
                close()
            close_writer = getattr(writer, "close", None)
            if callable(close_writer):
                close_writer()


def build_frame_source(context: Any, frame_indexes: Sequence[int]) -> Iterable[Any]:
    """Open the probed video with the shared Windows-safe reader."""

    from football_ai.tracking.stage import build_frame_source as open_tracked_frames

    return open_tracked_frames(context, frame_indexes)


def build_annotated_writer(context: Any) -> Any:
    """Create the identity preview writer inside the run directory."""

    from football_ai.jersey.annotate import Cv2IdentityWriter

    stride = context.config.detection.frame_stride
    fps = context.metadata.fps / stride if stride else context.metadata.fps
    path = context.paths.root / ANNOTATED_IDENTITIES_NAME
    return Cv2IdentityWriter(
        path,
        fps=fps,
        width=context.metadata.width,
        height=context.metadata.height,
    )


def load_track_frames(path: Any) -> list[FrameTracks]:
    """Read ``tracks.jsonl`` into validated per-frame records."""

    try:
        rows = read_jsonl(path)
    except OSError as exc:
        raise JerseyOCRError(f"Could not read tracks from {path}. ({exc})") from exc
    except ValueError as exc:
        raise JerseyOCRError(str(exc)) from exc
    frames: list[FrameTracks] = []
    for number, row in enumerate(rows, start=1):
        try:
            frames.append(_frame_from_row(row))
        except (KeyError, TypeError, ValueError) as exc:
            raise JerseyOCRError(
                f"tracks.jsonl line {number} is not a track frame ({exc})."
            ) from exc
    return frames


def _frame_from_row(row: Any) -> FrameTracks:
    if not isinstance(row, dict):
        raise TypeError("each line must be an object")
    raw_tracks = row["tracks"]
    if not isinstance(raw_tracks, list):
        raise TypeError("tracks must be a list")
    boxes: list[TrackBox] = []
    for item in raw_tracks:
        if not isinstance(item, dict):
            raise TypeError("each track must be an object")
        boxes.append(
            TrackBox(
                track_id=item["track_id"],
                entity_id=item["entity_id"],
                class_name=item["class_name"],
                team_id=item["team_id"],
                bbox_xyxy=tuple(item["bbox_xyxy"]),
                confidence=item["confidence"],
            )
        )
    return FrameTracks(
        frame_idx=row["frame_idx"],
        timestamp_sec=row["timestamp_sec"],
        shot_id=row["shot_id"],
        tracks=tuple(boxes),
    )


def _crop_settings(settings: JerseyOCRConfig) -> CropSettings:
    return CropSettings(
        torso_y_start=settings.torso_y_start,
        torso_y_end=settings.torso_y_end,
        torso_x_margin=settings.torso_x_margin,
        min_crop_width=settings.min_crop_width,
        min_crop_height=settings.min_crop_height,
        min_track_confidence=settings.min_track_confidence,
        max_crops_per_track=settings.max_crops_per_track,
        upscale_min_height=settings.upscale_min_height,
    )


def _crop_requests(frames: Sequence[FrameTracks]) -> list[CropRequest]:
    requests: list[CropRequest] = []
    for frame in frames:
        for track in frame.tracks:
            if track.class_name not in JERSEY_CLASSES:
                continue
            requests.append(
                CropRequest(
                    frame_idx=frame.frame_idx,
                    track_id=track.track_id,
                    entity_id=track.entity_id,
                    class_name=track.class_name,
                    team_id=track.team_id,
                    bbox_xyxy=track.bbox_xyxy,
                    confidence=track.confidence,
                )
            )
    return requests


def _frame_entities(frames: Sequence[FrameTracks]) -> list[list[int]]:
    groups: list[list[int]] = []
    for frame in frames:
        groups.append(
            [
                track.entity_id
                for track in frame.tracks
                if track.class_name in JERSEY_CLASSES
            ]
        )
    return groups


def _resolve_team(team_ids: Sequence[int | None]) -> int | None:
    known = {team_id for team_id in team_ids if team_id is not None}
    if len(known) != 1:
        return None
    return int(next(iter(known)))


def _entity_observations(
    requests: Sequence[CropRequest],
    reads_by_entity: dict[int, list[NumberRead]],
    settings: JerseyOCRConfig,
) -> list[EntityObservation]:
    frames: dict[int, set[int]] = defaultdict(set)
    tracks: dict[int, set[int]] = defaultdict(set)
    teams: dict[int, list[int | None]] = defaultdict(list)
    for request in requests:
        frames[request.entity_id].add(request.frame_idx)
        tracks[request.entity_id].add(request.track_id)
        teams[request.entity_id].append(request.team_id)
    observations: list[EntityObservation] = []
    for entity_id in sorted(frames):
        decision = weighted_vote(
            reads_by_entity.get(entity_id, ()),
            min_votes=settings.min_votes,
            min_vote_ratio=settings.min_vote_ratio,
        )
        observations.append(
            EntityObservation(
                entity_id=entity_id,
                team_id=_resolve_team(teams[entity_id]),
                frames=frozenset(frames[entity_id]),
                track_ids=frozenset(tracks[entity_id]),
                decision=decision,
            )
        )
    return observations


def _display_number(
    track_id: int,
    entity_id: int,
    track_votes: dict[int, VoteResult],
    number_by_entity: dict[int, int | None],
) -> int | None:
    """Prefer the entity's accepted number, then a track vote that passed alone.

    The entity vote is the canonical number. A track shows its own number only
    when the entity vote did not accept one, so a strong single-track reading
    is still visible and a contradicted entity stays blank on the identity.
    """

    entity_number = number_by_entity.get(entity_id)
    if entity_number is not None:
        return entity_number
    track_vote = track_votes.get(track_id)
    if track_vote is not None and track_vote.jersey_number is not None:
        return track_vote.jersey_number
    return None


def _enrich_frames(
    frames: Sequence[FrameTracks],
    track_votes: dict[int, VoteResult],
    key_by_entity: dict[int, str],
    number_by_entity: dict[int, int | None],
) -> list[tuple[FrameTracks, tuple[_LabeledTrack, ...]]]:
    labeled: list[tuple[FrameTracks, tuple[_LabeledTrack, ...]]] = []
    for frame in frames:
        tracks: list[_LabeledTrack] = []
        for track in frame.tracks:
            if track.class_name in JERSEY_CLASSES:
                jersey_number = _display_number(
                    track.track_id,
                    track.entity_id,
                    track_votes,
                    number_by_entity,
                )
                player_key = key_by_entity.get(track.entity_id, f"E{track.entity_id}")
            else:
                jersey_number = None
                player_key = None
            tracks.append(
                _LabeledTrack(
                    track_id=track.track_id,
                    entity_id=track.entity_id,
                    class_name=track.class_name,
                    team_id=track.team_id,
                    bbox_xyxy=track.bbox_xyxy,
                    confidence=track.confidence,
                    jersey_number=jersey_number,
                    player_key=player_key,
                )
            )
        labeled.append((frame, tuple(tracks)))
    return labeled


def _write_tracks(path: Any, frames: Sequence[tuple[FrameTracks, tuple[_LabeledTrack, ...]]]) -> None:
    with jsonl_writer(path) as write:
        for frame, tracks in frames:
            payload = {
                "frame_idx": frame.frame_idx,
                "timestamp_sec": frame.timestamp_sec,
                "shot_id": frame.shot_id,
                "tracks": [_track_dict(track) for track in tracks],
            }
            write(payload)


def _track_dict(track: _LabeledTrack) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "track_id": track.track_id,
        "entity_id": track.entity_id,
        "class_name": track.class_name,
        "team_id": track.team_id,
        "bbox_xyxy": [float(value) for value in track.bbox_xyxy],
        "confidence": track.confidence,
    }
    if track.class_name in JERSEY_CLASSES:
        payload["jersey_number"] = track.jersey_number
        payload["player_key"] = track.player_key
    return payload
