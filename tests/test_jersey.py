"""Jersey crops, digit parsing, voting, identity merge, and the OCR stage.

These tests never download OCR weights and never import rapidocr_onnxruntime.
A scripted backend stands in for the recognizer.
"""

from __future__ import annotations

import builtins
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from football_ai.config import RunConfig, apply_cli_overrides
from football_ai.detection.types import VideoFrame
from football_ai.errors import JerseyOCRError, MissingOCRDependencyError, StageFailedError
from football_ai.io import jsonl_writer, prepare_run_dir, read_json, read_jsonl
from football_ai.jersey.annotate import ANNOTATED_IDENTITIES_NAME, Cv2IdentityWriter
from football_ai.jersey.crops import (
    CropRequest,
    CropSettings,
    crop_quality,
    select_crops,
    torso_rectangle,
)
from football_ai.jersey.identity import (
    EntityObservation,
    associate_identities,
    build_player_key,
    cooccurrence_from_frames,
)
from football_ai.jersey.ocr import (
    NoOpOCRBackend,
    RapidOCRBackend,
    interpret_ocr_items,
    parse_jersey_text,
)
from football_ai.jersey.stage import JerseyOCRStage
from football_ai.jersey.voting import NumberRead, filter_reads, weighted_vote
from football_ai.pipeline import PlaceholderStage, RunContext, StageOutcome, execute_run
from football_ai.schemas import STATUS_NOT_IMPLEMENTED, STATUS_SUCCEEDED, AnalysisWindow
from football_ai.tracking.stage import TrackStage
from football_ai.video.probe import VideoMetadata
from tests.conftest import ffprobe_document, install_ffprobe_json

BODY = (20.0, 10.0, 100.0, 210.0)
OTHER = (90.0, 10.0, 170.0, 210.0)
_PHASE3_KEYS = {"track_id", "entity_id", "class_name", "team_id", "bbox_xyxy", "confidence"}


def _metadata(path: Path) -> VideoMetadata:
    return VideoMetadata(
        path=path,
        format_name="mp4",
        duration_sec=10.0,
        width=200,
        height=260,
        fps=25.0,
        frame_count=250,
        frame_count_estimated=False,
        video_codec="h264",
        audio_codec=None,
        has_audio=False,
        file_size_bytes=1000,
    )


def _context(tmp_path: Path, config: RunConfig) -> RunContext:
    tmp_path.mkdir(parents=True, exist_ok=True)
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video")
    paths = prepare_run_dir(tmp_path / "run")
    metadata = _metadata(video)
    return RunContext(
        config=config,
        metadata=metadata,
        paths=paths,
        window=AnalysisWindow(0.0, None, 0.0, metadata.duration_sec),
        run_id="jersey-unit",
    )


def _flat(color: tuple[int, int, int] = (0, 0, 220), *, height: int = 260, width: int = 200) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = color
    return image


def _checker(*, height: int = 260, width: int = 200) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[::2, ::2] = 255
    image[1::2, 1::2] = 255
    return image


def _request(
    frame_idx: int,
    track_id: int = 1,
    *,
    box: tuple[float, float, float, float] = BODY,
    confidence: float = 0.9,
    class_name: str = "player",
    entity_id: int = 1,
    team_id: int | None = 0,
) -> CropRequest:
    return CropRequest(
        frame_idx=frame_idx,
        track_id=track_id,
        entity_id=entity_id,
        class_name=class_name,
        team_id=team_id,
        bbox_xyxy=box,
        confidence=confidence,
    )


def _track(
    track_id: int,
    entity_id: int,
    box: tuple[float, float, float, float] = BODY,
    *,
    confidence: float = 0.9,
    team_id: int | None = 0,
    class_name: str = "player",
) -> dict:
    return {
        "track_id": track_id,
        "entity_id": entity_id,
        "class_name": class_name,
        "team_id": team_id,
        "bbox_xyxy": [float(value) for value in box],
        "confidence": confidence,
    }


def _line(frame_idx: int, tracks: list[dict], *, shot_id: int = 0) -> dict:
    return {
        "frame_idx": frame_idx,
        "timestamp_sec": frame_idx / 25.0,
        "shot_id": shot_id,
        "tracks": tracks,
    }


def _write_tracks(path: Path, rows: list[dict]) -> None:
    with jsonl_writer(path) as write:
        for row in rows:
            write(row)


def _frames_for(images: dict[int, np.ndarray]):
    def factory(context, indexes):
        del context
        return [
            VideoFrame(index=index, timestamp_sec=index / 25.0, image=images[index])
            for index in indexes
        ]

    return factory


class _FixedOCR:
    name = "mock"

    def __init__(self, number: int | None = 10, confidence: float = 0.91, text: str = "10") -> None:
        self.number = number
        self.confidence = confidence
        self.text = text
        self.calls = 0

    def read(self, image):
        del image
        self.calls += 1
        return self.number, self.confidence, self.text


class _ColorOCR:
    """Map a red shirt to 10 and any other shirt to 7."""

    name = "mock"

    def __init__(self) -> None:
        self.calls = 0

    def read(self, image):
        self.calls += 1
        red = float(np.asarray(image)[..., 2].mean()) if np.asarray(image).size else 0.0
        if red > 100:
            return 10, 0.9, "10"
        return 7, 0.9, "7"


def _decision(number: int | None, confidence: float | None = 0.9, votes: int = 2):
    from football_ai.jersey.voting import VoteResult

    if number is None:
        return VoteResult(None, None, 0, 0.0)
    return VoteResult(number, confidence, votes, 1.0)


def _entity(entity_id: int, team_id: int | None, frames: set[int], number: int | None, *tracks: int):
    return EntityObservation(
        entity_id=entity_id,
        team_id=team_id,
        frames=frozenset(frames),
        track_ids=frozenset(tracks or (entity_id,)),
        decision=_decision(number, votes=2 if number is not None else 0),
    )


def test_torso_rectangle_uses_the_configured_window_and_rejects_bad_crops():
    inside = torso_rectangle(
        (40, 40, 140, 240),
        frame_width=200,
        frame_height=300,
        y_start=0.12,
        y_end=0.58,
        x_margin=0.12,
        min_width=14,
        min_height=20,
    )
    assert inside == (52, 64, 128, 156)
    assert torso_rectangle(
        (-40, 40, 40, 240),
        frame_width=200,
        frame_height=300,
        y_start=0.12,
        y_end=0.58,
        x_margin=0.12,
        min_width=14,
        min_height=20,
    ) is None
    assert torso_rectangle(
        (300, 300, 400, 500),
        frame_width=200,
        frame_height=300,
        y_start=0.12,
        y_end=0.58,
        x_margin=0.12,
        min_width=14,
        min_height=20,
    ) is None
    assert torso_rectangle(
        (0, 0, 20, 30),
        frame_width=200,
        frame_height=300,
        y_start=0.12,
        y_end=0.58,
        x_margin=0.12,
        min_width=14,
        min_height=20,
    ) is None


def test_crop_quality_prefers_large_sharp_confident_torsos_and_skips_the_ball():
    sharp = _checker()
    flat = _flat()
    small_box = (20.0, 10.0, 70.0, 80.0)
    settings = CropSettings(max_crops_per_track=2)
    crops = select_crops(
        [
            _request(0, box=BODY, confidence=0.95),
            _request(1, box=BODY, confidence=0.95),
            _request(2, box=small_box, confidence=0.95),
            _request(0, track_id=9, class_name="ball", box=(0, 0, 30, 30), entity_id=9),
            _request(3, confidence=0.1),
            _request(4, box=(-30, -30, -5, -5)),
        ],
        {0: sharp, 1: flat, 2: sharp, 3: sharp, 4: sharp},
        settings,
    )
    assert [crop.frame_idx for crop in crops] == [0, 2]
    assert crops[0].quality > crops[1].quality > 0
    assert crop_quality(10, 2, 0.5) == pytest.approx(10.0)
    assert all(crop.track_id == 1 for crop in crops)


def test_short_torso_is_upscaled_for_ocr_without_dropping_a_valid_crop():
    crops = select_crops(
        [_request(0, box=(10.0, 10.0, 80.0, 76.0))],
        {0: _flat(height=200, width=200)},
        CropSettings(upscale_min_height=64, min_crop_height=20),
    )
    assert len(crops) == 1
    assert crops[0].image.shape[0] >= 64


def test_parse_jersey_text_accepts_one_to_ninety_nine_and_rejects_the_rest():
    assert parse_jersey_text("1") == 1
    assert parse_jersey_text("10") == 10
    assert parse_jersey_text("99") == 99
    assert parse_jersey_text("07") == 7
    assert parse_jersey_text("No. 8") == 8
    assert parse_jersey_text("0") is None
    assert parse_jersey_text("00") is None
    assert parse_jersey_text("100") is None
    assert parse_jersey_text("123") is None
    assert parse_jersey_text("10 7") is None
    assert parse_jersey_text("abc") is None
    assert parse_jersey_text("") is None
    assert interpret_ocr_items([("1", 0.8), ("0", 0.7)]) == (10, 0.7, "1 0")
    assert interpret_ocr_items([("100", 0.99)])[0] is None
    assert interpret_ocr_items([("0", 0.99)])[0] is None


def test_rapidocr_backend_parses_a_fake_engine_and_noop_reads_nothing():
    class _Engine:
        def __call__(self, image):
            del image
            return (
                [
                    [[[0, 0], [1, 0], [1, 1], [0, 1]], "10", 0.93],
                ],
                [0.01],
            )

    backend = RapidOCRBackend(engine_factory=lambda: _Engine())
    assert backend.read(np.zeros((8, 8, 3), dtype=np.uint8)) == (10, 0.93, "10")
    assert NoOpOCRBackend().read(np.zeros((4, 4, 3), dtype=np.uint8)) == (None, 0.0, "")

    class _Three:
        def __call__(self, image):
            del image
            return ([[ [0], "100", 0.99 ]], None)

    rejected = RapidOCRBackend(engine_factory=lambda: _Three())
    number, _score, text = rejected.read(np.zeros((8, 8, 3), dtype=np.uint8))
    assert number is None
    assert text == "100"


def test_missing_rapidocr_explains_the_optional_extra(monkeypatch: pytest.MonkeyPatch):
    real_import = builtins.__import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        if str(name).split(".", 1)[0] == "rapidocr_onnxruntime":
            raise ImportError("blocked")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded)
    backend = RapidOCRBackend()
    with pytest.raises(MissingOCRDependencyError, match=r"\[ocr\]"):
        backend.read(np.zeros((8, 8, 3), dtype=np.uint8))


def test_weighted_vote_requires_votes_and_share_and_does_not_break_ties():
    assert weighted_vote(
        [NumberRead(10, 0.99)],
        min_votes=2,
        min_vote_ratio=0.5,
    ).jersey_number is None
    tied = weighted_vote(
        [NumberRead(10, 0.5), NumberRead(10, 0.5), NumberRead(7, 0.5), NumberRead(7, 0.5)],
        min_votes=2,
        min_vote_ratio=0.5,
    )
    assert tied.jersey_number is None
    assert tied.vote_share == pytest.approx(0.5)
    decided = weighted_vote(
        [NumberRead(10, 0.9), NumberRead(10, 0.9), NumberRead(7, 0.4)],
        min_votes=2,
        min_vote_ratio=0.5,
    )
    assert decided.jersey_number == 10
    assert decided.jersey_votes == 2
    assert decided.jersey_confidence == pytest.approx(0.9)
    assert decided.vote_share == pytest.approx(1.8 / 2.2)
    weak = filter_reads(
        [NumberRead(10, 0.2), NumberRead(0, 0.9), NumberRead(100, 0.9), NumberRead(8, 0.5)],
        min_confidence=0.45,
        min_number=1,
        max_number=99,
    )
    assert [(read.number, read.confidence) for read in weak] == [(8, 0.5)]


def test_player_keys_and_cooccurrence_merge_rules():
    assert build_player_key(0, 10, 4) == "T0-#10"
    assert build_player_key(None, 10, 4) == "T?-#10"
    assert build_player_key(0, None, 4) == "E4"
    separate = cooccurrence_from_frames([[1, 2], [1]])
    assert 2 in separate[1] and 1 in separate[2]

    merged, absorbed = associate_identities(
        [_entity(1, 0, {0, 1}, 10), _entity(2, 0, {2, 3}, 10, 8)],
        merge_same_team_jersey=True,
        cooccurrence=cooccurrence_from_frames([[1], [1], [2], [2]]),
    )
    assert absorbed == 1
    assert len(merged) == 1
    assert merged[0].player_key == "T0-#10"
    assert merged[0].entity_ids == (1, 2)
    assert merged[0].jersey_number == 10
    assert merged[0].track_ids == (1, 8)
    assert merged[0].frames_seen == 4

    conflicted, conflict_absorbed = associate_identities(
        [_entity(1, 0, {0, 1}, 10), _entity(2, 0, {0, 1}, 10)],
        merge_same_team_jersey=True,
        cooccurrence=cooccurrence_from_frames([[1, 2], [1, 2]]),
    )
    assert conflict_absorbed == 0
    assert {item.player_key for item in conflicted} == {"T0-#10", "T0-#10-E2"}
    assert all(item.jersey_number == 10 for item in conflicted)
    assert all(len(item.entity_ids) == 1 for item in conflicted)

    unknown, unknown_absorbed = associate_identities(
        [_entity(1, None, {0}, 10), _entity(3, None, {1}, 10)],
        merge_same_team_jersey=True,
        cooccurrence={},
    )
    assert unknown_absorbed == 0
    assert {item.player_key for item in unknown} == {"T?-#10", "T?-#10-E3"}

    blocked, blocked_absorbed = associate_identities(
        [
            _entity(1, 0, {0, 1}, 10),
            _entity(2, 0, {0}, 10),
            _entity(3, 0, {2, 3, 4}, 10),
        ],
        merge_same_team_jersey=True,
        cooccurrence=cooccurrence_from_frames([[1, 2], [1], [3], [3], [3]]),
    )
    assert blocked_absorbed == 1
    by_key = {item.player_key: item.entity_ids for item in blocked}
    assert by_key["T0-#10"] == (1, 3)
    assert by_key["T0-#10-E2"] == (2,)

    off, off_absorbed = associate_identities(
        [_entity(1, 0, {0}, 10), _entity(2, 0, {1}, 10)],
        merge_same_team_jersey=False,
        cooccurrence={},
    )
    assert off_absorbed == 0
    assert len(off) == 2


def test_stage_merges_same_number_across_frames_and_refuses_a_shared_frame(tmp_path: Path):
    red = _flat((20, 20, 220))
    context = _context(tmp_path, RunConfig())
    _write_tracks(
        context.paths.tracks,
        [
            _line(0, [_track(1, 1, team_id=0), _track(9, 9, (0, 200, 16, 220), class_name="ball", team_id=None)]),
            _line(1, [_track(1, 1, team_id=0)]),
            _line(2, [_track(2, 2, team_id=0)]),
            _line(3, [_track(2, 2, team_id=0)]),
        ],
    )
    outcome = JerseyOCRStage(
        backend=_FixedOCR(),
        frame_source_factory=_frames_for({index: red for index in range(4)}),
    ).run(context)
    assert outcome.status == STATUS_SUCCEEDED
    identities = read_json(context.paths.identities)
    assert len(identities) == 1
    assert identities[0]["player_key"] == "T0-#10"
    assert identities[0]["team_id"] == 0
    assert identities[0]["jersey_number"] == 10
    assert identities[0]["jersey_votes"] == 4
    assert identities[0]["entity_ids"] == [1, 2]
    assert identities[0]["track_ids"] == [1, 2]
    assert identities[0]["frames_seen"] == 4
    assert outcome.metrics["merged_entities_count"] == 1
    assert outcome.metrics["tracks_with_jersey"] == 2
    assert outcome.metrics["unique_players"] == 1
    assert outcome.metrics["backend_used"] == "mock"
    rows = read_jsonl(context.paths.tracks)
    assert rows[0]["tracks"][1].keys() == _PHASE3_KEYS
    assert rows[0]["tracks"][0]["jersey_number"] == 10
    assert rows[0]["tracks"][0]["player_key"] == "T0-#10"

    conflict = _context(tmp_path / "conflict", RunConfig())
    _write_tracks(
        conflict.paths.tracks,
        [
            _line(0, [_track(1, 1, BODY, team_id=0), _track(2, 2, OTHER, team_id=0)]),
            _line(1, [_track(1, 1, BODY, team_id=0), _track(2, 2, OTHER, team_id=0)]),
        ],
    )
    conflict_outcome = JerseyOCRStage(
        backend=_FixedOCR(),
        frame_source_factory=_frames_for({0: red, 1: red}),
    ).run(conflict)
    assert conflict_outcome.metrics["merged_entities_count"] == 0
    keys = {item["player_key"] for item in read_json(conflict.paths.identities)}
    assert keys == {"T0-#10", "T0-#10-E2"}
    saved = read_jsonl(conflict.paths.tracks)
    same_frame_keys = {track["player_key"] for track in saved[0]["tracks"]}
    assert same_frame_keys == keys


def test_stage_leaves_jersey_null_when_the_vote_is_too_weak(tmp_path: Path):
    context = _context(tmp_path, RunConfig())
    _write_tracks(context.paths.tracks, [_line(0, [_track(1, 4, team_id=0)])])
    outcome = JerseyOCRStage(
        backend=_FixedOCR(),
        frame_source_factory=_frames_for({0: _flat()}),
    ).run(context)
    identity = read_json(context.paths.identities)[0]
    assert identity["player_key"] == "E4"
    assert identity["jersey_number"] is None
    assert identity["jersey_votes"] == 0
    row = read_jsonl(context.paths.tracks)[0]["tracks"][0]
    assert row["jersey_number"] is None
    assert row["player_key"] == "E4"
    assert outcome.metrics["tracks_with_jersey"] == 0
    assert outcome.metrics["crops_evaluated"] == 1

    split = _context(tmp_path / "split", RunConfig())
    _write_tracks(
        split.paths.tracks,
        [_line(index, [_track(1, 1, team_id=0)]) for index in range(4)],
    )
    images = {0: _flat((0, 0, 220)), 1: _flat((0, 0, 220)), 2: _flat((220, 0, 0)), 3: _flat((220, 0, 0))}
    JerseyOCRStage(backend=_ColorOCR(), frame_source_factory=_frames_for(images)).run(split)
    unresolved = read_json(split.paths.identities)[0]
    assert unresolved["jersey_number"] is None
    assert unresolved["player_key"] == "E1"


def test_noop_backend_writes_entity_keys_without_loading_ocr(tmp_path: Path):
    context = _context(
        tmp_path,
        replace(RunConfig(), jersey_ocr=replace(RunConfig().jersey_ocr, backend="noop")),
    )
    _write_tracks(
        context.paths.tracks,
        [
            _line(0, [_track(1, 3, team_id=None), _track(4, 8, class_name="referee", team_id=None)]),
            _line(1, [_track(1, 3, team_id=None)]),
        ],
    )
    outcome = JerseyOCRStage(frame_source_factory=_frames_for({0: _flat(), 1: _flat()})).run(context)
    assert outcome.metrics["backend_used"] == "noop"
    assert outcome.metrics["tracks_with_jersey"] == 0
    identities = read_json(context.paths.identities)
    assert [item["player_key"] for item in identities] == ["E3"]
    tracks = read_jsonl(context.paths.tracks)[0]["tracks"]
    assert tracks[0]["jersey_number"] is None
    assert tracks[1].keys() == _PHASE3_KEYS


def test_goalkeeper_is_read_and_annotated_preview_uses_the_player_key(tmp_path: Path):
    labels: list[str] = []

    class _Recorder:
        def write(self, frame, tracks, shot_id):
            del frame, shot_id
            labels.extend(getattr(track, "player_key", None) or track.class_name for track in tracks)

        def close(self):
            return None

    context = _context(
        tmp_path,
        replace(RunConfig(), jersey_ocr=replace(RunConfig().jersey_ocr, save_annotated_video=True)),
    )
    _write_tracks(
        context.paths.tracks,
        [
            _line(0, [_track(1, 1, team_id=1, class_name="goalkeeper")]),
            _line(1, [_track(1, 1, team_id=1, class_name="goalkeeper")]),
        ],
    )
    outcome = JerseyOCRStage(
        backend=_FixedOCR(number=1, text="1"),
        frame_source_factory=_frames_for({0: _flat(), 1: _flat()}),
        annotated_writer_factory=lambda _context: _Recorder(),
    ).run(context)
    assert outcome.metrics["annotated_video"] == ANNOTATED_IDENTITIES_NAME
    identity = read_json(context.paths.identities)[0]
    assert identity["player_key"] == "T1-#1"
    assert identity["jersey_number"] == 1
    assert "T1-#1" in labels


def test_annotated_writer_draws_the_player_key():
    class _Image:
        shape = (80, 80, 3)

        def copy(self):
            return self

    class _Writer:
        def __init__(self):
            self.released = False

        def write(self, image):
            del image

        def isOpened(self):
            return True

        def release(self):
            self.released = True

    class _CV2:
        FONT_HERSHEY_SIMPLEX = 0
        LINE_AA = 16

        def __init__(self, writer):
            self.writer = writer
            self.texts: list[str] = []

        def VideoWriter_fourcc(self, *code):
            return "".join(code)

        def VideoWriter(self, path, fourcc, fps, size):
            del path, fourcc, fps, size
            return self.writer

        def rectangle(self, image, p1, p2, color, thickness):
            del image, p1, p2, color, thickness

        def putText(self, image, text, org, font, scale, color, thickness, line_type):
            del image, org, font, scale, color, thickness, line_type
            self.texts.append(text)

    writer = _Writer()
    cv2 = _CV2(writer)
    annotated = Cv2IdentityWriter(
        "annotated_identities.mp4",
        fps=25.0,
        width=80,
        height=80,
        cv2_module=cv2,
    )

    class _Box:
        bbox_xyxy = (4.0, 8.0, 40.0, 70.0)
        class_name = "player"
        team_id = 0
        player_key = "T0-#10"

    annotated.write(VideoFrame(index=0, timestamp_sec=0.0, image=_Image()), [_Box()], 0)
    annotated.close()
    assert writer.released is True
    assert "T0-#10" in cv2.texts
    assert "shot 0" in cv2.texts


def test_malformed_tracks_fail_the_stage(tmp_path: Path):
    context = _context(tmp_path, RunConfig())
    context.paths.tracks.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(JerseyOCRError, match="not valid JSON"):
        JerseyOCRStage(backend=_FixedOCR()).run(context)


def test_detect_track_jersey_pipeline_records_identities(monkeypatch, tmp_path: Path):
    video = tmp_path / "中文比赛.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document(width=200, height=260, nb_frames="250"))
    image = _flat()
    box = (30.0, 20.0, 110.0, 220.0)
    ball = (150.0, 180.0, 170.0, 200.0)
    rows = []
    images: dict[int, np.ndarray] = {}
    for index in range(3):
        images[index] = image
        rows.append(
            {
                "frame_idx": index,
                "timestamp_sec": index / 25.0,
                "detections": [
                    {
                        "bbox_xyxy": list(box),
                        "confidence": 0.93,
                        "class_id": 0,
                        "class_name": "player",
                    },
                    {
                        "bbox_xyxy": list(ball),
                        "confidence": 0.3,
                        "class_id": 1,
                        "class_name": "ball",
                    },
                ],
            }
        )

    class _FakeDetect:
        name = "detect"

        def is_enabled(self, config) -> bool:
            del config
            return True

        def run(self, context) -> StageOutcome:
            _write_tracks(context.paths.detections, rows)
            return StageOutcome(STATUS_SUCCEEDED, "mocked detect", metrics={"frames_processed": 3})

    reader = _FixedOCR()
    config = apply_cli_overrides(RunConfig(), video_path=str(video))
    run_dir = tmp_path / "run"
    manifest = execute_run(
        config,
        run_dir=run_dir,
        run_id="phase4",
        stages=[
            _FakeDetect(),
            TrackStage(frame_source_factory=_frames_for(images)),
            JerseyOCRStage(backend=reader, frame_source_factory=_frames_for(images)),
            PlaceholderStage("calibrate"),
            PlaceholderStage("metrics"),
            PlaceholderStage("report"),
        ],
    )
    assert [stage.status for stage in manifest.stages[:3]] == [STATUS_SUCCEEDED] * 3
    assert [stage.status for stage in manifest.stages[3:]] == [STATUS_NOT_IMPLEMENTED] * 3
    jersey = manifest.stages[2]
    assert jersey.metrics["backend_used"] == "mock"
    assert jersey.metrics["tracks_evaluated"] == 1
    assert jersey.metrics["crops_evaluated"] >= 2
    assert jersey.metrics["tracks_with_jersey"] == 1
    assert jersey.metrics["unique_players"] == 1
    assert jersey.metrics["merged_entities_count"] == 0
    assert jersey.metrics["elapsed_sec"] == jersey.elapsed_sec
    assert reader.calls == jersey.metrics["crops_evaluated"]
    identities = read_json(run_dir / "identities.json")
    assert identities[0]["player_key"] == "T?-#10"
    assert identities[0]["jersey_number"] == 10
    assert identities[0]["team_id"] is None
    saved = read_jsonl(run_dir / "tracks.jsonl")
    players = [track for track in saved[0]["tracks"] if track["class_name"] == "player"]
    balls = [track for track in saved[0]["tracks"] if track["class_name"] == "ball"]
    assert players[0]["jersey_number"] == 10
    assert players[0]["player_key"] == "T?-#10"
    assert balls and balls[0].keys() == _PHASE3_KEYS
    on_disk = read_json(run_dir / "run_manifest.json")
    assert on_disk["stages"][2]["metrics"]["unique_players"] == 1
    assert on_disk["stages"][2]["metrics"]["elapsed_sec"] == on_disk["stages"][2]["elapsed_sec"]
    assert on_disk["video_path"].endswith("中文比赛.mp4")
    assert "rapidocr_onnxruntime" not in __import__("sys").modules or reader.calls > 0


def test_low_confidence_ball_survives_into_the_track_file_for_a_later_stage(tmp_path: Path):
    """The player spawn threshold must not drop a ball before jersey OCR runs."""

    context = _context(tmp_path, RunConfig())
    context.config = replace(
        context.config,
        tracking=replace(
            context.config.tracking,
            shot_cut_enabled=False,
            reid_enabled=False,
            team_clustering_enabled=False,
        ),
    )
    _write_tracks(
        context.paths.detections,
        [
            {
                "frame_idx": 0,
                "timestamp_sec": 0.0,
                "detections": [
                    {
                        "bbox_xyxy": [0.0, 0.0, 12.0, 12.0],
                        "confidence": 0.31,
                        "class_id": 1,
                        "class_name": "ball",
                    }
                ],
            }
        ],
    )
    TrackStage().run(context)
    names = {track["class_name"] for track in read_jsonl(context.paths.tracks)[0]["tracks"]}
    assert names == {"ball"}


def test_stage_failure_when_annotated_frames_are_missing_is_recorded(monkeypatch, tmp_path: Path):
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document())

    def boom(context, indexes):
        del context, indexes
        from football_ai.errors import DetectionError

        raise DetectionError("reader failed")

    config = replace(
        apply_cli_overrides(RunConfig(), video_path=str(video)),
        jersey_ocr=replace(RunConfig().jersey_ocr, save_annotated_video=True),
    )
    run_dir = tmp_path / "run"
    _prepared = None

    class _Tracks:
        name = "track"

        def is_enabled(self, config) -> bool:
            del config
            return True

        def run(self, context) -> StageOutcome:
            _write_tracks(context.paths.tracks, [_line(0, [_track(1, 1)])])
            return StageOutcome(STATUS_SUCCEEDED, "tracks ready")

    with pytest.raises(StageFailedError, match="annotated_identities"):
        execute_run(
            config,
            run_dir=run_dir,
            run_id="jersey-fail",
            stages=[_Tracks(), JerseyOCRStage(backend=_FixedOCR(), frame_source_factory=boom)],
        )
    payload = read_json(run_dir / "run_manifest.json")
    assert payload["stages"][1]["status"] == "failed"
    assert "annotated_identities" in payload["stages"][1]["message"]
    del _prepared
