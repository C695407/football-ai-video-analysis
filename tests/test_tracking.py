"""Within-shot tracking, shot cuts, appearance, and the track stage."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from football_ai.config import RunConfig, apply_cli_overrides
from football_ai.detection.types import VideoFrame
from football_ai.errors import DetectionError, StageFailedError, TrackingError
from football_ai.io import jsonl_writer, prepare_run_dir, read_json, read_jsonl
from football_ai.pipeline import PlaceholderStage, RunContext, StageOutcome, execute_run
from football_ai.schemas import (
    STATUS_NOT_IMPLEMENTED,
    STATUS_SUCCEEDED,
    AnalysisWindow,
    FrameTracks,
    TrackBox,
)
from football_ai.tracking.annotate import ANNOTATED_TRACKS_NAME, Cv2TrackWriter
from football_ai.tracking.bytetrack import ByteTracker, TrackDetection
from football_ai.tracking.reid import ColorHistogramExtractor, _cosine
from football_ai.tracking.shot_cut import ShotCutDetector, bhattacharyya_distance, frame_color_histogram
from football_ai.tracking.stage import TrackStage
from football_ai.video.probe import VideoMetadata
from tests.conftest import ffprobe_document, install_ffprobe_json


def _box(x: float, y: float = 0.0, w: float = 30.0, h: float = 60.0) -> tuple[float, float, float, float]:
    return (x, y, x + w, y + h)


def _player(frame: int, box: tuple[float, float, float, float], confidence: float = 0.9) -> TrackDetection:
    del frame
    return TrackDetection("player", box, confidence)


def _metadata(path: Path) -> VideoMetadata:
    return VideoMetadata(
        path=path,
        format_name="mp4",
        duration_sec=10.0,
        width=160,
        height=120,
        fps=25.0,
        frame_count=250,
        frame_count_estimated=False,
        video_codec="h264",
        audio_codec=None,
        has_audio=False,
        file_size_bytes=1000,
    )


def _context(tmp_path: Path, config: RunConfig, *, video_name: str = "broadcast.mp4") -> RunContext:
    video = tmp_path / video_name
    video.write_bytes(b"fake-video")
    paths = prepare_run_dir(tmp_path / "run")
    metadata = _metadata(video)
    return RunContext(
        config=config,
        metadata=metadata,
        paths=paths,
        window=AnalysisWindow(0.0, None, 0.0, metadata.duration_sec),
        run_id="track-unit",
    )


def _write_detections(path: Path, rows: list[dict]) -> None:
    with jsonl_writer(path) as write:
        for row in rows:
            write(row)


def _det(frame_idx: int, boxes: list[tuple[str, tuple[float, float, float, float], float]]) -> dict:
    return {
        "frame_idx": frame_idx,
        "timestamp_sec": frame_idx / 25.0,
        "detections": [
            {
                "bbox_xyxy": [float(value) for value in box],
                "confidence": confidence,
                "class_id": 1 if class_name == "ball" else 0,
                "class_name": class_name,
            }
            for class_name, box, confidence in boxes
        ],
    }


def _paint(background: tuple[int, int, int], boxes: list[tuple[tuple[int, int, int, int], tuple[int, int, int]]]) -> np.ndarray:
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    image[:] = background
    for (x1, y1, x2, y2), color in boxes:
        image[y1:y2, x1:x2] = color
    return image


def _broadcast(swap_colors: bool = False) -> tuple[list[dict], dict[int, np.ndarray]]:
    """Six frames: a green wide shot, then a dark replay of the same players."""

    green = (30, 160, 30)
    dark = (18, 18, 18)
    red = (20, 20, 220)
    blue = (220, 30, 20)
    ball = (30, 210, 240)
    records: list[dict] = []
    images: dict[int, np.ndarray] = {}
    for index in range(6):
        shot_b = index >= 3
        step = index if not shot_b else index - 3
        dx = step * 4
        red_box = (20 + dx, 18, 52 + dx, 100)
        blue_box = (100 + dx, 18, 132 + dx, 100)
        ball_box = (70 + dx, 88, 84 + dx, 104)
        red_color, blue_color = (blue, red) if swap_colors and shot_b else (red, blue)
        images[index] = _paint(
            dark if shot_b else green,
            [(red_box, red_color), (blue_box, blue_color), (ball_box, ball)],
        )
        records.append(
            _det(
                index,
                [
                    ("player", red_box, 0.92),
                    ("player", blue_box, 0.9),
                    ("ball", ball_box, 0.8),
                ],
            )
        )
    return records, images


def _frames_for(images: dict[int, np.ndarray]):
    def factory(context, indexes):
        del context
        return [
            VideoFrame(index=index, timestamp_sec=index / 25.0, image=images[index])
            for index in indexes
        ]

    return factory


def _ids_by_side(row: dict) -> dict[str, dict]:
    players = [track for track in row["tracks"] if track["class_name"] == "player"]
    players.sort(key=lambda track: track["bbox_xyxy"][0])
    ball = next(track for track in row["tracks"] if track["class_name"] == "ball")
    return {"red": players[0], "blue": players[1], "ball": ball}


def test_track_stays_continuous_and_recovers_a_short_occlusion():
    tracker = ByteTracker(track_buffer=30, match_thresh=0.3)
    first = None
    for frame, origin in enumerate((0.0, 10.0, 20.0)):
        hits = tracker.update(frame, [_player(frame, _box(origin))])
        assert len(hits) == 1
        if first is None:
            first = hits[0].track_id
        assert hits[0].track_id == first
    assert tracker.update(3, []) == []
    assert tracker.update(4, []) == []
    # Last measured center was 30 at frame 2, velocity about +10 px/frame.
    recovered = tracker.update(5, [_player(5, _box(50.0))])
    assert len(recovered) == 1
    assert recovered[0].track_id == first


def test_track_buffer_expiry_starts_a_new_id():
    tracker = ByteTracker(track_buffer=2, new_track_thresh=0.55)
    first = tracker.update(0, [_player(0, _box(0.0))])[0].track_id
    assert tracker.update(1, []) == []
    expired = tracker.update(4, [_player(4, _box(0.0))])
    assert expired[0].track_id != first


def test_two_stage_matching_uses_low_confidence_without_spawning_from_it():
    tracker = ByteTracker(
        track_high_thresh=0.5,
        track_low_thresh=0.1,
        new_track_thresh=0.55,
        match_thresh=0.3,
        track_buffer=30,
    )
    assert tracker.update(0, [_player(0, _box(0.0), 0.52)]) == []
    born = tracker.update(0, [_player(0, _box(0.0), 0.9)])
    assert len(born) == 1
    track_id = born[0].track_id

    continued = tracker.update(1, [_player(1, _box(4.0), 0.2)])
    assert [hit.track_id for hit in continued] == [track_id]

    # A low box far from the track does not create an id, and does not steal it.
    assert tracker.update(2, [_player(2, _box(200.0), 0.2)]) == []
    assert tracker.update(3, [_player(3, _box(400.0), 0.05)]) == []
    back = tracker.update(3, [_player(3, _box(10.0), 0.9)])
    assert [hit.track_id for hit in back] == [track_id]

    # High and low boxes in one frame keep two different tracks.
    other = tracker.update(4, [_player(4, _box(180.0), 0.95)])
    assert other[0].track_id != track_id
    both = tracker.update(
        5,
        [
            _player(5, _box(16.0), 0.93),
            _player(5, _box(184.0), 0.15),
        ],
    )
    assert {hit.track_id for hit in both} == {track_id, other[0].track_id}


def test_player_and_ball_ids_do_not_mix_when_boxes_overlap():
    tracker = ByteTracker()
    first = tracker.update(
        0,
        [
            TrackDetection("player", (0.0, 0.0, 40.0, 80.0), 0.9),
            TrackDetection("ball", (10.0, 10.0, 22.0, 22.0), 0.88),
        ],
    )
    ids = {hit.class_name: hit.track_id for hit in first}
    assert len(ids) == 2
    second = tracker.update(
        1,
        [
            TrackDetection("goalkeeper", (2.0, 0.0, 42.0, 80.0), 0.91),
            TrackDetection("ball", (12.0, 12.0, 24.0, 24.0), 0.86),
        ],
    )
    assert {hit.class_name: hit.track_id for hit in second} == {
        "goalkeeper": ids["player"],
        "ball": ids["ball"],
    }
    referee = tracker.update(2, [TrackDetection("referee", (200.0, 10.0, 230.0, 90.0), 0.8)])
    assert referee[0].track_id not in ids.values()


def test_ball_new_track_thresh_keeps_low_confidence_broadcast_balls():
    tracker = ByteTracker(
        track_high_thresh=0.5,
        track_low_thresh=0.1,
        new_track_thresh=0.55,
        ball_new_track_thresh=0.25,
    )
    low = tracker.update(0, [TrackDetection("ball", (0.0, 0.0, 12.0, 12.0), 0.27)])
    assert len(low) == 1
    assert low[0].class_name == "ball"
    recovered = tracker.update(1, [TrackDetection("ball", (2.0, 0.0, 14.0, 12.0), 0.2)])
    assert [hit.track_id for hit in recovered] == [low[0].track_id]

    quiet = ByteTracker(new_track_thresh=0.55, ball_new_track_thresh=0.25)
    assert quiet.update(0, [TrackDetection("ball", (0.0, 0.0, 12.0, 12.0), 0.2)]) == []
    mid = ByteTracker(new_track_thresh=0.55, ball_new_track_thresh=0.25)
    assert len(mid.update(0, [TrackDetection("ball", (0.0, 0.0, 12.0, 12.0), 0.49)])) == 1
    player = ByteTracker(new_track_thresh=0.55, ball_new_track_thresh=0.25)
    assert player.update(0, [TrackDetection("player", (0.0, 0.0, 30.0, 80.0), 0.49)]) == []
    # A confident ball still matches before a weaker one, and the player bar is unchanged.
    spawned = player.update(0, [TrackDetection("player", (0.0, 0.0, 30.0, 80.0), 0.9)])
    assert len(spawned) == 1
    assert player.update(1, [TrackDetection("player", (4.0, 0.0, 34.0, 80.0), 0.52)])[0].track_id == spawned[0].track_id


def test_default_config_starts_a_ball_track_below_the_player_threshold(tmp_path: Path):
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
    _write_detections(
        context.paths.detections,
        [
            _det(
                0,
                [
                    ("ball", (0.0, 0.0, 12.0, 12.0), 0.3),
                    ("player", (40.0, 10.0, 80.0, 100.0), 0.4),
                ],
            )
        ],
    )
    outcome = TrackStage().run(context)
    assert outcome.status == STATUS_SUCCEEDED
    names = {track["class_name"] for track in read_jsonl(context.paths.tracks)[0]["tracks"]}
    assert names == {"ball"}


def test_shot_cut_resets_spatial_association_even_when_iou_would_match():
    tracker = ByteTracker()
    box = (10.0, 10.0, 40.0, 80.0)
    first = tracker.update(0, [TrackDetection("player", box, 0.9)])[0].track_id
    tracker.on_shot_cut()
    second = tracker.update(1, [TrackDetection("player", box, 0.9)])[0].track_id
    assert second != first


def test_shot_cut_detector_fires_on_a_histogram_jump_and_respects_the_gap():
    green = np.zeros((48, 64, 3), dtype=np.uint8)
    green[:] = (30, 180, 30)
    dark = np.zeros_like(green)
    dark[:] = (12, 12, 12)
    same = frame_color_histogram(green)
    assert same is not None
    assert bhattacharyya_distance(same, frame_color_histogram(green.copy())) == pytest.approx(0.0, abs=1e-6)
    assert bhattacharyya_distance(same, frame_color_histogram(dark)) > 0.45

    detector = ShotCutDetector(hist_thresh=0.45, min_gap_frames=10)
    assert detector.observe(0, green) is False
    assert detector.observe(1, None) is False
    assert detector.observe(2, dark) is True
    assert detector.observe(6, green) is False
    assert detector.observe(20, dark) is True
    assert detector.cuts == 2
    assert detector.observe(21, "not-a-frame") is False
    assert detector.cuts == 2


def test_color_histogram_matches_the_same_jersey_and_rejects_a_different_one():
    extractor = ColorHistogramExtractor()
    red = np.zeros((90, 48, 3), dtype=np.uint8)
    red[:] = (20, 20, 220)
    blue = np.zeros_like(red)
    blue[:] = (220, 20, 20)
    red_feature = extractor.extract(red, (0, 0, 48, 90))
    red_again = extractor.extract(red.copy(), (0, 0, 48, 90))
    blue_feature = extractor.extract(blue, (0, 0, 48, 90))
    assert red_feature is not None and blue_feature is not None and red_again is not None
    assert _cosine(red_feature, red_again) >= 0.72
    assert _cosine(red_feature, blue_feature) < 0.72

    mixed = np.zeros_like(red)
    mixed[:] = (30, 180, 30)
    mixed[:, 10:38] = (20, 20, 220)
    mixed_feature = extractor.extract(mixed, (0, 0, 48, 90))
    green = np.zeros_like(red)
    green[:] = (30, 180, 30)
    green_feature = extractor.extract(green, (0, 0, 48, 90))
    assert mixed_feature is not None and green_feature is not None
    assert _cosine(mixed_feature, red_feature) > _cosine(mixed_feature, green_feature)
    assert extractor.extract(red, (0, 0, 2, 3)) is None


def test_track_stage_links_the_same_player_across_a_shot_cut(tmp_path: Path):
    records, images = _broadcast()
    config = apply_cli_overrides(RunConfig(), video_path=str(tmp_path / "broadcast.mp4"))
    context = _context(tmp_path, config)
    _write_detections(context.paths.detections, records)
    outcome = TrackStage(frame_source_factory=_frames_for(images)).run(context)
    assert outcome.status == STATUS_SUCCEEDED
    assert outcome.metrics["frames_processed"] == 6
    assert outcome.metrics["shot_cuts_detected"] == 1
    assert outcome.metrics["total_tracks"] == 18
    rows = read_jsonl(context.paths.tracks)
    assert [row["shot_id"] for row in rows] == [0, 0, 0, 1, 1, 1]
    assert [row["frame_idx"] for row in rows] == list(range(6))
    early = [_ids_by_side(row) for row in rows[:3]]
    late = [_ids_by_side(row) for row in rows[3:]]
    assert len({item["red"]["track_id"] for item in early}) == 1
    assert len({item["blue"]["track_id"] for item in early}) == 1
    assert early[0]["red"]["track_id"] != late[0]["red"]["track_id"]
    assert early[0]["red"]["entity_id"] == late[0]["red"]["entity_id"]
    assert early[0]["blue"]["entity_id"] == late[0]["blue"]["entity_id"]
    assert early[0]["red"]["entity_id"] != early[0]["blue"]["entity_id"]
    assert early[0]["red"]["team_id"] in {0, 1}
    assert early[0]["blue"]["team_id"] in {0, 1}
    assert early[0]["red"]["team_id"] != early[0]["blue"]["team_id"]
    assert early[0]["red"]["team_id"] == late[0]["red"]["team_id"]
    assert early[0]["ball"]["team_id"] is None
    assert late[0]["ball"]["team_id"] is None
    assert early[0]["ball"]["entity_id"] != late[0]["ball"]["entity_id"]
    assert early[0]["ball"]["track_id"] != late[0]["ball"]["track_id"]
    assert outcome.metrics["unique_track_ids"] == 6
    assert outcome.metrics["unique_entity_ids"] == 4
    sample = rows[0]["tracks"][0]
    assert set(sample) == {
        "track_id",
        "entity_id",
        "class_name",
        "team_id",
        "bbox_xyxy",
        "confidence",
    }
    FrameTracks(
        frame_idx=rows[0]["frame_idx"],
        timestamp_sec=rows[0]["timestamp_sec"],
        shot_id=rows[0]["shot_id"],
        tracks=tuple(
            TrackBox(
                track_id=track["track_id"],
                entity_id=track["entity_id"],
                class_name=track["class_name"],
                team_id=track["team_id"],
                bbox_xyxy=tuple(track["bbox_xyxy"]),
                confidence=track["confidence"],
            )
            for track in rows[0]["tracks"]
        ),
    )


def test_injected_extractor_links_across_a_color_change(tmp_path: Path):
    """A replacement AppearanceExtractor is what cross-shot linking consults.

    Jersey colors swap after the cut, so the default histogram would attach the
    left player to the other team. The injected features follow the side of
    the pitch instead, and those are the ids that stay together.
    """

    records, images = _broadcast(swap_colors=True)

    class _SideExtractor:
        def extract(self, image, bbox_xyxy):
            del image
            if float(bbox_xyxy[0]) < 80.0:
                return np.array([1.0, 0.0])
            return np.array([0.0, 1.0])

    config = apply_cli_overrides(RunConfig(), video_path="broadcast.mp4")
    context = _context(tmp_path, config)
    _write_detections(context.paths.detections, records)
    outcome = TrackStage(
        frame_source_factory=_frames_for(images),
        extractor=_SideExtractor(),
    ).run(context)
    rows = read_jsonl(context.paths.tracks)
    early = _ids_by_side(rows[0])
    late = _ids_by_side(rows[3])
    assert early["red"]["entity_id"] == late["red"]["entity_id"]
    assert early["blue"]["entity_id"] == late["blue"]["entity_id"]
    assert early["red"]["entity_id"] != early["blue"]["entity_id"]
    assert outcome.metrics["shot_cuts_detected"] == 1


def test_detections_only_run_keeps_spatial_tracks_without_inventing_cuts(tmp_path: Path, monkeypatch):
    seen: list[Path] = []

    def opener(path, **kwargs):
        del kwargs
        seen.append(Path(path))
        raise DetectionError("cannot open this fake video")

    monkeypatch.setattr("football_ai.detection.frames.open_video_capture", opener)
    rows = [
        _det(0, [("player", (0.0, 0.0, 30.0, 70.0), 0.9)]),
        _det(1, [("player", (6.0, 0.0, 36.0, 70.0), 0.9)]),
        _det(2, [("player", (12.0, 0.0, 42.0, 70.0), 0.9)]),
    ]
    context = _context(tmp_path, RunConfig(input=replace(RunConfig().input, video_path=Path("中文比赛.mp4"))), video_name="中文比赛.mp4")
    _write_detections(context.paths.detections, rows)
    outcome = TrackStage().run(context)
    assert outcome.status == STATUS_SUCCEEDED
    assert outcome.metrics["shot_cuts_detected"] == 0
    assert outcome.metrics["unique_track_ids"] == 1
    assert outcome.metrics["unique_entity_ids"] == 1
    assert "not available" in outcome.message
    assert seen and seen[0].name == "中文比赛.mp4"
    tracks = read_jsonl(context.paths.tracks)
    assert [row["tracks"][0]["track_id"] for row in tracks] == [1, 1, 1]
    assert [row["shot_id"] for row in tracks] == [0, 0, 0]


def test_motion_only_config_does_not_open_the_video(tmp_path: Path):
    context = _context(tmp_path, RunConfig())
    context.config = replace(
        context.config,
        tracking=replace(
            context.config.tracking,
            shot_cut_enabled=False,
            reid_enabled=False,
            team_clustering_enabled=False,
            save_annotated_video=False,
        ),
    )

    def opener(path, **kwargs):
        del path, kwargs
        raise AssertionError("frames are not required for detections-only motion")

    # Patch after constructing the stage path that would import the opener.
    import football_ai.detection.frames as frames

    original = frames.open_video_capture
    frames.open_video_capture = opener
    try:
        _write_detections(
            context.paths.detections,
            [
                _det(0, [("player", (0.0, 0.0, 20.0, 40.0), 0.9)]),
                _det(4, []),
                _det(5, [("player", (2.0, 0.0, 22.0, 40.0), 0.9)]),
            ],
        )
        outcome = TrackStage().run(context)
    finally:
        frames.open_video_capture = original
    assert outcome.metrics["shot_cuts_detected"] == 0
    assert outcome.metrics["unique_track_ids"] == 1
    assert outcome.metrics["unique_entity_ids"] == 1
    rows = read_jsonl(context.paths.tracks)
    assert rows[1]["tracks"] == []
    assert rows[0]["tracks"][0]["team_id"] is None


def test_malformed_detections_fail_the_stage(tmp_path: Path):
    context = _context(tmp_path, RunConfig())
    context.paths.detections.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(TrackingError, match="not valid JSON"):
        TrackStage().run(context)
    context.paths.detections.write_text(
        json.dumps({"frame_idx": 0, "timestamp_sec": 0.0, "detections": [{"class_name": "player"}]}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(TrackingError, match="line 1"):
        TrackStage().run(context)


def test_annotated_writer_draws_entity_track_and_shot():
    class _Image:
        shape = (120, 160, 3)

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
    annotated = Cv2TrackWriter("annotated_tracks.mp4", fps=25.0, width=160, height=120, cv2_module=cv2)
    frame = VideoFrame(index=3, timestamp_sec=0.12, image=_Image())
    box = TrackBox(
        track_id=4,
        entity_id=2,
        class_name="player",
        team_id=1,
        bbox_xyxy=(8.0, 10.0, 30.0, 70.0),
        confidence=0.8,
    )
    annotated.write(frame, [box], 1)
    annotated.close()
    assert writer.released is True
    assert "shot 1" in cv2.texts
    assert "E2/T4" in cv2.texts


def test_stage_writes_annotated_labels(tmp_path: Path):
    records, images = _broadcast()
    calls: list[tuple[int, int, list[str]]] = []

    class _Recorder:
        def write(self, frame, tracks, shot_id):
            calls.append((frame.index, shot_id, [f"E{track.entity_id}/T{track.track_id}" for track in tracks]))

        def close(self):
            return None

    config = apply_cli_overrides(RunConfig(), video_path="broadcast.mp4", save_annotated=True)
    context = _context(tmp_path, config)
    _write_detections(context.paths.detections, records)
    outcome = TrackStage(
        frame_source_factory=_frames_for(images),
        annotated_writer_factory=lambda context: _Recorder(),
    ).run(context)
    assert outcome.metrics["annotated_video"] == ANNOTATED_TRACKS_NAME
    assert [item[1] for item in calls] == [0, 0, 0, 1, 1, 1]
    assert calls[0][2][0].startswith("E")
    assert "/T" in calls[0][2][0]


def test_detect_then_track_pipeline_records_manifest_metrics(monkeypatch, tmp_path: Path):
    video = tmp_path / "中文比赛.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document(width=160, height=120))
    records, images = _broadcast()

    class _FakeDetect:
        name = "detect"

        def is_enabled(self, config) -> bool:
            del config
            return True

        def run(self, context) -> StageOutcome:
            _write_detections(context.paths.detections, records)
            return StageOutcome(
                STATUS_SUCCEEDED,
                "mocked detect",
                metrics={"frames_processed": len(records), "total_detections": 18},
            )

    config = apply_cli_overrides(RunConfig(), video_path=str(video))
    run_dir = tmp_path / "run"
    manifest = execute_run(
        config,
        run_dir=run_dir,
        run_id="phase3",
        stages=[_FakeDetect(), TrackStage(frame_source_factory=_frames_for(images))]
        + [PlaceholderStage(name) for name in ("jersey_ocr", "calibrate", "metrics", "report")],
    )
    track = manifest.stages[1]
    assert track.status == STATUS_SUCCEEDED
    assert track.metrics["frames_processed"] == 6
    assert track.metrics["total_tracks"] == 18
    assert track.metrics["unique_track_ids"] == 6
    assert track.metrics["unique_entity_ids"] == 4
    assert track.metrics["shot_cuts_detected"] == 1
    assert track.metrics["elapsed_sec"] == track.elapsed_sec
    assert [stage.status for stage in manifest.stages[2:]] == [STATUS_NOT_IMPLEMENTED] * 4
    on_disk = read_json(run_dir / "run_manifest.json")
    assert on_disk["stages"][1]["metrics"]["shot_cuts_detected"] == 1
    assert on_disk["stages"][1]["metrics"]["elapsed_sec"] == on_disk["stages"][1]["elapsed_sec"]
    assert on_disk["video_path"].endswith("中文比赛.mp4")
    saved = read_jsonl(run_dir / "tracks.jsonl")
    assert saved[0]["frame_idx"] == 0
    assert saved[3]["shot_id"] == 1
    assert _ids_by_side(saved[0])["red"]["entity_id"] == _ids_by_side(saved[3])["red"]["entity_id"]


def test_annotated_preview_requires_frames(tmp_path: Path, monkeypatch):
    def opener(path, **kwargs):
        del path, kwargs
        raise DetectionError("no frames")

    monkeypatch.setattr("football_ai.detection.frames.open_video_capture", opener)
    context = _context(tmp_path, apply_cli_overrides(RunConfig(), video_path="broadcast.mp4", save_annotated=True))
    _write_detections(context.paths.detections, [_det(0, [("player", (0.0, 0.0, 20.0, 50.0), 0.9)])])
    with pytest.raises(TrackingError, match="annotated_tracks"):
        TrackStage().run(context)


def test_track_failure_is_recorded_on_the_manifest(monkeypatch, tmp_path: Path):
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document())

    class _FakeDetect:
        name = "detect"

        def is_enabled(self, config) -> bool:
            del config
            return True

        def run(self, context) -> StageOutcome:
            _write_detections(
                context.paths.detections,
                [_det(0, [("player", (0.0, 0.0, 20.0, 50.0), 0.9)])],
            )
            return StageOutcome(STATUS_SUCCEEDED, "mocked detect")

    def boom(context, indexes):
        del context, indexes
        raise DetectionError("reader failed")

    config = apply_cli_overrides(RunConfig(), video_path=str(video), save_annotated=True)
    run_dir = tmp_path / "analysis"
    with pytest.raises(StageFailedError, match="annotated_tracks"):
        execute_run(
            config,
            run_dir=run_dir,
            run_id="boom",
            stages=[_FakeDetect(), TrackStage(frame_source_factory=boom)],
        )
    payload = read_json(run_dir / "run_manifest.json")
    assert payload["stages"][0]["status"] == "succeeded"
    assert payload["stages"][1]["status"] == "failed"
    assert "annotated_tracks" in payload["stages"][1]["message"]
