"""Player and ball detection without torch, OpenCV, or weight files."""

from __future__ import annotations

import builtins
import json
from dataclasses import replace
from pathlib import Path

import pytest

from football_ai.config import RunConfig, apply_cli_overrides
from football_ai.detection.annotate import ANNOTATED_VIDEO_NAME, Cv2AnnotatedWriter
from football_ai.detection.class_map import compile_class_map, map_class_name
from football_ai.detection.dependencies import ML_INSTALL_HINT, import_cv2, import_torch, import_yolo
from football_ai.detection.device import resolve_inference_runtime
from football_ai.detection.frames import (
    CAP_PROP_POS_FRAMES,
    Cv2FrameReader,
    _windows_short_path,
    open_video_capture,
    plan_frame_refs,
)
from football_ai.detection.stage import DetectStage
from football_ai.detection.types import MappedDetection, VideoFrame, iter_batches
from football_ai.detection.ultralytics_backend import UltralyticsDetector, map_result
from football_ai.detection.weights import resolve_model_reference
from football_ai.errors import ConfigError, DetectionError, MissingDependencyError, StageFailedError
from football_ai.io import read_json, read_jsonl
from football_ai.pipeline import PlaceholderStage, default_stages, execute_run
from football_ai.schemas import STAGE_NAMES, STATUS_NOT_IMPLEMENTED, STATUS_SKIPPED, STATUS_SUCCEEDED, DetectionBox, FrameDetections
from football_ai.video.probe import VideoMetadata
from tests.conftest import ffprobe_document, install_ffprobe_json


class _Rows:
    def __init__(self, data):
        self._data = data

    def tolist(self):
        return self._data


class _Boxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = _Rows(xyxy)
        self.conf = _Rows(conf)
        self.cls = _Rows(cls)


class _Result:
    def __init__(self, names, boxes):
        self.names = names
        self.boxes = boxes


class _FakeCapture:
    def __init__(self, frames: dict[int, object]):
        self.frames = frames
        self.pos = 0
        self.reads: list[int] = []
        self.grabs: list[int] = []
        self.sets: list[tuple[int, int]] = []
        self.released = False

    def set(self, prop, value):
        self.sets.append((int(prop), int(value)))
        self.pos = int(value)
        return True

    def read(self):
        image = self.frames.get(self.pos)
        self.reads.append(self.pos)
        self.pos += 1
        if image is None:
            return False, None
        return True, image

    def grab(self):
        self.grabs.append(self.pos)
        if self.pos not in self.frames:
            return False
        self.pos += 1
        return True

    def release(self):
        self.released = True

    def isOpened(self):
        return True


class _ScriptedCap:
    def __init__(self, opened: bool):
        self._opened = opened
        self.released = False

    def isOpened(self):
        return self._opened

    def release(self):
        self.released = True


class _ScriptedCV2:
    def __init__(self, accept):
        self.accept = accept
        self.paths: list[str] = []
        self.caps: list[_ScriptedCap] = []

    def VideoCapture(self, path):
        self.paths.append(str(path))
        cap = _ScriptedCap(self.accept(str(path)))
        self.caps.append(cap)
        return cap


def _metadata(**overrides) -> VideoMetadata:
    values = dict(
        path=Path("broadcast.mp4"),
        format_name="mp4",
        duration_sec=10.0,
        width=1920,
        height=1080,
        fps=25.0,
        frame_count=250,
        frame_count_estimated=False,
        video_codec="h264",
        audio_codec="aac",
        has_audio=True,
        file_size_bytes=1000,
    )
    values.update(overrides)
    return VideoMetadata(**values)


def _block_ml_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        if name.split(".", 1)[0] in {"torch", "cv2", "ultralytics"}:
            raise ImportError(f"blocked import of {name}")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded)


def test_default_pipeline_runs_detect_track_and_jersey_ocr():
    stages = default_stages()
    assert [stage.name for stage in stages] == list(STAGE_NAMES)
    assert isinstance(stages[0], DetectStage)
    from football_ai.roles.stage import RoleStage
    from football_ai.tracking.stage import TrackStage

    assert isinstance(stages[1], RoleStage)
    assert isinstance(stages[2], TrackStage)
    from football_ai.jersey.stage import JerseyOCRStage

    assert isinstance(stages[3], JerseyOCRStage)
    from football_ai.calibration.stage import CalibrateStage
    from football_ai.metrics.stage import MetricsStage

    assert isinstance(stages[4], CalibrateStage)
    assert isinstance(stages[5], MetricsStage)
    from football_ai.report.stage import ReportStage

    assert isinstance(stages[6], ReportStage)
    from football_ai.quality.stage import QualityStage

    assert isinstance(stages[7], QualityStage)
    from football_ai.export.stage import ExportTracksStage

    assert isinstance(stages[8], ExportTracksStage)


def test_plan_respects_window_stride_and_max_frames():
    metadata = _metadata()
    window = plan_frame_refs(
        metadata,
        start_sec=1.0,
        duration_sec=1.0,
        frame_stride=5,
        max_frames=4,
    )
    assert [ref.index for ref in window] == [25, 30, 35, 40]
    assert window[0].timestamp_sec == pytest.approx(1.0)
    assert window[-1].timestamp_sec == pytest.approx(1.6)

    full = plan_frame_refs(
        metadata,
        start_sec=0.0,
        duration_sec=None,
        frame_stride=2,
        max_frames=3,
    )
    assert [ref.index for ref in full] == [0, 2, 4]

    tail = plan_frame_refs(
        metadata,
        start_sec=8.0,
        duration_sec=5.0,
        frame_stride=1,
        max_frames=None,
    )
    assert tail[0].index == 200
    assert tail[-1].index == 249
    assert len(tail) == 50


def test_iter_batches_streams_without_merging_batches():
    frames = [VideoFrame(index=i, timestamp_sec=i / 25, image=i) for i in range(5)]
    batches = list(iter_batches(frames, 2))
    assert [[frame.index for frame in batch] for batch in batches] == [[0, 1], [2, 3], [4]]
    with pytest.raises(ValueError, match="batch_size"):
        list(iter_batches(frames, 0))


def test_cv2_reader_seeks_grabs_skipped_frames_and_releases():
    metadata = _metadata()
    capture = _FakeCapture({index: object() for index in range(50)})
    reader = Cv2FrameReader(
        metadata,
        start_sec=1.0,
        duration_sec=1.0,
        frame_stride=5,
        max_frames=4,
        opener=lambda path: capture,
    )
    frames = list(reader)
    assert [frame.index for frame in frames] == [25, 30, 35, 40]
    assert capture.sets == [(CAP_PROP_POS_FRAMES, 25)]
    assert capture.reads == [25, 30, 35, 40]
    assert capture.grabs == [26, 27, 28, 29, 31, 32, 33, 34, 36, 37, 38, 39]
    assert capture.released is True


def test_cv2_reader_fails_when_no_frame_can_be_decoded():
    metadata = _metadata()

    class _Empty:
        def set(self, prop, value):
            return True

        def read(self):
            return False, None

        def grab(self):
            return False

        def release(self):
            self.released = True

    empty = _Empty()
    reader = Cv2FrameReader(
        metadata,
        start_sec=0.0,
        duration_sec=0.2,
        frame_stride=1,
        max_frames=2,
        opener=lambda path: empty,
    )
    with pytest.raises(DetectionError, match="could not read any frames"):
        list(reader)
    assert empty.released is True


def test_windows_unicode_path_uses_an_ascii_hard_link(tmp_path: Path):
    video = tmp_path / "中文比赛.mp4"
    video.write_bytes(b"video")
    cv2 = _ScriptedCV2(lambda path: Path(path).name.startswith(".football-ai-"))
    capture = open_video_capture(video, cv2_module=cv2, platform="win32")
    assert cv2.caps[0].released is True
    assert Path(cv2.paths[0]) == video
    assert Path(cv2.paths[1]).name.startswith(".football-ai-")
    assert Path(cv2.paths[1]).is_file()
    capture.release()
    assert list(tmp_path.iterdir()) == [video]


def test_windows_unicode_path_falls_back_to_the_short_path(tmp_path: Path):
    video = tmp_path / "中文比赛.mp4"
    video.write_bytes(b"video")
    short = str(video.with_name("MATCH~1.MP4"))
    cv2 = _ScriptedCV2(lambda path: path == short)

    def refuse_link(src, dst):
        raise OSError("hard links are unavailable")

    capture = open_video_capture(
        video,
        cv2_module=cv2,
        platform="win32",
        link=refuse_link,
        short_path=lambda path: short,
    )
    assert capture.isOpened()
    assert cv2.paths[-1] == short
    assert not any(path.name.startswith(".football-ai-") for path in tmp_path.iterdir())


def test_ascii_open_failure_does_not_create_a_hard_link(tmp_path: Path):
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"video")
    cv2 = _ScriptedCV2(lambda path: False)
    with pytest.raises(DetectionError, match="Could not open video"):
        open_video_capture(video, cv2_module=cv2, platform="win32")
    assert list(tmp_path.iterdir()) == [video]


def test_short_path_helper_is_unused_off_windows(monkeypatch):
    monkeypatch.setattr("football_ai.detection.frames.sys.platform", "linux")
    assert _windows_short_path(Path("中文比赛.mp4")) is None


def test_class_map_keeps_coco_and_custom_football_labels():
    compiled = compile_class_map(RunConfig().detection.class_map)
    assert map_class_name("Person", compiled) == "player"
    assert map_class_name("sports ball", compiled) == "ball"
    assert map_class_name("Sports  Ball", compiled) == "ball"
    assert map_class_name("goalkeeper", compiled) == "goalkeeper"
    assert map_class_name("referee", compiled) == "referee"
    assert map_class_name("car", compiled) is None


def test_ultralytics_backend_maps_classes_and_requests_fp16_on_cuda():
    class _CudaTorch:
        class cuda:
            @staticmethod
            def is_available():
                return True

    class _Model:
        def __init__(self):
            self.kwargs = None

        def predict(self, **kwargs):
            self.kwargs = kwargs
            coco = _Result(
                {0: "person", 2: "car", 32: "sports ball"},
                _Boxes(
                    [[1, 2, 30, 40], [0, 0, 5, 5], [8, 8, 12, 14], [1, 1, 1, 4]],
                    [0.91, 0.8, 0.55, 0.4],
                    [0, 2, 32, 0],
                ),
            )
            custom = _Result(
                ["player", "goalkeeper", "referee", "ball"],
                _Boxes(
                    [[1, 1, 8, 8], [2, 2, 7, 9], [3, 3, 8, 10], [10, 10, 14, 16]],
                    [0.7, 0.6, 0.5, 0.4],
                    [0, 1, 2, 3],
                ),
            )
            return [coco, custom]

    model = _Model()
    config = replace(RunConfig(), runtime=replace(RunConfig().runtime, device="auto", fp16=True))
    images = [object(), object()]
    detector = UltralyticsDetector(
        config,
        yolo_loader=lambda source: model,
        torch_module=_CudaTorch(),
    )
    frames = [
        VideoFrame(index=0, timestamp_sec=0.0, image=images[0]),
        VideoFrame(index=1, timestamp_sec=0.04, image=images[1]),
    ]
    mapped = detector.detect_batch(frames)
    assert detector.device_used == "cuda"
    assert detector.fp16_used is True
    assert model.kwargs["source"] == images
    assert model.kwargs["conf"] == 0.25
    assert model.kwargs["iou"] == 0.45
    assert model.kwargs["imgsz"] == 960
    assert model.kwargs["device"] == "cuda"
    assert model.kwargs["half"] is True
    assert model.kwargs["verbose"] is False
    assert model.kwargs["stream"] is False
    assert [(box.class_id, box.class_name) for box in mapped[0]] == [(0, "player"), (32, "ball")]
    assert mapped[0][0].bbox_xyxy == (1.0, 2.0, 30.0, 40.0)
    assert [(box.class_id, box.class_name) for box in mapped[1]] == [
        (0, "player"),
        (1, "goalkeeper"),
        (2, "referee"),
        (3, "ball"),
    ]


def test_cpu_fallback_disables_fp16_and_cuda_request_fails_closed():
    class _CpuTorch:
        class cuda:
            @staticmethod
            def is_available():
                return False

    class _Model:
        def __init__(self):
            self.kwargs = None

        def predict(self, **kwargs):
            self.kwargs = kwargs
            return [_Result({}, _Boxes([], [], []))]

    config = replace(RunConfig(), runtime=replace(RunConfig().runtime, device="auto", fp16=True))
    detector = UltralyticsDetector(config, yolo_loader=lambda source: _Model(), torch_module=_CpuTorch())
    detector.detect_batch([VideoFrame(0, 0.0, object())])
    assert detector.device_used == "cpu"
    assert detector.fp16_used is False

    forced = replace(RunConfig(), runtime=replace(RunConfig().runtime, device="cpu", fp16=True))
    cpu = resolve_inference_runtime(forced.runtime, cuda_available=True)
    assert cpu.device == "cpu"
    assert cpu.fp16 is False

    cuda = replace(RunConfig(), runtime=replace(RunConfig().runtime, device="cuda"))
    with pytest.raises(DetectionError, match="CUDA is not available"):
        UltralyticsDetector(cuda, yolo_loader=lambda source: _Model(), torch_module=_CpuTorch()).prepare()


def test_cuda_out_of_memory_names_the_vram_budget():
    class _CudaTorch:
        class cuda:
            @staticmethod
            def is_available():
                return True

    class _Model:
        def predict(self, **kwargs):
            raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 GiB")

    config = replace(
        RunConfig(),
        runtime=replace(RunConfig().runtime, device="cuda", fp16=True, max_vram_gb=8.0),
    )
    detector = UltralyticsDetector(config, yolo_loader=lambda source: _Model(), torch_module=_CudaTorch())
    with pytest.raises(DetectionError, match="batch_size"):
        detector.detect_batch([VideoFrame(0, 0.0, object())])


def test_weights_prefer_a_local_file_and_otherwise_keep_the_model_name(tmp_path: Path):
    weights = tmp_path / "weights"
    weights.mkdir()
    local = weights / "yolo11s.pt"
    local.write_bytes(b"not-a-real-weight")
    assert resolve_model_reference("yolo11s.pt", weights) == str(local)

    explicit = tmp_path / "custom.pt"
    explicit.write_bytes(b"custom")
    assert resolve_model_reference(str(explicit), weights) == str(explicit)
    assert resolve_model_reference("custom-football.pt", weights) == "custom-football.pt"
    with pytest.raises(DetectionError, match="empty"):
        resolve_model_reference("  ", weights)


def test_map_result_rejects_mismatched_arrays():
    result = _Result({0: "person"}, _Boxes([[1, 1, 2, 2]], [0.5], []))
    with pytest.raises(DetectionError, match="mismatched"):
        map_result(result, compile_class_map(RunConfig().detection.class_map))


def test_missing_ml_extra_explains_how_to_install(monkeypatch):
    _block_ml_imports(monkeypatch)
    for loader in (import_torch, import_cv2, import_yolo):
        with pytest.raises(MissingDependencyError, match=r"\[ml\]") as caught:
            loader()
        message = str(caught.value)
        assert "pip install" in message
        assert "stages.detect" in message
        assert ML_INSTALL_HINT in message


def test_frame_detection_schema_and_invalid_boxes():
    record = FrameDetections(
        frame_idx=25,
        timestamp_sec=1,
        detections=(
            DetectionBox(bbox_xyxy=(1, 2, 10, 20), confidence=0.5, class_id=0, class_name=" player "),
        ),
    )
    payload = record.to_dict()
    assert set(payload) == {"frame_idx", "timestamp_sec", "detections"}
    assert set(payload["detections"][0]) == {"bbox_xyxy", "confidence", "class_id", "class_name"}
    assert payload["detections"][0]["class_name"] == "player"
    assert payload["detections"][0]["bbox_xyxy"] == [1.0, 2.0, 10.0, 20.0]
    with pytest.raises(ValueError, match="positive width"):
        DetectionBox((5, 0, 5, 2), 0.2, 1, "ball")
    with pytest.raises(ValueError, match="class_name"):
        DetectionBox((0, 0, 1, 1), 0.2, 1, " ")


def test_annotated_writer_draws_boxes_and_releases():
    class _Image:
        shape = (240, 320, 3)

        def copy(self):
            return self

    class _Writer:
        def __init__(self):
            self.frames = []
            self.released = False
            self.opened = True

        def write(self, image):
            self.frames.append(image)

        def isOpened(self):
            return self.opened

        def release(self):
            self.released = True

    class _CV2:
        FONT_HERSHEY_SIMPLEX = 0
        LINE_AA = 16

        def __init__(self, writer):
            self.writer = writer
            self.args = None
            self.rectangles = []
            self.texts = []

        def VideoWriter_fourcc(self, *code):
            return "".join(code)

        def VideoWriter(self, path, fourcc, fps, size):
            self.args = (path, fourcc, fps, size)
            return self.writer

        def rectangle(self, image, p1, p2, color, thickness):
            self.rectangles.append((p1, p2, color, thickness))

        def putText(self, image, text, org, font, scale, color, thickness, line_type):
            self.texts.append(text)

    writer = _Writer()
    cv2 = _CV2(writer)
    annotated = Cv2AnnotatedWriter(
        Path("annotated_detections.mp4"),
        fps=12.5,
        width=10,
        height=10,
        cv2_module=cv2,
    )
    frame = VideoFrame(index=4, timestamp_sec=0.16, image=_Image())
    box = MappedDetection(
        bbox_xyxy=(1.2, 3.4, 8.6, 9.1),
        confidence=0.876,
        class_id=32,
        class_name="ball",
    )
    annotated.write(frame, [box])
    annotated.close()
    assert writer.released is True
    assert writer.frames == [frame.image]
    assert cv2.args[1] == "mp4v"
    assert cv2.args[2] == pytest.approx(12.5)
    assert cv2.args[3] == (320, 240)
    assert cv2.rectangles[0][0] == (1, 3)
    assert cv2.rectangles[0][1] == (9, 9)
    assert cv2.texts == ["ball 0.88"]


class _RecordingWriter:
    def __init__(self, path: Path):
        self.path = path
        self.indexes: list[int] = []
        self.closed = False

    def write(self, frame, detections):
        self.indexes.append(frame.index)

    def close(self):
        self.closed = True
        self.path.write_bytes(b"preview")


class _BatchDetector:
    def __init__(self):
        self.batches: list[list[int]] = []
        self.model_name = "yolo11s.pt"
        self.device_used = "cpu"
        self.fp16_used = False

    def detect_batch(self, frames):
        self.batches.append([frame.index for frame in frames])
        output = []
        for frame in frames:
            if frame.index == 25:
                output.append(
                    [
                        MappedDetection((10, 20, 40, 80), 0.9, 0, "player"),
                        MappedDetection((100, 110, 112, 122), 0.6, 32, "ball"),
                    ]
                )
            elif frame.index == 30:
                output.append([MappedDetection((1, 2, 3, 4), 0.5, 0, "player")])
            elif frame.index == 40:
                output.append([MappedDetection((5, 6, 15, 26), 0.7, 1, "goalkeeper")])
            else:
                output.append([])
        return output


def test_detect_stage_streams_window_into_jsonl_and_manifest(monkeypatch, tmp_path: Path):
    video = tmp_path / "中文比赛.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document())
    capture = _FakeCapture({index: object() for index in range(80)})
    opened: list[Path] = []

    def opener(path):
        opened.append(Path(path))
        return capture

    def frame_source(context):
        return Cv2FrameReader(
            context.metadata,
            start_sec=context.window.effective_start_sec,
            duration_sec=context.window.effective_duration_sec,
            frame_stride=context.config.detection.frame_stride,
            max_frames=context.config.detection.max_frames,
            opener=opener,
        )

    detector = _BatchDetector()
    writers: list[_RecordingWriter] = []

    def writer_factory(context):
        writer = _RecordingWriter(context.paths.root / ANNOTATED_VIDEO_NAME)
        writers.append(writer)
        return writer

    stage = DetectStage(
        detector_factory=lambda config: detector,
        frame_source_factory=frame_source,
        annotated_writer_factory=writer_factory,
    )
    config = apply_cli_overrides(
        RunConfig(),
        video_path=str(video),
        start_sec=1.0,
        duration_sec=1.0,
    )
    config = replace(
        config,
        detection=replace(
            config.detection,
            frame_stride=5,
            max_frames=4,
            batch_size=3,
            save_annotated_video=True,
        ),
    )
    run_dir = tmp_path / "run"
    manifest = execute_run(
        config,
        run_dir=run_dir,
        run_id="detect-run",
        stages=[stage] + [PlaceholderStage(name) for name in STAGE_NAMES if name != "detect"],
    )
    assert opened[0].name == "中文比赛.mp4"
    assert detector.batches == [[25, 30, 35], [40]]
    assert writers[0].closed is True
    assert writers[0].indexes == [25, 30, 35, 40]
    assert (run_dir / ANNOTATED_VIDEO_NAME).is_file()
    assert (run_dir / "tracks.jsonl").read_text(encoding="utf-8") == ""

    rows = read_jsonl(run_dir / "detections.jsonl")
    assert [row["frame_idx"] for row in rows] == [25, 30, 35, 40]
    assert rows[0]["timestamp_sec"] == pytest.approx(1.0)
    assert rows[2]["detections"] == []
    assert rows[0]["detections"][0] == {
        "bbox_xyxy": [10.0, 20.0, 40.0, 80.0],
        "confidence": 0.9,
        "class_id": 0,
        "class_name": "player",
    }
    assert rows[0]["detections"][1]["class_name"] == "ball"
    text = (run_dir / "detections.jsonl").read_text(encoding="utf-8")
    assert text.endswith("\n")
    json.loads(text.splitlines()[0])

    detect = manifest.stages[0]
    assert detect.status == STATUS_SUCCEEDED
    assert detect.metrics is not None
    assert detect.metrics["frames_processed"] == 4
    assert detect.metrics["total_detections"] == 4
    assert detect.metrics["detections_by_class"] == {"ball": 1, "goalkeeper": 1, "player": 2}
    assert detect.metrics["device_used"] == "cpu"
    assert detect.metrics["fp16_used"] is False
    assert detect.metrics["model"] == "yolo11s.pt"
    assert detect.metrics["annotated_video"] == ANNOTATED_VIDEO_NAME
    assert detect.metrics["elapsed_sec"] == detect.elapsed_sec
    assert "completed" in detect.message
    assert [stage.status for stage in manifest.stages[1:]] == [STATUS_NOT_IMPLEMENTED] * (
        len(STAGE_NAMES) - 1
    )

    on_disk = read_json(run_dir / "run_manifest.json")
    assert on_disk["stages"][0]["metrics"]["frames_processed"] == 4
    assert on_disk["stages"][0]["metrics"]["elapsed_sec"] == on_disk["stages"][0]["elapsed_sec"]
    assert on_disk["video_path"].endswith("中文比赛.mp4")


def test_annotated_writer_is_skipped_when_disabled(monkeypatch, tmp_path: Path):
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document())

    def writer_factory(context):
        raise AssertionError("annotated writer should not be created")

    stage = DetectStage(
        detector_factory=lambda config: _BatchDetector(),
        frame_source_factory=lambda context: [
            VideoFrame(index=0, timestamp_sec=0.0, image=object()),
        ],
        annotated_writer_factory=writer_factory,
    )
    config = apply_cli_overrides(RunConfig(), video_path=str(video))
    run_dir = tmp_path / "run"
    manifest = execute_run(config, run_dir=run_dir, run_id="plain-run", stages=[stage])
    assert manifest.stages[0].metrics["annotated_video"] is None
    assert not (run_dir / ANNOTATED_VIDEO_NAME).exists()
    assert read_jsonl(run_dir / "detections.jsonl")[0]["frame_idx"] == 0


def test_disabled_detect_does_not_construct_a_detector(monkeypatch, tmp_path: Path):
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document())

    def boom(config):
        raise AssertionError("detector should not be built when detect is disabled")

    config = replace(
        apply_cli_overrides(RunConfig(), video_path=str(video)),
        stages=replace(RunConfig().stages, detect=False),
    )
    manifest = execute_run(
        config,
        run_dir=tmp_path / "run",
        run_id="skip-detect",
        stages=[DetectStage(detector_factory=boom)],
    )
    assert manifest.stages[0].status == STATUS_SKIPPED
    assert (tmp_path / "run" / "detections.jsonl").read_text(encoding="utf-8") == ""


def test_missing_ml_extra_fails_the_detect_stage(monkeypatch, tmp_path: Path):
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video")
    install_ffprobe_json(monkeypatch, ffprobe_document())
    _block_ml_imports(monkeypatch)
    config = apply_cli_overrides(RunConfig(), video_path=str(video))
    run_dir = tmp_path / "run"
    with pytest.raises(StageFailedError, match=r"\[ml\]"):
        execute_run(config, run_dir=run_dir, run_id="missing-ml", stages=[DetectStage()])
    payload = read_json(run_dir / "run_manifest.json")
    assert payload["stages"][0]["status"] == "failed"
    assert "pip install" in payload["stages"][0]["message"]
    assert ".[ml]" in payload["stages"][0]["message"]
    assert payload["stages"][0]["name"] == "detect"


def test_detection_config_rejects_a_non_positive_imgsz(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text("detection:\n  imgsz: 16\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="imgsz"):
        from football_ai.config import load_config

        load_config(path)
