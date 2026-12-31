"""Optional preview video with detection boxes burned in.

The writer is created only when ``detection.save_annotated_video`` is true.
It opens ``cv2`` lazily and writes ``annotated_detections.mp4`` in the run
directory. The output filename is ASCII. Frames are drawn and released one
batch at a time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from football_ai.detection.types import MappedDetection, VideoFrame
from football_ai.errors import DetectionError

ANNOTATED_VIDEO_NAME = "annotated_detections.mp4"

_CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "player": (40, 180, 40),
    "goalkeeper": (200, 120, 20),
    "referee": (0, 200, 220),
    "staff": (160, 160, 160),
    "ball": (40, 140, 255),
}


class Cv2AnnotatedWriter:
    """Draw mapped boxes onto frames and append them to an MP4 file."""

    def __init__(
        self,
        path: str | Path,
        *,
        fps: float,
        width: int,
        height: int,
        cv2_module: Any | None = None,
    ) -> None:
        if fps <= 0:
            raise DetectionError(f"Annotated video fps must be > 0, got {fps}.")
        if width < 1 or height < 1:
            raise DetectionError(
                f"Annotated video size must be positive, got {width}x{height}."
            )
        self._path = Path(path)
        self._fps = float(fps)
        self._width = int(width)
        self._height = int(height)
        self._cv2 = cv2_module
        self._writer: Any | None = None

    def write(self, frame: VideoFrame, detections: Sequence[MappedDetection]) -> None:
        image = _copy_image(frame.image)
        cv2 = self._ensure_cv2()
        if self._writer is None:
            self._writer = self._open_writer(cv2, image)
        for detection in detections:
            x1, y1, x2, y2 = (int(round(value)) for value in detection.bbox_xyxy)
            color = _CLASS_COLORS_BGR.get(detection.class_name, (255, 255, 255))
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            label = f"{detection.class_name} {detection.confidence:.2f}"
            origin_y = y1 - 6 if y1 - 6 > 12 else y1 + 16
            cv2.putText(
                image,
                label,
                (x1, origin_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
        self._writer.write(image)

    def close(self) -> None:
        if self._writer is None:
            return
        release = getattr(self._writer, "release", None)
        self._writer = None
        if callable(release):
            release()

    def _ensure_cv2(self) -> Any:
        if self._cv2 is None:
            from football_ai.detection.dependencies import import_cv2

            self._cv2 = import_cv2()
        return self._cv2

    def _open_writer(self, cv2: Any, image: Any) -> Any:
        width, height = _image_size(image, self._width, self._height)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(self._path), fourcc, self._fps, (width, height))
        is_opened = getattr(writer, "isOpened", None)
        if callable(is_opened) and not is_opened():
            raise DetectionError(
                f"Could not create the annotated preview video: {self._path}. "
                "The run directory must be writable. The preview uses the mp4v codec."
            )
        return writer


def _copy_image(image: Any) -> Any:
    copy = getattr(image, "copy", None)
    if not callable(copy):
        raise DetectionError(
            "Annotated video requires frames that can be copied. "
            "The OpenCV reader returns arrays; a custom frame source must too "
            "when detection.save_annotated_video is true."
        )
    return copy()


def _image_size(image: Any, fallback_width: int, fallback_height: int) -> tuple[int, int]:
    shape = getattr(image, "shape", None)
    if shape is not None and len(shape) >= 2:
        height = int(shape[0])
        width = int(shape[1])
        if width > 0 and height > 0:
            return width, height
    return fallback_width, fallback_height
