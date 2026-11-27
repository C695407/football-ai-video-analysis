"""Optional preview with canonical player keys burned onto the frame.

The writer is created only when ``jersey_ocr.save_annotated_video`` is true.
It opens ``cv2`` lazily and writes ``annotated_identities.mp4``. The file name
is ASCII. A player box is labeled with its ``player_key`` (``T0-#10``,
``T?-#10``, or ``E3``). The ball keeps its class name.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from football_ai.errors import JerseyOCRError

ANNOTATED_IDENTITIES_NAME = "annotated_identities.mp4"

_TEAM_COLORS_BGR: dict[int, tuple[int, int, int]] = {
    0: (36, 36, 220),
    1: (220, 96, 36),
}
_BALL_COLOR_BGR = (40, 140, 255)
_REFEREE_COLOR_BGR = (0, 200, 220)
_UNKNOWN_COLOR_BGR = (180, 180, 180)


class Cv2IdentityWriter:
    """Draw player keys onto frames and append them to an MP4 file."""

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
            raise JerseyOCRError(f"Annotated identity video fps must be > 0, got {fps}.")
        if width < 1 or height < 1:
            raise JerseyOCRError(
                f"Annotated identity video size must be positive, got {width}x{height}."
            )
        self._path = Path(path)
        self._fps = float(fps)
        self._width = int(width)
        self._height = int(height)
        self._cv2 = cv2_module
        self._writer: Any | None = None

    def write(self, frame: Any, tracks: Sequence[Any], shot_id: int) -> None:
        image = _copy_image(frame.image)
        cv2 = self._ensure_cv2()
        if self._writer is None:
            self._writer = self._open_writer(cv2, image)
        cv2.putText(
            image,
            f"shot {shot_id}",
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        for track in tracks:
            x1, y1, x2, y2 = (int(round(value)) for value in track.bbox_xyxy)
            color = _color_for(track)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            label = _label_for(track)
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
            raise JerseyOCRError(
                f"Could not create the annotated identity video: {self._path}. "
                "The run directory must be writable. The preview uses the mp4v codec."
            )
        return writer


def _label_for(track: Any) -> str:
    player_key = getattr(track, "player_key", None)
    if isinstance(player_key, str) and player_key.strip():
        return player_key.strip()
    class_name = getattr(track, "class_name", "")
    if isinstance(class_name, str) and class_name.strip():
        return class_name.strip()
    return "track"


def _color_for(track: Any) -> tuple[int, int, int]:
    class_name = getattr(track, "class_name", "")
    if class_name == "ball":
        return _BALL_COLOR_BGR
    if class_name == "referee":
        return _REFEREE_COLOR_BGR
    team_id = getattr(track, "team_id", None)
    if isinstance(team_id, int) and team_id in _TEAM_COLORS_BGR:
        return _TEAM_COLORS_BGR[team_id]
    return _UNKNOWN_COLOR_BGR


def _copy_image(image: Any) -> Any:
    copy = getattr(image, "copy", None)
    if not callable(copy):
        raise JerseyOCRError(
            "Annotated identity video requires frames that can be copied. "
            "The OpenCV reader returns arrays; a custom frame source must too "
            "when jersey_ocr.save_annotated_video is true."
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
