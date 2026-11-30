"""Optional broadcast preview with projected meter labels.

Created only when ``calibration.save_annotated_video`` is true. ``cv2`` is
imported lazily. The file name is ASCII: ``annotated_calibration.mp4``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from football_ai.errors import CalibrationError

ANNOTATED_CALIBRATION_NAME = "annotated_calibration.mp4"


class Cv2CalibrationWriter:
    """Draw each foot point and its pitch meters onto the broadcast frame."""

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
            raise CalibrationError(f"Annotated calibration video fps must be > 0, got {fps}.")
        if width < 1 or height < 1:
            raise CalibrationError(
                f"Annotated calibration video size must be positive, got {width}x{height}."
            )
        self._path = Path(path)
        self._fps = float(fps)
        self._width = int(width)
        self._height = int(height)
        self._cv2 = cv2_module
        self._writer: Any | None = None

    def write(self, frame: Any, tracks: Sequence[dict[str, Any]]) -> None:
        image = np_copy(getattr(frame, "image", frame))
        cv2 = self._ensure_cv2()
        if self._writer is None:
            self._writer = self._open_writer(cv2, image)
        for track in tracks:
            box = track.get("bbox_xyxy")
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            foot_x = int(round((float(box[0]) + float(box[2])) / 2.0))
            foot_y = int(round(float(box[3])))
            x_m = track.get("pitch_x_m")
            y_m = track.get("pitch_y_m")
            if isinstance(x_m, (int, float)) and isinstance(y_m, (int, float)) and not isinstance(x_m, bool):
                label = f"{float(x_m):.1f},{float(y_m):.1f}m"
                color = (255, 255, 255)
            else:
                label = "uncalibrated"
                color = (40, 40, 220)
            cv2.circle(image, (foot_x, foot_y), 4, color, -1)
            cv2.putText(
                image,
                label,
                (foot_x + 6, max(16, foot_y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
        self._writer.write(image)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def _ensure_cv2(self) -> Any:
        if self._cv2 is None:
            from football_ai.detection.dependencies import import_cv2

            self._cv2 = import_cv2()
        return self._cv2

    def _open_writer(self, cv2: Any, image: Any) -> Any:
        height, width = image.shape[:2]
        if width != self._width or height != self._height:
            raise CalibrationError(
                "Annotated calibration frames do not match the probed video size "
                f"({self._width}x{self._height}); got {width}x{height}."
            )
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(self._path), fourcc, self._fps, (self._width, self._height))
        if not writer.isOpened():
            raise CalibrationError(f"Could not open {self._path} for the calibration preview.")
        return writer


def np_copy(image: Any) -> Any:
    import numpy as np

    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] < 3:
        raise CalibrationError("Annotated calibration frames must be color images.")
    return np.ascontiguousarray(array[:, :, :3].copy())
