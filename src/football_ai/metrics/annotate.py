"""Optional top-down preview of meter positions.

``annotated_pitch.mp4`` is written only when ``metrics.save_annotated_video``
is true. Encoding uses OpenCV, imported lazily. The diagram itself is the
pitch plane in meters, not the broadcast pixels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from football_ai.calibration.pitch import pitch_model
from football_ai.errors import MetricsError
from football_ai.metrics.heatmap import colorize

ANNOTATED_PITCH_NAME = "annotated_pitch.mp4"

_TEAM_COLORS_BGR = {
    0: (36, 36, 220),
    1: (220, 96, 36),
    None: (230, 230, 230),
}


class Cv2PitchWriter:
    """Draw one dot per calibrated player on a repeated pitch diagram."""

    def __init__(
        self,
        path: str | Path,
        *,
        fps: float,
        length_m: float,
        width_m: float,
        cv2_module: Any | None = None,
    ) -> None:
        if fps <= 0:
            raise MetricsError(f"Annotated pitch video fps must be > 0, got {fps}.")
        self._path = Path(path)
        self._fps = float(fps)
        self._length_m = float(length_m)
        self._width_m = float(width_m)
        self._cv2 = cv2_module
        self._writer: Any | None = None
        model = pitch_model(self._length_m, self._width_m)
        diagram = colorize(np.zeros((68, 105), dtype=np.int32), 0.0, model)
        diagram = diagram[:, :, ::-1]
        self._canvas = np.repeat(np.repeat(diagram, 4, axis=0), 4, axis=1)

    def write(self, dots: Sequence[tuple[float, float, int | None]]) -> None:
        cv2 = self._ensure_cv2()
        frame = self._canvas.copy()
        if self._writer is None:
            self._writer = self._open_writer(cv2, frame)
        height, width = frame.shape[:2]
        for x_m, y_m, team_id in dots:
            if not np.isfinite(x_m) or not np.isfinite(y_m):
                continue
            col = int(round(x_m / self._length_m * (width - 1)))
            row = int(round((1.0 - y_m / self._width_m) * (height - 1)))
            if 0 <= row < height and 0 <= col < width:
                color = _TEAM_COLORS_BGR.get(team_id, _TEAM_COLORS_BGR[None])
                cv2.circle(frame, (col, row), 4, color, -1)
        self._writer.write(frame)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def _ensure_cv2(self) -> Any:
        if self._cv2 is None:
            from football_ai.detection.dependencies import import_cv2

            self._cv2 = import_cv2()
        return self._cv2

    def _open_writer(self, cv2: Any, image: np.ndarray) -> Any:
        height, width = image.shape[:2]
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(self._path), fourcc, self._fps, (width, height))
        if not writer.isOpened():
            raise MetricsError(f"Could not open {self._path} for the pitch preview.")
        return writer
