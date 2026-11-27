"""Broadcast shot-cut detection from consecutive frames.

A cut is a jump in the HSV color histogram between two frames (Bhattacharyya
distance). When the frame is missing, the detector reports no cut and keeps
the previous histogram, so a detections-only run does not invent camera cuts.
``min_gap_frames`` suppresses a second cut that arrives too soon after the last
one, which is common when a replay flash lasts only a frame or two.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def as_bgr_image(image: Any) -> np.ndarray | None:
    """Return a uint8 BGR array, or ``None`` when ``image`` is not a frame."""

    if image is None or isinstance(image, (str, bytes)):
        return None
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] < 3 or array.shape[0] < 1 or array.shape[1] < 1:
        return None
    pixels = array[..., :3]
    if pixels.dtype == np.uint8:
        return np.ascontiguousarray(pixels)
    floated = pixels.astype(np.float32, copy=False)
    finite = np.isfinite(floated)
    if not finite.all():
        return None
    peak = float(floated.max()) if floated.size else 0.0
    if peak <= 1.0:
        floated = floated * 255.0
    return np.ascontiguousarray(np.clip(floated, 0.0, 255.0).astype(np.uint8))


def bgr_to_hsv(image: np.ndarray) -> np.ndarray:
    """Convert uint8 BGR to HSV with OpenCV ranges: H 0-179, S and V 0-255.

    Channel order matches ``cv2.VideoCapture`` (blue, green, red). Hue is
    chosen red-first, then green, then blue, which is the usual OpenCV order
    when two channels share the maximum.
    """

    bgr = image.astype(np.float32, copy=False)
    blue, green, red = bgr[..., 0], bgr[..., 1], bgr[..., 2]
    maxc = np.maximum(np.maximum(red, green), blue)
    minc = np.minimum(np.minimum(red, green), blue)
    delta = maxc - minc
    value = maxc
    saturation = np.zeros_like(maxc)
    np.divide(delta * 255.0, maxc, out=saturation, where=maxc > 0)
    hue = np.zeros_like(maxc)
    positive = delta > 0
    red_max = positive & (maxc == red)
    green_max = positive & (maxc == green) & ~red_max
    blue_max = positive & (maxc == blue) & ~red_max & ~green_max
    hue[red_max] = np.mod((green[red_max] - blue[red_max]) / delta[red_max], 6.0)
    hue[green_max] = ((blue[green_max] - red[green_max]) / delta[green_max]) + 2.0
    hue[blue_max] = ((red[blue_max] - green[blue_max]) / delta[blue_max]) + 4.0
    hue = hue * 30.0
    return np.stack(
        (
            np.clip(hue, 0.0, 179.0),
            np.clip(saturation, 0.0, 255.0),
            np.clip(value, 0.0, 255.0),
        ),
        axis=-1,
    )


def frame_color_histogram(image: Any) -> np.ndarray | None:
    """Normalized 16x8 hue-saturation histogram, subsampled for speed.

    Returns ``None`` when ``image`` is not a usable frame. Callers treat that
    as "no evidence of a cut" rather than as a cut.
    """

    bgr = as_bgr_image(image)
    if bgr is None:
        return None
    small = bgr[::4, ::4]
    if small.size == 0:
        return None
    hsv = bgr_to_hsv(small)
    hue = np.clip(hsv[..., 0].astype(np.int32), 0, 179)
    saturation = np.clip(hsv[..., 1].astype(np.int32), 0, 255)
    hue_bin = np.clip(hue * 16 // 180, 0, 15)
    sat_bin = np.clip(saturation * 8 // 256, 0, 7)
    index = (hue_bin * 8 + sat_bin).reshape(-1)
    histogram = np.bincount(index, minlength=128).astype(np.float64)
    total = float(histogram.sum())
    if total <= 0.0:
        return None
    return histogram / total


def bhattacharyya_distance(left: np.ndarray, right: np.ndarray) -> float:
    """Distance in ``[0, 1]``. Identical histograms are 0."""

    coefficient = float(np.sum(np.sqrt(np.clip(left, 0.0, None) * np.clip(right, 0.0, None))))
    coefficient = min(1.0, max(0.0, coefficient))
    return math.sqrt(1.0 - coefficient)


class ShotCutDetector:
    """Flag the first frame of a new camera shot.

    ``observe`` returns ``True`` only for the frame that begins the new shot.
    A ``None`` image does not move the previous histogram and is not a cut.
    """

    def __init__(self, *, hist_thresh: float, min_gap_frames: int) -> None:
        self.hist_thresh = float(hist_thresh)
        self.min_gap_frames = int(min_gap_frames)
        self._previous: np.ndarray | None = None
        self._last_cut_frame: int | None = None
        self.cuts = 0

    def observe(self, frame_idx: int, image: Any) -> bool:
        histogram = frame_color_histogram(image)
        if histogram is None:
            return False
        is_cut = False
        if self._previous is not None:
            distance = bhattacharyya_distance(self._previous, histogram)
            gap_ok = (
                self._last_cut_frame is None
                or frame_idx - self._last_cut_frame >= self.min_gap_frames
            )
            if distance >= self.hist_thresh and gap_ok:
                is_cut = True
                self._last_cut_frame = frame_idx
                self.cuts += 1
        self._previous = histogram
        return is_cut
