"""Savitzky-Golay smoothing with NumPy.

SciPy is not a dependency. Each output sample is the polynomial fit of an
odd window centered on that sample as far as the track allows. A track
shorter than ``window`` uses the longest odd length that still exceeds the
polynomial order. Fewer than three samples, or a window that cannot hold the
polynomial, are returned unchanged.
"""

from __future__ import annotations

import numpy as np


def smooth_series(values: np.ndarray, window: int, polyorder: int) -> np.ndarray:
    """Smooth one 1D series. The result has the same length as ``values``."""

    series = np.asarray(values, dtype=np.float64)
    fitted = _usable_window(len(series), window, polyorder)
    if fitted is None:
        return series.copy()
    half = fitted // 2
    abscissa = np.arange(fitted, dtype=np.float64)
    smoothed = np.empty(len(series), dtype=np.float64)
    for index in range(len(series)):
        start = min(max(0, index - half), len(series) - fitted)
        segment = series[start : start + fitted]
        coefficients = np.polyfit(abscissa, segment, polyorder)
        smoothed[index] = float(np.polyval(coefficients, index - start))
    return smoothed


def _usable_window(length: int, window: int, polyorder: int) -> int | None:
    if length < 3 or polyorder < 1:
        return None
    largest = min(window, length)
    if largest % 2 == 0:
        largest -= 1
    if largest < polyorder + 1 or largest < 3:
        return None
    return largest
