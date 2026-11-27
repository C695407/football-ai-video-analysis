"""Pluggable jersey-digit readers.

``JerseyOCRBackend.read`` returns ``(number, confidence, raw_text)``. ``number``
is ``None`` when the crop does not contain a jersey digit. Callers must not
replace that with a guess.

``RapidOCRBackend`` lazy-imports ``rapidocr_onnxruntime`` (Apache-2.0). The
base install and the unit tests do not import it and do not download its ONNX
models. ``NoOpOCRBackend`` is the fast path for a dry run. A later PARSeq
recognizer, or a personal non-commercial wrapper around another jersey model,
implements the same protocol. This module does not copy either of those
projects.
"""

from __future__ import annotations

import math
import re
from typing import Any, Protocol, Sequence

from football_ai.errors import JerseyOCRError, MissingOCRDependencyError

_DIGIT_RUN = re.compile(r"\d+")

OCR_INSTALL_HINT = (
    'Jersey OCR backend "rapidocr" needs the optional OCR extra. '
    'Install it with: pip install -e ".[ocr]" '
    "(package: rapidocr-onnxruntime). "
    "The base install leaves it out so unit tests run without downloading OCR models or using a GPU. "
    'Set jersey_ocr.backend to "noop" for a run that writes identities without reading shirt numbers.'
)


class JerseyOCRBackend(Protocol):
    """One torso crop in, one jersey digit decision out.

    ``number`` is an integer in the configured jersey range, or ``None``.
    ``confidence`` is in ``[0, 1]``. ``raw_text`` is the recognizer text, which
    may be empty.
    """

    def read(self, image: Any) -> tuple[int | None, float, str]:
        """Read digits from one torso crop."""


def parse_jersey_text(text: str, *, min_number: int = 1, max_number: int = 99) -> int | None:
    """Return the only jersey number in ``text``, or ``None``.

    A value outside ``[min_number, max_number]``, a 3-digit run, and a string
    that contains two different jersey numbers are all rejected. ``0`` and
    ``00`` are not jersey numbers. ``07`` is ``7``.
    """

    if not isinstance(text, str):
        return None
    runs = _DIGIT_RUN.findall(text)
    if not runs:
        return None
    values: list[int] = []
    for run in runs:
        if len(run) >= 3:
            continue
        value = int(run)
        if value < min_number or value > max_number:
            continue
        values.append(value)
    unique = set(values)
    if len(unique) != 1:
        return None
    return values[0]


def interpret_ocr_items(
    items: Sequence[tuple[str, float]],
    *,
    min_number: int = 1,
    max_number: int = 99,
) -> tuple[int | None, float, str]:
    """Turn OCR text/score pairs into one jersey number.

    A single token such as ``10`` or ``No. 8`` is parsed directly. Two
    single-digit boxes in reading order are joined (``1`` then ``0`` becomes
    ``10``). Three or more digits, a bare ``0``, and two different numbers are
    rejected. The returned confidence is the weakest score that supported the
    joined pair, or the strongest score of the winning token.
    """

    raw_text = " ".join(text.strip() for text, _score in items if str(text).strip()).strip()
    runs: list[tuple[str, float]] = []
    for text, score in items:
        for run in _DIGIT_RUN.findall(str(text)):
            runs.append((run, float(score)))
    runs = [(run, score) for run, score in runs if len(run) < 3]
    if not runs:
        return None, 0.0, raw_text
    if len(runs) == 2 and all(len(run) == 1 for run, _score in runs):
        joined = runs[0][0] + runs[1][0]
        value = int(joined)
        if min_number <= value <= max_number:
            return value, min(score for _run, score in runs), raw_text
        return None, 0.0, raw_text
    accepted: list[tuple[int, float]] = []
    for run, score in runs:
        value = int(run)
        if min_number <= value <= max_number:
            accepted.append((value, score))
    if not accepted:
        return None, 0.0, raw_text
    distinct = {value for value, _score in accepted}
    if len(distinct) != 1:
        return None, 0.0, raw_text
    number = accepted[0][0]
    confidence = max(score for value, score in accepted if value == number)
    return number, confidence, raw_text


def normalize_read(value: object) -> tuple[int | None, float, str]:
    """Coerce a backend return value into ``(number, confidence, raw_text)``.

    A non-integer number becomes ``None`` rather than a fabricated digit.
    Confidence is clipped into ``[0, 1]``. Scores reported on a 0–100 scale
    are converted when they are greater than 1.
    """

    if not isinstance(value, tuple) or len(value) != 3:
        return None, 0.0, ""
    number, confidence, raw = value
    parsed: int | None
    if number is None or isinstance(number, bool):
        parsed = None
    elif isinstance(number, int):
        parsed = number
    elif isinstance(number, float) and math.isfinite(number) and number.is_integer():
        parsed = int(number)
    else:
        parsed = None
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        score = 0.0
    else:
        score = float(confidence)
        if not math.isfinite(score):
            score = 0.0
        elif score > 1.0:
            score = score / 100.0 if score <= 100.0 else 1.0
        score = min(1.0, max(0.0, score))
    text = raw.strip() if isinstance(raw, str) else ""
    return parsed, score, text


class NoOpOCRBackend:
    """Return no digit. Used for dry runs and tests that must not load a model."""

    name = "noop"

    def read(self, image: Any) -> tuple[int | None, float, str]:
        del image
        return None, 0.0, ""


class RapidOCRBackend:
    """Read jersey digits with RapidOCR.

    The ``rapidocr_onnxruntime`` import happens on the first ``read`` call.
    ``engine_factory`` lets tests supply a fake engine. The real factory
    raises :class:`MissingOCRDependencyError` with install instructions when
    the optional extra is absent. Model files stay in the library cache and
    are never written into this repository.
    """

    name = "rapidocr"

    def __init__(
        self,
        *,
        min_number: int = 1,
        max_number: int = 99,
        engine_factory: Any | None = None,
    ) -> None:
        self.min_number = int(min_number)
        self.max_number = int(max_number)
        self._engine_factory = engine_factory or _load_rapidocr
        self._engine: Any | None = None

    def read(self, image: Any) -> tuple[int | None, float, str]:
        if self._engine is None:
            self._engine = self._engine_factory()
        raw = self._engine(image)
        items = _ocr_items(raw)
        number, confidence, text = interpret_ocr_items(
            items,
            min_number=self.min_number,
            max_number=self.max_number,
        )
        return number, confidence, text


def build_ocr_backend(backend: str, *, min_number: int, max_number: int) -> JerseyOCRBackend:
    """Construct the configured reader. Unknown names are rejected."""

    if backend == "noop":
        return NoOpOCRBackend()
    if backend == "rapidocr":
        return RapidOCRBackend(min_number=min_number, max_number=max_number)
    raise JerseyOCRError(
        f"jersey_ocr.backend {backend!r} is not built in. "
        "Use rapidocr or noop, or pass a JerseyOCRBackend implementation. "
        "PARSeq and other recognizers plug in through that protocol."
    )


def _load_rapidocr() -> Any:
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as exc:
        raise MissingOCRDependencyError(
            "rapidocr-onnxruntime is not installed, so jersey digits cannot be read. "
            + OCR_INSTALL_HINT
        ) from exc
    return RapidOCR()


def _ocr_items(raw: Any) -> list[tuple[str, float]]:
    """Normalize RapidOCR's tuple return and the newer output object."""

    payload = raw
    if isinstance(raw, tuple) and len(raw) == 2:
        payload = raw[0]
    if payload is None:
        return []
    txts = getattr(payload, "txts", None)
    scores = getattr(payload, "scores", None)
    if txts is not None:
        score_list = list(scores or ())
        items: list[tuple[str, float]] = []
        for index, text in enumerate(txts):
            score = float(score_list[index]) if index < len(score_list) else 0.0
            items.append((str(text), score))
        return items
    if not isinstance(payload, list):
        return []
    items = []
    for entry in payload:
        if isinstance(entry, (list, tuple)) and len(entry) >= 3:
            items.append((str(entry[1]), float(entry[2])))
    return items
