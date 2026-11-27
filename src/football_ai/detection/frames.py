"""Plan and decode the frames a detection run will score.

Planning uses the probed frame rate and does not decode pixels. Decoding uses
``cv2.VideoCapture``, imported only when a capture is opened. Frames are
yielded one at a time so a full match is never resident in memory.

On Windows, OpenCV's default open path cannot represent characters outside
the ANSI code page. A non-ASCII path that fails to open is retried through
an ASCII hard link in the same directory (no copy of the media) and then
through the Windows 8.3 short path when one exists.
"""

from __future__ import annotations

import os
import sys
import uuid
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

from football_ai.errors import DetectionError
from football_ai.video.frames import FrameRef, frame_span
from football_ai.video.probe import VideoMetadata

# cv2.CAP_PROP_POS_FRAMES. Literal so planning tests do not import cv2.
CAP_PROP_POS_FRAMES = 1

LinkFunc = Callable[[Path, Path], None]
ShortPathFunc = Callable[[Path], str | None]
Opener = Callable[[Path], Any]


def plan_frame_refs(
    metadata: VideoMetadata,
    *,
    start_sec: float,
    duration_sec: float | None,
    frame_stride: int,
    max_frames: int | None,
) -> list[FrameRef]:
    """Return the source frames inside the analysis window, after stride and cap.

    Indexes match :func:`football_ai.video.frames.frame_span`. ``max_frames``
    limits how many of those indexes are kept, in order. ``None`` keeps the
    whole window.
    """

    if isinstance(frame_stride, bool) or not isinstance(frame_stride, int) or frame_stride < 1:
        raise DetectionError(
            f"detection.frame_stride must be an integer >= 1, got {frame_stride!r}."
        )
    if max_frames is not None and (
        isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1
    ):
        raise DetectionError(
            f"detection.max_frames must be an integer >= 1 or null, got {max_frames!r}."
        )
    start, end = frame_span(metadata, start_sec=start_sec, duration_sec=duration_sec)
    selected: list[FrameRef] = []
    for index in range(start, end, frame_stride):
        selected.append(FrameRef(index=index, timestamp_sec=index / metadata.fps))
        if max_frames is not None and len(selected) >= max_frames:
            break
    return selected


def iter_planned_frames(
    capture: Any,
    plan: Sequence[FrameRef],
    *,
    pos_frames_prop: int = CAP_PROP_POS_FRAMES,
) -> Iterator[tuple[FrameRef, Any]]:
    """Seek to the first planned frame and decode only the frames in ``plan``.

    Frames that stride skips are advanced with ``grab`` so they are not
    decoded into images. Iteration stops if the capture ends early.
    """

    if not plan:
        return
    capture.set(pos_frames_prop, plan[0].index)
    expected = plan[0].index
    for ref in plan:
        while expected < ref.index:
            if not capture.grab():
                return
            expected += 1
        ok, image = capture.read()
        if not ok or image is None:
            return
        expected += 1
        yield ref, image


class Cv2FrameReader:
    """Stream planned frames from a video via OpenCV.

    The capture is opened on iteration and released when the iterator finishes
    or is closed. Pass ``opener`` in tests to avoid a real ``cv2`` install.
    """

    def __init__(
        self,
        metadata: VideoMetadata,
        *,
        start_sec: float,
        duration_sec: float | None,
        frame_stride: int,
        max_frames: int | None,
        opener: Opener | None = None,
        cv2_module: Any | None = None,
    ) -> None:
        self._metadata = metadata
        self._plan = plan_frame_refs(
            metadata,
            start_sec=start_sec,
            duration_sec=duration_sec,
            frame_stride=frame_stride,
            max_frames=max_frames,
        )
        self._opener = opener
        self._cv2_module = cv2_module

    def __iter__(self) -> Iterator[Any]:
        from football_ai.detection.types import VideoFrame

        if not self._plan:
            return
        prop = CAP_PROP_POS_FRAMES
        cv2_module = self._cv2_module
        if cv2_module is None and self._opener is None:
            from football_ai.detection.dependencies import import_cv2

            cv2_module = import_cv2()
        if cv2_module is not None:
            prop = int(getattr(cv2_module, "CAP_PROP_POS_FRAMES", CAP_PROP_POS_FRAMES))
        opener = self._opener or open_video_capture
        capture = opener(self._metadata.path)
        produced = 0
        try:
            for ref, image in iter_planned_frames(capture, self._plan, pos_frames_prop=prop):
                produced += 1
                yield VideoFrame(index=ref.index, timestamp_sec=ref.timestamp_sec, image=image)
        finally:
            release = getattr(capture, "release", None)
            if callable(release):
                release()
        if produced == 0:
            raise DetectionError(
                f"OpenCV could not read any frames from {self._metadata.path}. "
                "The file was probed, but VideoCapture returned no image. "
                "Confirm the codec is supported by this OpenCV build. "
                "On Windows, a non-ASCII path is opened through an ASCII hard link "
                "when VideoCapture cannot open the original path."
            )


def open_video_capture(
    path: str | Path,
    *,
    cv2_module: Any | None = None,
    platform: str | None = None,
    link: LinkFunc | None = None,
    short_path: ShortPathFunc | None = None,
) -> Any:
    """Open ``path`` with ``cv2.VideoCapture``, including non-ASCII Windows paths."""

    if cv2_module is None:
        from football_ai.detection.dependencies import import_cv2

        cv2_module = import_cv2()
    system = sys.platform if platform is None else platform
    source = Path(path)
    linker = os.link if link is None else link
    shortener = _windows_short_path if short_path is None else short_path

    capture = _try_open(cv2_module, str(source))
    if capture is not None:
        return capture

    if system == "win32" and not str(source).isascii():
        alias = _try_hardlink(source, linker)
        if alias is not None:
            capture = _try_open(cv2_module, str(alias))
            if capture is not None:
                return _AliasCapture(capture, alias)
            alias.unlink(missing_ok=True)
        short = shortener(source)
        if short:
            capture = _try_open(cv2_module, short)
            if capture is not None:
                return capture

    raise DetectionError(
        f"Could not open video for frame reading: {source}. "
        "Detection uses OpenCV VideoCapture. On Windows, a non-ASCII or Chinese "
        "path is retried via an ASCII hard link in the same folder (the video is "
        "not copied) and then via the 8.3 short path. Confirm the file is a readable "
        "video and that the optional ML extra is installed (`pip install -e \".[ml]\"`)."
    )


def _try_open(cv2_module: Any, text: str) -> Any | None:
    capture = cv2_module.VideoCapture(text)
    opened = True
    is_opened = getattr(capture, "isOpened", None)
    if callable(is_opened):
        opened = bool(is_opened())
    if opened:
        return capture
    release = getattr(capture, "release", None)
    if callable(release):
        release()
    return None


def _try_hardlink(source: Path, linker: LinkFunc) -> Path | None:
    suffix = source.suffix or ".mp4"
    alias = source.with_name(f".football-ai-{uuid.uuid4().hex}{suffix}")
    try:
        linker(source, alias)
    except OSError:
        return None
    return alias


def _windows_short_path(path: Path) -> str | None:
    """Return the 8.3 path on Windows, or ``None`` when it is unavailable."""

    if sys.platform != "win32":
        return None
    try:
        import ctypes

        buffer = ctypes.create_unicode_buffer(32768)
        length = ctypes.windll.kernel32.GetShortPathNameW(str(path), buffer, len(buffer))
    except (OSError, AttributeError):
        return None
    if not length:
        return None
    short = buffer.value
    if not short or short == str(path):
        return None
    return short


class _AliasCapture:
    """VideoCapture opened on a temporary ASCII hard link.

    ``release`` deletes the link. The link and the original path share one
    file; deleting the link does not delete the video.
    """

    def __init__(self, capture: Any, alias: Path) -> None:
        self._capture = capture
        self._alias = alias

    def set(self, prop: int, value: float) -> object:
        return self._capture.set(prop, value)

    def read(self) -> tuple[bool, Any]:
        return self._capture.read()

    def grab(self) -> bool:
        return bool(self._capture.grab())

    def isOpened(self) -> bool:
        return bool(self._capture.isOpened())

    def release(self) -> None:
        try:
            self._capture.release()
        finally:
            self._alias.unlink(missing_ok=True)
