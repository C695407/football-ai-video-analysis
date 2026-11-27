"""Generic video probing, clipping, and frame addressing."""

from football_ai.video.clip import extract_clip
from football_ai.video.frames import FrameRef, extract_frame, frame_span, iter_frames
from football_ai.video.probe import VideoMetadata, format_metadata_text, probe_video

__all__ = [
    "FrameRef",
    "VideoMetadata",
    "extract_clip",
    "extract_frame",
    "format_metadata_text",
    "frame_span",
    "iter_frames",
    "probe_video",
]
