"""Unit tests for clip extraction, frame extraction, and frame indexing."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from football_ai.errors import ClipExtractError, FfmpegNotFoundError
from football_ai.video.clip import extract_clip, ffmpeg_clip_command
from football_ai.video.frames import extract_frame, frame_span, iter_frames
from football_ai.video.probe import VideoMetadata
from tests.conftest import install_command_stub


def _metadata(**overrides) -> VideoMetadata:
    values = dict(
        path=Path("broadcast.mp4"),
        format_name="mov,mp4,m4a,3gp,3g2,mj2",
        duration_sec=1.0,
        width=320,
        height=240,
        fps=25.0,
        frame_count=25,
        frame_count_estimated=False,
        video_codec="h264",
        audio_codec="aac",
        has_audio=True,
        file_size_bytes=100,
    )
    values.update(overrides)
    return VideoMetadata(**values)


def test_full_video_frame_span_matches_frame_count():
    metadata = _metadata()
    assert frame_span(metadata) == (0, 25)
    frames = list(iter_frames(metadata))
    assert len(frames) == 25
    assert frames[0].index == 0
    assert frames[0].timestamp_sec == 0.0
    assert frames[-1].index == 24
    assert frames[-1].timestamp_sec == pytest.approx(24 / 25)


def test_window_includes_only_frames_inside_half_open_interval():
    metadata = _metadata()
    start, end = frame_span(metadata, start_sec=0.5, duration_sec=0.2)
    frames = list(iter_frames(metadata, start_sec=0.5, duration_sec=0.2))
    assert (start, end) == (13, 18)
    assert [frame.index for frame in frames] == [13, 14, 15, 16, 17]
    assert frames[0].timestamp_sec >= 0.5
    assert frames[-1].timestamp_sec < 0.7


def test_frame_window_rejects_start_past_the_end():
    with pytest.raises(ClipExtractError, match="outside"):
        frame_span(_metadata(), start_sec=2.0)


def test_extract_clip_builds_copy_command_and_leaves_source_untouched(monkeypatch, tmp_path: Path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source-bytes")
    target = tmp_path / "nested" / "clip.mp4"
    seen: dict = {}

    def handler(command, timeout):
        seen["command"] = command
        Path(command[-1]).write_bytes(b"clip-bytes")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    install_command_stub(monkeypatch, handler)
    written = extract_clip(source, target, start_sec=1.25, duration_sec=3)
    assert written == target.resolve()
    assert target.read_bytes() == b"clip-bytes"
    assert source.read_bytes() == b"source-bytes"
    command = seen["command"]
    assert command[0] == "ffmpeg"
    assert isinstance(command, list)
    assert command[command.index("-ss") + 1] == "1.250000"
    assert command[command.index("-i") + 1] == str(source.resolve())
    assert command[command.index("-t") + 1] == "3.000000"
    assert command[command.index("-c") + 1] == "copy"
    assert "shell" not in command


def test_extract_clip_omits_duration_flag_when_unset(tmp_path: Path):
    source = tmp_path / "source.mp4"
    target = tmp_path / "out.mp4"
    command = ffmpeg_clip_command(source, target, start_sec=0.0, duration_sec=None, overwrite=True)
    assert "-t" not in command
    assert command[-1] == str(target)


def test_extract_clip_refuses_to_overwrite_source(tmp_path: Path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source-bytes")
    with pytest.raises(ClipExtractError, match="source path"):
        extract_clip(source, source, start_sec=0.0, duration_sec=1.0)
    assert source.read_bytes() == b"source-bytes"


def test_extract_clip_refuses_existing_target_without_overwrite(monkeypatch, tmp_path: Path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source-bytes")
    target = tmp_path / "out.mp4"
    target.write_bytes(b"keep")

    def fail(command, timeout):
        raise AssertionError("ffmpeg should not run when overwrite is false")

    install_command_stub(monkeypatch, fail)
    with pytest.raises(ClipExtractError, match="already exists"):
        extract_clip(source, target, duration_sec=1.0, overwrite=False)
    assert target.read_bytes() == b"keep"


def test_extract_clip_rejects_bad_window(tmp_path: Path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source-bytes")
    with pytest.raises(ClipExtractError, match="start_sec"):
        extract_clip(source, tmp_path / "out.mp4", start_sec=-0.1)
    with pytest.raises(ClipExtractError, match="duration_sec"):
        extract_clip(source, tmp_path / "out.mp4", duration_sec=0)


def test_ffmpeg_missing(monkeypatch, tmp_path: Path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source-bytes")

    def missing(command, timeout):
        raise FileNotFoundError(2, "No such file or directory", "ffmpeg")

    install_command_stub(monkeypatch, missing)
    with pytest.raises(FfmpegNotFoundError, match="ffmpeg is not available"):
        extract_clip(source, tmp_path / "out.mp4", duration_sec=1)


def test_ffmpeg_failure_includes_stderr(monkeypatch, tmp_path: Path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source-bytes")

    def broken(command, timeout):
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="Output file #0 does not contain any stream")

    install_command_stub(monkeypatch, broken)
    with pytest.raises(ClipExtractError, match="does not contain any stream"):
        extract_clip(source, tmp_path / "out.mp4", duration_sec=1)


def test_extract_frame_command_and_source_untouched(monkeypatch, tmp_path: Path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source-bytes")
    target = tmp_path / "frame.png"
    seen: dict = {}

    def handler(command, timeout):
        seen["command"] = command
        Path(command[-1]).write_bytes(b"png")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    install_command_stub(monkeypatch, handler)
    written = extract_frame(source, target, timestamp_sec=0.4)
    assert written == target.resolve()
    command = seen["command"]
    assert command[command.index("-frames:v") + 1] == "1"
    assert command[command.index("-ss") + 1] == "0.400000"
    assert command[command.index("-i") + 1] == str(source.resolve())
    assert source.read_bytes() == b"source-bytes"


def test_extract_frame_rejects_negative_timestamp(tmp_path: Path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source-bytes")
    with pytest.raises(ClipExtractError, match="timestamp_sec"):
        extract_frame(source, tmp_path / "frame.png", timestamp_sec=-1)
