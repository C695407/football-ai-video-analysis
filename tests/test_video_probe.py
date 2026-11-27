"""Unit tests for ffprobe parsing and probe error handling."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from football_ai.errors import FfprobeNotFoundError, VideoNotFoundError, VideoUnreadableError
from football_ai.video.probe import ffprobe_command, probe_video, video_metadata_from_ffprobe
from football_ai.video.process import run_command
from tests.conftest import ffprobe_document, install_command_stub, install_ffprobe_json


def test_parses_complete_probe_document(tmp_path: Path):
    path = tmp_path / "match.mp4"
    metadata = video_metadata_from_ffprobe(
        path,
        ffprobe_document(),
        file_size_bytes=4321,
    )
    assert metadata.path == path
    assert metadata.format_name == "mov,mp4,m4a,3gp,3g2,mj2"
    assert metadata.duration_sec == 10.0
    assert metadata.width == 1920
    assert metadata.height == 1080
    assert metadata.fps == 25.0
    assert metadata.frame_count == 250
    assert metadata.frame_count_estimated is False
    assert metadata.video_codec == "h264"
    assert metadata.audio_codec == "aac"
    assert metadata.has_audio is True
    assert metadata.file_size_bytes == 4321


def test_estimates_frame_count_when_nb_frames_missing(tmp_path: Path):
    metadata = video_metadata_from_ffprobe(
        tmp_path / "match.mp4",
        ffprobe_document(duration="2.0", nb_frames=None, avg_frame_rate="25/1"),
        file_size_bytes=10,
    )
    assert metadata.frame_count == 50
    assert metadata.frame_count_estimated is True


def test_estimates_frame_count_when_nb_frames_is_na(tmp_path: Path):
    metadata = video_metadata_from_ffprobe(
        tmp_path / "match.mp4",
        ffprobe_document(duration="2.0", nb_frames="N/A"),
        file_size_bytes=10,
    )
    assert metadata.frame_count == 50
    assert metadata.frame_count_estimated is True


def test_prefers_average_frame_rate(tmp_path: Path):
    metadata = video_metadata_from_ffprobe(
        tmp_path / "match.mp4",
        ffprobe_document(avg_frame_rate="30000/1001", r_frame_rate="50/1", nb_frames="100"),
        file_size_bytes=10,
    )
    assert metadata.fps == pytest.approx(30000 / 1001)


def test_falls_back_to_r_frame_rate(tmp_path: Path):
    metadata = video_metadata_from_ffprobe(
        tmp_path / "match.mp4",
        ffprobe_document(avg_frame_rate="0/0", r_frame_rate="30000/1001", nb_frames="100"),
        file_size_bytes=10,
    )
    assert metadata.fps == pytest.approx(30000 / 1001)


def test_uses_stream_duration_when_format_duration_missing(tmp_path: Path):
    metadata = video_metadata_from_ffprobe(
        tmp_path / "match.ts",
        ffprobe_document(duration=None, stream_duration="8.5", nb_frames="212"),
        file_size_bytes=10,
    )
    assert metadata.duration_sec == 8.5


def test_no_audio_stream(tmp_path: Path):
    metadata = video_metadata_from_ffprobe(
        tmp_path / "silent.mp4",
        ffprobe_document(include_audio=False),
        file_size_bytes=10,
    )
    assert metadata.has_audio is False
    assert metadata.audio_codec is None


def test_skips_attached_picture(tmp_path: Path):
    poster = {
        "codec_type": "video",
        "codec_name": "mjpeg",
        "width": 160,
        "height": 90,
        "avg_frame_rate": "0/0",
        "r_frame_rate": "90000/1",
        "disposition": {"attached_pic": 1},
        "nb_frames": "1",
    }
    metadata = video_metadata_from_ffprobe(
        tmp_path / "with-poster.mov",
        ffprobe_document(attached_picture=poster),
        file_size_bytes=10,
    )
    assert metadata.width == 1920
    assert metadata.height == 1080
    assert metadata.video_codec == "h264"


def test_rejects_missing_duration(tmp_path: Path):
    with pytest.raises(VideoUnreadableError, match="duration"):
        video_metadata_from_ffprobe(
            tmp_path / "bad.mp4",
            ffprobe_document(duration=None, stream_duration=None),
            file_size_bytes=10,
        )


def test_rejects_missing_frame_rate(tmp_path: Path):
    with pytest.raises(VideoUnreadableError, match="frame rate"):
        video_metadata_from_ffprobe(
            tmp_path / "bad.mp4",
            ffprobe_document(avg_frame_rate="0/0", r_frame_rate="N/A"),
            file_size_bytes=10,
        )


def test_rejects_audio_only(tmp_path: Path):
    with pytest.raises(VideoUnreadableError, match="video stream"):
        video_metadata_from_ffprobe(
            tmp_path / "audio.m4a",
            ffprobe_document(include_video=False),
            file_size_bytes=10,
        )


def test_rejects_missing_format_name(tmp_path: Path):
    with pytest.raises(VideoUnreadableError, match="format_name"):
        video_metadata_from_ffprobe(
            tmp_path / "bad.mp4",
            ffprobe_document(format_name=None),
            file_size_bytes=10,
        )


def test_probe_uses_ffprobe_argument_list(monkeypatch, tmp_path: Path):
    video = tmp_path / "broadcast.ts"
    video.write_bytes(b"abc")
    document = ffprobe_document()
    calls = install_ffprobe_json(monkeypatch, document)
    metadata = probe_video(video)
    assert calls == [ffprobe_command(video.resolve())]
    assert metadata.file_size_bytes == 3
    assert metadata.path == video.resolve()
    payload = metadata.to_dict()
    assert payload["frame_count_estimated"] is False
    assert payload["has_audio"] is True


def test_suffix_is_not_a_filter(monkeypatch, tmp_path: Path):
    video = tmp_path / "broadcast.bin"
    video.write_bytes(b"abc")
    install_ffprobe_json(monkeypatch, ffprobe_document())
    metadata = probe_video(video)
    assert metadata.video_codec == "h264"


def test_missing_file_does_not_call_ffprobe(monkeypatch, tmp_path: Path):
    def fail(command, timeout):
        raise AssertionError("ffprobe should not run when the file is missing")

    install_command_stub(monkeypatch, fail)
    with pytest.raises(VideoNotFoundError, match="does not exist"):
        probe_video(tmp_path / "missing.mkv")


def test_directory_is_rejected(tmp_path: Path):
    with pytest.raises(VideoUnreadableError, match="not a file"):
        probe_video(tmp_path)


def test_unreadable_permissions(tmp_path: Path):
    video = tmp_path / "locked.mp4"
    video.write_bytes(b"secret")
    video.chmod(0)
    try:
        with pytest.raises(VideoUnreadableError, match="not readable"):
            probe_video(video)
    finally:
        video.chmod(0o644)


def test_ffprobe_missing(monkeypatch, tmp_path: Path):
    video = tmp_path / "match.mp4"
    video.write_bytes(b"abc")

    def missing(command, timeout):
        raise FileNotFoundError(2, "No such file or directory", "ffprobe")

    install_command_stub(monkeypatch, missing)
    with pytest.raises(FfprobeNotFoundError, match="ffprobe is not available"):
        probe_video(video)


def test_ffprobe_nonzero_is_actionable(monkeypatch, tmp_path: Path):
    video = tmp_path / "match.mp4"
    video.write_bytes(b"not-video")

    def broken(command, timeout):
        return subprocess.CompletedProcess(
            command,
            1,
            stdout="",
            stderr="Invalid data found when processing input",
        )

    install_command_stub(monkeypatch, broken)
    with pytest.raises(VideoUnreadableError, match="Invalid data found"):
        probe_video(video)


def test_ffprobe_invalid_json(monkeypatch, tmp_path: Path):
    video = tmp_path / "match.mp4"
    video.write_bytes(b"abc")

    def garbage(command, timeout):
        return subprocess.CompletedProcess(command, 0, stdout="not-json", stderr="")

    install_command_stub(monkeypatch, garbage)
    with pytest.raises(VideoUnreadableError, match="invalid JSON"):
        probe_video(video)


def test_ffprobe_timeout(monkeypatch, tmp_path: Path):
    video = tmp_path / "match.mp4"
    video.write_bytes(b"abc")

    def stalled(command, timeout):
        raise subprocess.TimeoutExpired(command, timeout)

    install_command_stub(monkeypatch, stalled)
    with pytest.raises(VideoUnreadableError, match="timed out"):
        probe_video(video, timeout=0.01)


def test_run_command_does_not_use_a_shell(monkeypatch):
    seen: dict = {}

    def fake_run(command, **kwargs):
        seen["command"] = command
        seen["kwargs"] = kwargs
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr("football_ai.video.process.subprocess.run", fake_run)
    run_command(["ffprobe", "-version"], 1.0)
    assert isinstance(seen["command"], list)
    assert seen["kwargs"].get("shell", False) is False
    assert seen["kwargs"]["stdin"] is subprocess.DEVNULL


def test_metadata_json_roundtrip_keys(tmp_path: Path):
    metadata = video_metadata_from_ffprobe(
        tmp_path / "match.mp4",
        ffprobe_document(include_audio=False),
        file_size_bytes=4,
    )
    payload = json.loads(json.dumps(metadata.to_dict()))
    assert set(payload) == {
        "path",
        "format_name",
        "duration_sec",
        "width",
        "height",
        "fps",
        "frame_count",
        "frame_count_estimated",
        "video_codec",
        "audio_codec",
        "has_audio",
        "file_size_bytes",
    }
    assert payload["audio_codec"] is None
    assert payload["has_audio"] is False
