"""Shared paths and ffprobe document builders."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def ffprobe_document(
    *,
    duration: str | None = "10.0",
    stream_duration: str | None = None,
    width: int = 1920,
    height: int = 1080,
    avg_frame_rate: str = "25/1",
    r_frame_rate: str = "25/1",
    nb_frames: str | None = "250",
    video_codec: str | None = "h264",
    audio_codec: str | None = "aac",
    format_name: str | None = "mov,mp4,m4a,3gp,3g2,mj2",
    size: str | None = "1000",
    include_audio: bool = True,
    include_video: bool = True,
    attached_picture: dict | None = None,
) -> dict:
    streams: list[dict] = []
    if attached_picture is not None:
        streams.append(attached_picture)
    if include_video:
        video: dict = {
            "codec_type": "video",
            "width": width,
            "height": height,
            "avg_frame_rate": avg_frame_rate,
            "r_frame_rate": r_frame_rate,
            "disposition": {"attached_pic": 0},
        }
        if video_codec is not None:
            video["codec_name"] = video_codec
        if stream_duration is not None:
            video["duration"] = stream_duration
        elif duration is not None:
            video["duration"] = duration
        if nb_frames is not None:
            video["nb_frames"] = nb_frames
        streams.append(video)
    if include_audio:
        audio: dict = {"codec_type": "audio", "avg_frame_rate": "0/0", "r_frame_rate": "0/0"}
        if audio_codec is not None:
            audio["codec_name"] = audio_codec
        streams.append(audio)
    format_info: dict = {}
    if format_name is not None:
        format_info["format_name"] = format_name
    if duration is not None:
        format_info["duration"] = duration
    if size is not None:
        format_info["size"] = size
    return {"streams": streams, "format": format_info}


def install_command_stub(monkeypatch: pytest.MonkeyPatch, handler):
    """Replace ffmpeg/ffprobe execution. ``handler`` receives (command, timeout)."""

    def fake_run(command, timeout):
        return handler(list(command), timeout)

    monkeypatch.setattr("football_ai.video.process.run_command", fake_run)


def install_ffprobe_json(monkeypatch: pytest.MonkeyPatch, document: dict):
    calls: list[list[str]] = []

    def handler(command, timeout):
        calls.append(command)
        if command[0] != "ffprobe":
            raise AssertionError(f"unexpected command: {command}")
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=json.dumps(document),
            stderr="",
        )

    install_command_stub(monkeypatch, handler)
    return calls


def use_placeholder_stages(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a CLI or integration test on the pre-detection stage list.

    The default pipeline now runs player and ball detection. Tests that only
    check probing and the run directory pass this helper so they do not import
    torch or open a fake video with OpenCV.
    """

    from football_ai.pipeline import PlaceholderStage
    from football_ai.schemas import STAGE_NAMES

    monkeypatch.setattr(
        "football_ai.pipeline.default_stages",
        lambda: [PlaceholderStage(name) for name in STAGE_NAMES],
    )


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def probed_video(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    video = tmp_path / "broadcast.mp4"
    video.write_bytes(b"fake-video-bytes")
    document = ffprobe_document()
    calls = install_ffprobe_json(monkeypatch, document)
    return SimpleNamespace(path=video, document=document, calls=calls)
