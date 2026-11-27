"""Integration tests that generate a tiny synthetic video with ffmpeg.

Skipped when ffmpeg or ffprobe is not on PATH. The sample lives only in
pytest's temporary directory and is never written into the repository.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from football_ai.cli import main
from football_ai.errors import VideoUnreadableError
from football_ai.video.clip import extract_clip
from football_ai.video.frames import extract_frame
from football_ai.video.probe import probe_video
from tests.conftest import REPO_ROOT, use_placeholder_stages

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are required to generate and probe a synthetic video",
)


def _synthesize(path: Path) -> None:
    attempts = [
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=320x240:rate=25",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100",
            "-t",
            "1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=320x240:rate=25",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100",
            "-t",
            "1",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
    ]
    errors: list[str] = []
    for command in attempts:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if completed.returncode == 0 and path.is_file() and path.stat().st_size > 0:
            return
        errors.append((completed.stderr or completed.stdout or "").strip())
        path.unlink(missing_ok=True)
    pytest.skip("ffmpeg could not generate a synthetic MP4: " + " | ".join(errors))


def test_probe_clip_frame_and_run_on_synthetic_video(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    use_placeholder_stages(monkeypatch)
    video = tmp_path / "synthetic.mp4"
    _synthesize(video)
    original = video.read_bytes()

    metadata = probe_video(video)
    assert metadata.path == video.resolve()
    assert metadata.width == 320
    assert metadata.height == 240
    assert metadata.fps == pytest.approx(25.0, rel=0.01)
    assert metadata.duration_sec == pytest.approx(1.0, abs=0.15)
    assert metadata.frame_count >= 20
    assert metadata.video_codec
    assert metadata.has_audio is True
    assert metadata.audio_codec
    assert metadata.file_size_bytes == video.stat().st_size
    assert metadata.format_name

    clip = tmp_path / "clips" / "short.mp4"
    extract_clip(video, clip, start_sec=0.0, duration_sec=0.4)
    assert video.read_bytes() == original
    clip_meta = probe_video(clip)
    assert clip_meta.width == 320
    assert clip_meta.height == 240
    assert clip_meta.duration_sec > 0
    assert clip_meta.duration_sec <= metadata.duration_sec + 0.05

    frame = tmp_path / "frames" / "at-0.2.png"
    extract_frame(video, frame, timestamp_sec=0.2)
    assert video.read_bytes() == original
    assert frame.read_bytes().startswith(b"\x89PNG")

    output = tmp_path / "run"
    with pytest.raises(SystemExit) as caught:
        main(
            [
                "run",
                "--video",
                str(video),
                "--config",
                str(REPO_ROOT / "configs" / "default.yaml"),
                "--output",
                str(output),
                "--duration",
                "0.5",
            ]
        )
    assert caught.value.code == 0
    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["video_path"] == str(video.resolve())
    assert manifest["window"]["duration_sec"] == 0.5
    assert manifest["window"]["effective_duration_sec"] == pytest.approx(0.5, abs=0.05)
    assert {stage["status"] for stage in manifest["stages"]} == {"not_implemented"}
    video_meta = json.loads((output / "video_meta.json").read_text(encoding="utf-8"))
    assert video_meta["width"] == 320
    assert video_meta["height"] == 240
    capsys.readouterr()


def test_module_entrypoint_probes_synthetic_video(tmp_path: Path):
    video = tmp_path / "synthetic.mp4"
    _synthesize(video)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [sys.executable, "-m", "football_ai", "probe", str(video), "--json"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=tmp_path,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["width"] == 320
    assert payload["height"] == 240
    assert payload["path"] == str(video.resolve())


def test_real_ffprobe_accepts_chinese_filename(tmp_path: Path):
    video = tmp_path / "中文比赛.mp4"
    _synthesize(video)
    metadata = probe_video(video)
    assert metadata.path == video.resolve()
    assert metadata.path.name == "中文比赛.mp4"
    assert metadata.width == 320
    assert metadata.height == 240
    assert metadata.file_size_bytes == video.stat().st_size


def test_real_ffprobe_rejects_an_empty_file(tmp_path: Path):
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(VideoUnreadableError):
        probe_video(empty)
