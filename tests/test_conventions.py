"""Repository rules for Phase 1: no media, no ML stacks, no hardcoded paths."""

from __future__ import annotations

import re
import tomllib

from tests.conftest import REPO_ROOT

MEDIA_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".ts", ".pt", ".pth", ".onnx", ".weights"}
SKIP_PARTS = {".git", ".venv", "venv", ".pytest_cache", "__pycache__", ".mypy_cache"}
HARDCODED_MEDIA = re.compile(
    r"(?i)([a-z]:[\\/][^\s'\"]+\.(?:mp4|mov|mkv|avi|ts)\b|/(?:users|home)/[^\s'\"]+\.(?:mp4|mov|mkv|avi|ts)\b)"
)
ML_IMPORTS = (
    "import torch",
    "import cv2",
    "import ultralytics",
    "from torch",
    "from cv2",
    "from ultralytics",
)


def _tracked_files():
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if SKIP_PARTS.intersection(path.relative_to(REPO_ROOT).parts):
            continue
        yield path


def test_repository_does_not_contain_media_or_weights():
    found = [
        str(path.relative_to(REPO_ROOT))
        for path in _tracked_files()
        if path.suffix.lower() in MEDIA_SUFFIXES
    ]
    assert found == []


def test_source_and_config_have_no_hardcoded_video_paths():
    roots = [REPO_ROOT / "src", REPO_ROOT / "configs", REPO_ROOT / "tests", REPO_ROOT / "README.md"]
    offenders: list[str] = []
    for root in roots:
        files = [root] if root.is_file() else [path for path in root.rglob("*") if path.is_file()]
        for path in files:
            if path.suffix.lower() not in {".py", ".yaml", ".yml", ".md", ".toml"}:
                continue
            text = path.read_text(encoding="utf-8")
            if HARDCODED_MEDIA.search(text):
                offenders.append(str(path.relative_to(REPO_ROOT)))
    assert offenders == []


def test_phase1_does_not_import_ml_packages():
    offenders: list[str] = []
    for path in (REPO_ROOT / "src").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if any(token in text for token in ML_IMPORTS):
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert offenders == []


def test_outputs_directory_is_gitignored():
    text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "outputs/" in text


def test_project_metadata_declares_cli_and_lightweight_dependencies():
    with (REPO_ROOT / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)["project"]
    assert project["scripts"]["football-ai"] == "football_ai.cli:main"
    dependencies = project["dependencies"]
    assert any(item.lower().startswith("pyyaml") for item in dependencies)
    blob = " ".join(dependencies).lower()
    assert "torch" not in blob
    assert "ultralytics" not in blob
    assert "opencv" not in blob
