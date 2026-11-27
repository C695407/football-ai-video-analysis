"""Repository rules: no media, no hardcoded paths, ML imports stay lazy."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tomllib

from tests.conftest import REPO_ROOT

MEDIA_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".ts", ".pt", ".pth", ".onnx", ".weights"}
SKIP_PARTS = {".git", ".venv", "venv", ".pytest_cache", "__pycache__", ".mypy_cache"}
HARDCODED_MEDIA = re.compile(
    r"(?i)([a-z]:[\\/][^\s'\"]+\.(?:mp4|mov|mkv|avi|ts)\b|/(?:users|home)/[^\s'\"]+\.(?:mp4|mov|mkv|avi|ts)\b)"
)
ML_ROOTS = {"torch", "cv2", "ultralytics"}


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


def _top_level_import_roots(path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    roots: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            roots.extend(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.append(node.module.split(".", 1)[0])
    return roots


def test_ml_packages_are_not_imported_at_module_level():
    offenders: list[str] = []
    for path in (REPO_ROOT / "src").rglob("*.py"):
        hits = [root for root in _top_level_import_roots(path) if root in ML_ROOTS]
        if hits:
            offenders.append(f"{path.relative_to(REPO_ROOT)}: {', '.join(hits)}")
    assert offenders == []


def test_importing_the_package_does_not_load_ml_stacks():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    code = (
        "import football_ai.cli, football_ai.detection.stage, football_ai.pipeline, sys\n"
        "bad = [name for name in ('torch', 'cv2', 'ultralytics') if name in sys.modules]\n"
        "raise SystemExit('loaded ' + ','.join(bad) if bad else 0)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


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
    ml = project["optional-dependencies"]["ml"]
    ml_blob = " ".join(ml).lower()
    assert any(item.lower().startswith("ultralytics") for item in ml)
    assert any(item.lower().startswith("torch") for item in ml)
    assert any(item.lower().startswith("opencv-python-headless") for item in ml)
    assert "opencv-python>=" not in ml_blob
    assert "opencv-python==" not in ml_blob
