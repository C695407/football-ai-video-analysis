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
# Directories git ignores, plus caches. A local weights/yolo11s.pt must not fail this test.
IGNORED_DIR_NAMES = {
    ".git",
    ".venv",
    "venv",
    "env",
    ".pytest_cache",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
    "weights",
    "checkpoints",
    "outputs",
    "data",
    "datasets",
    "videos",
}
HARDCODED_MEDIA = re.compile(
    r"(?i)([a-z]:[\\/][^\s'\"]+\.(?:mp4|mov|mkv|avi|ts)\b|/(?:users|home)/[^\s'\"]+\.(?:mp4|mov|mkv|avi|ts)\b)"
)
ML_ROOTS = {"torch", "cv2", "ultralytics", "rapidocr_onnxruntime"}


def _git_ls_files():
    completed = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    )
    raw = completed.stdout.decode("utf-8", errors="surrogateescape")
    for relative in raw.split("\0"):
        if not relative:
            continue
        path = REPO_ROOT / relative
        if path.is_file():
            yield path


def _walk_ignoring_local_caches():
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if IGNORED_DIR_NAMES.intersection(path.relative_to(REPO_ROOT).parts):
            continue
        yield path


def _tracked_files():
    """Yield files that are part of the repository, not local caches.

    ``git ls-files`` is the source of truth so a gitignored ``weights/*.pt``
    download does not look like a committed weight. If git itself cannot be
    run, fall back to skipping the ignored directory names.
    """

    try:
        yield from _git_ls_files()
    except (OSError, subprocess.CalledProcessError):
        yield from _walk_ignoring_local_caches()


def test_repository_does_not_contain_media_or_weights():
    found = [
        str(path.relative_to(REPO_ROOT))
        for path in _tracked_files()
        if path.suffix.lower() in MEDIA_SUFFIXES
    ]
    assert found == []


def test_local_gitignored_weights_do_not_fail_the_media_check():
    weights = REPO_ROOT / "weights"
    created_dir = not weights.exists()
    weights.mkdir(exist_ok=True)
    dummy = weights / "dummy.pt"
    dummy.write_bytes(b"not-a-real-weight")
    try:
        found = [
            str(path.relative_to(REPO_ROOT))
            for path in _tracked_files()
            if path.suffix.lower() in MEDIA_SUFFIXES
        ]
        assert dummy.is_file()
        assert "weights/dummy.pt" not in found
        assert found == []
    finally:
        dummy.unlink(missing_ok=True)
        if created_dir:
            weights.rmdir()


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
        "import football_ai.cli, football_ai.detection.stage, "
        "football_ai.tracking.stage, football_ai.jersey.stage, "
        "football_ai.calibration.stage, football_ai.metrics.stage, "
        "football_ai.report.stage, football_ai.quality.stage, "
        "football_ai.export.stage, football_ai.pipeline, sys\n"
        "bad = [name for name in ('torch', 'cv2', 'ultralytics', 'rapidocr_onnxruntime') "
        "if name in sys.modules]\n"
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
    assert any(item.lower().startswith("numpy") for item in dependencies)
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
    ocr = project["optional-dependencies"]["ocr"]
    assert any(item.lower().startswith("rapidocr-onnxruntime") for item in ocr)
    everything = project["optional-dependencies"]["all"]
    all_blob = " ".join(everything).lower()
    assert "rapidocr-onnxruntime" in all_blob
    assert "ultralytics" in all_blob
    assert "rapidocr" not in blob
    web = project["optional-dependencies"]["web"]
    web_blob = " ".join(web).lower()
    assert any(item.lower().startswith("starlette") for item in web)
    assert any(item.lower().startswith("jinja2") for item in web)
    assert any(item.lower().startswith("uvicorn") for item in web)
    for banned in ("torch", "ultralytics", "opencv", "rapidocr"):
        assert banned not in web_blob
    dev_blob = " ".join(project["optional-dependencies"]["dev"]).lower()
    assert "torch" not in dev_blob
    assert "httpx2" in dev_blob
    assert "starlette" not in all_blob
