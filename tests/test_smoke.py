"""Phase 0 smoke tests: package version and required gate documents."""

from pathlib import Path

import football_ai

REPO_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_PATHS = (
    REPO_ROOT / "README.md",
    REPO_ROOT / "docs" / "collaboration-rules.md",
    REPO_ROOT / "docs" / "license-ledger.md",
    REPO_ROOT / "docs" / "phase0-gates.md",
    REPO_ROOT / "pyproject.toml",
    REPO_ROOT / "src" / "football_ai" / "__init__.py",
    REPO_ROOT / "configs" / ".gitkeep",
)


def test_version():
    assert football_ai.__version__ == "0.1.0"


def test_phase0_docs_exist():
    missing = [str(path.relative_to(REPO_ROOT)) for path in REQUIRED_PATHS if not path.is_file()]
    assert missing == [], f"missing Phase 0 files: {missing}"
