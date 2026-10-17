"""Integration tests for the command-line entry point ``main.py``."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from main import main

pytestmark = pytest.mark.integration


def test_successful_run_prints_summary(
    synthetic_data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A successful run returns 0 and prints the summary."""
    exit_code = main(["--data-dir", str(synthetic_data_dir), "--output-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert exit_code == 0
    assert "Selected ideal functions" in out
    assert "assigned: 2 | unassigned: 1" in out


def test_invalid_data_dir_returns_error_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing data folder returns 1 with a one-line error message."""
    exit_code = main(["--data-dir", str(tmp_path / "missing"), "--output-dir", str(tmp_path)])
    assert exit_code == 1
    assert capsys.readouterr().err.startswith("error: Input file not found")


def test_main_script_is_executable() -> None:
    """``python main.py --help`` runs and prints the usage."""
    project_root = Path(__file__).resolve().parents[2]
    completed = subprocess.run(
        [sys.executable, "main.py", "--help"],
        cwd=project_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0
    assert "usage: main.py" in completed.stdout
