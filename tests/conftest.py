"""Shared pytest fixtures."""

from __future__ import annotations

import os
import random
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from src.config import PipelineConfig

CsvWriter = Callable[[str, str], Path]

_SYNTHETIC_TRUE_IDEALS = (5, 12, 33, 48)


@pytest.fixture
def write_csv(tmp_path: Path) -> CsvWriter:
    """Return a helper that writes text to ``tmp_path/<name>`` and returns the path."""

    def _write(name: str, content: str) -> Path:
        path = tmp_path / name
        path.write_text(content, encoding="utf-8")
        return path

    return _write


@pytest.fixture
def synthetic_data_dir(tmp_path: Path) -> Path:
    """Create a small reproducible dataset with a known correct answer.

    Training function *k* is ideal function ``_SYNTHETIC_TRUE_IDEALS[k]`` plus
    uniform noise in [-0.2, 0.2]. Two test points lie close to an ideal
    function and one is far from all of them.
    """
    rng = random.Random(7)
    xs = [round(i * 0.5, 1) for i in range(20)]
    ideal = {"x": xs, **{f"y{k}": [k * 0.3 + (k % 7) * x for x in xs] for k in range(1, 51)}}
    train = {"x": xs}
    for index, ideal_number in enumerate(_SYNTHETIC_TRUE_IDEALS, start=1):
        train[f"y{index}"] = [v + rng.uniform(-0.2, 0.2) for v in ideal[f"y{ideal_number}"]]
    test = [
        (xs[3], ideal["y5"][3] + 0.05),
        (xs[8], ideal["y33"][8] - 0.1),
        (xs[10], 9999.0),
    ]

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pd.DataFrame(train).to_csv(data_dir / "train.csv", index=False)
    pd.DataFrame(ideal).to_csv(data_dir / "ideal.csv", index=False)
    pd.DataFrame(test, columns=["x", "y"]).to_csv(data_dir / "test.csv", index=False)
    return data_dir


@pytest.fixture
def synthetic_true_ideals() -> tuple[int, ...]:
    """Ideal functions from which the synthetic training functions were generated."""
    return _SYNTHETIC_TRUE_IDEALS


@pytest.fixture
def synthetic_config(synthetic_data_dir: Path, tmp_path: Path) -> PipelineConfig:
    """Pipeline configuration over the synthetic dataset."""
    return PipelineConfig(data_dir=synthetic_data_dir, output_dir=tmp_path / "out")


@pytest.fixture
def course_data_dir() -> Path:
    """Folder with the real course CSVs; skips the test when unavailable."""
    data_dir = Path(os.environ.get("IDEAL_FUNCTIONS_DATA_DIR", "data"))
    if not (data_dir / "train.csv").is_file():
        pytest.skip("course dataset not found (set IDEAL_FUNCTIONS_DATA_DIR)")
    return data_dir
