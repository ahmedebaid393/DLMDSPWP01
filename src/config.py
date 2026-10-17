"""Run configuration and task-defined constants."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Final

#: Factor applied to the largest training deviation to obtain the mapping threshold.
THRESHOLD_FACTOR: Final[float] = math.sqrt(2.0)

#: Decimal places used to align x-values that differ only by floating-point noise.
X_DECIMALS: Final[int] = 6


@dataclass(frozen=True)
class PipelineConfig:
    """Locations of inputs and outputs plus the tunable parameters of a run.

    Attributes:
        data_dir: Folder containing the three input CSV files.
        output_dir: Folder that receives the database and the dashboard.
        training_file: File name of the training data.
        ideal_file: File name of the ideal functions.
        test_file: File name of the test data.
        database_file: File name of the SQLite database.
        dashboard_file: File name of the Bokeh HTML dashboard.
        threshold_factor: Multiplier of the largest training deviation.
        x_decimals: Rounding precision used to align x-values.
    """

    data_dir: Path
    output_dir: Path
    training_file: str = "train.csv"
    ideal_file: str = "ideal.csv"
    test_file: str = "test.csv"
    database_file: str = "assignment.db"
    dashboard_file: str = "visualization.html"
    threshold_factor: float = THRESHOLD_FACTOR
    x_decimals: int = X_DECIMALS

    @property
    def training_path(self) -> Path:
        """Path of the training CSV file."""
        return self.data_dir / self.training_file

    @property
    def ideal_path(self) -> Path:
        """Path of the ideal-function CSV file."""
        return self.data_dir / self.ideal_file

    @property
    def test_path(self) -> Path:
        """Path of the test CSV file."""
        return self.data_dir / self.test_file

    @property
    def database_path(self) -> Path:
        """Path of the SQLite database file."""
        return self.output_dir / self.database_file

    @property
    def dashboard_path(self) -> Path:
        """Path of the HTML dashboard."""
        return self.output_dir / self.dashboard_file
