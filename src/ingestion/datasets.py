"""CSV datasets.

:class:`CsvDataset` is an abstract base class that owns file access and schema
validation. Concrete subclasses only declare their schema and add
dataset-specific rules; :class:`TestDataset` additionally streams its rows.
"""

from __future__ import annotations

import csv
import math
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from pathlib import Path

import pandas as pd

from src.exceptions import DataLoadingError, DataValidationError
from src.ingestion.schema import (
    IDEAL_COLUMNS,
    TEST_COLUMNS,
    TRAINING_COLUMNS,
    X_COLUMN,
    Point,
)


class CsvDataset(ABC):
    """Abstract CSV dataset with shared loading and validation logic."""

    def __init__(self, path: Path) -> None:
        """Bind the dataset to a file.

        Args:
            path: Location of the CSV file. The file is not opened yet.
        """
        self.path = path

    def __repr__(self) -> str:
        """Return a developer-friendly representation."""
        return f"{type(self).__name__}(path={str(self.path)!r})"

    @property
    @abstractmethod
    def columns(self) -> tuple[str, ...]:
        """Exact, ordered column names the file must contain."""

    def load(self) -> pd.DataFrame:
        """Read the whole file into a validated, all-float DataFrame.

        Returns:
            The validated data.

        Raises:
            DataLoadingError: If the file is missing, empty or unreadable.
            DataValidationError: If the schema or the values are invalid.
        """
        self._ensure_readable()
        try:
            frame = pd.read_csv(self.path)
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise DataLoadingError(f"Cannot read {self.path}: {exc}") from exc

        frame.columns = [str(name).strip() for name in frame.columns]
        self._validate_header(list(frame.columns))
        try:
            frame = frame.astype(float)
        except (TypeError, ValueError) as exc:
            raise DataValidationError(f"Non-numeric value in {self.path.name}: {exc}") from exc
        if frame.empty:
            raise DataValidationError(f"{self.path.name} contains no data rows.")
        if frame.isna().to_numpy().any():
            raise DataValidationError(f"{self.path.name} contains missing values.")
        return self._validate_frame(frame)

    def _validate_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Apply dataset-specific checks; the default accepts the frame unchanged."""
        return frame

    def _ensure_readable(self) -> None:
        if not self.path.is_file():
            raise DataLoadingError(
                f"Input file not found: {self.path}. Check the --data-dir argument."
            )
        if self.path.stat().st_size == 0:
            raise DataLoadingError(f"Input file is empty: {self.path}.")

    def _validate_header(self, header: Sequence[str]) -> None:
        found = tuple(name.strip() for name in header)
        if found != self.columns:
            raise DataValidationError(
                f"Unexpected header in {self.path.name}: expected {len(self.columns)} columns "
                f"{', '.join(self.columns[:3])}, ..., found {len(found)} columns "
                f"{', '.join(found[:3])}, ..."
            )


class FunctionTableDataset(CsvDataset, ABC):
    """A table of functions sampled on a common, strictly unique x grid."""

    def _validate_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        if frame[X_COLUMN].duplicated().any():
            raise DataValidationError(f"{self.path.name} contains duplicate x values.")
        return frame.sort_values(X_COLUMN, ignore_index=True)


class TrainingDataset(FunctionTableDataset):
    """The four training functions (``x, y1 ... y4``)."""

    @property
    def columns(self) -> tuple[str, ...]:
        """Training schema."""
        return TRAINING_COLUMNS


class IdealDataset(FunctionTableDataset):
    """The fifty candidate ideal functions (``x, y1 ... y50``)."""

    @property
    def columns(self) -> tuple[str, ...]:
        """Ideal-function schema."""
        return IDEAL_COLUMNS


class TestDataset(CsvDataset):
    """Test observations (``x, y``); x values may repeat."""

    __test__ = False  # not a pytest test class

    @property
    def columns(self) -> tuple[str, ...]:
        """Test-data schema."""
        return TEST_COLUMNS

    def stream(self) -> Iterator[Point]:
        """Yield validated ``(x, y)`` pairs one line at a time.

        Yields:
            The next test point, in file order.

        Raises:
            DataLoadingError: If the file cannot be opened.
            DataValidationError: If the header or a row is invalid.
        """
        self._ensure_readable()
        try:
            handle = self.path.open(newline="", encoding="utf-8")
        except OSError as exc:
            raise DataLoadingError(f"Cannot open {self.path}: {exc}") from exc

        with handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header is None:
                raise DataValidationError(f"{self.path.name} has no header.")
            self._validate_header(header)
            for line_number, row in enumerate(reader, start=2):
                yield self._parse_row(row, line_number)

    def _parse_row(self, row: Sequence[str], line_number: int) -> Point:
        if len(row) != len(self.columns):
            raise DataValidationError(
                f"{self.path.name}:{line_number}: expected {len(self.columns)} fields, "
                f"got {len(row)}."
            )
        try:
            x_value, y_value = float(row[0]), float(row[1])
        except ValueError as exc:
            raise DataValidationError(
                f"{self.path.name}:{line_number}: non-numeric value in {list(row)}."
            ) from exc
        if not (math.isfinite(x_value) and math.isfinite(y_value)):
            raise DataValidationError(
                f"{self.path.name}:{line_number}: non-finite value in {list(row)}."
            )
        return x_value, y_value
