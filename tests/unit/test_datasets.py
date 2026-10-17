"""Unit tests for the CSV dataset classes in ``src.ingestion.datasets``."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from pathlib import Path

import pytest

from src.exceptions import DataLoadingError, DataValidationError
from src.ingestion import CsvDataset, IdealDataset, TestDataset, TrainingDataset

CsvWriter = Callable[[str, str], Path]

TRAIN_HEADER = "x,y1,y2,y3,y4"
IDEAL_HEADER = "x," + ",".join(f"y{i}" for i in range(1, 51))


class TestHierarchy:
    """Inheritance structure of the dataset classes."""

    def test_base_class_is_abstract(self) -> None:
        """``CsvDataset`` cannot be instantiated because it is abstract."""
        assert inspect.isabstract(CsvDataset)

    @pytest.mark.parametrize("cls", [TrainingDataset, IdealDataset, TestDataset])
    def test_concrete_datasets_inherit_from_base(self, cls: type[CsvDataset]) -> None:
        """Every concrete dataset derives from ``CsvDataset`` and is instantiable."""
        assert issubclass(cls, CsvDataset)
        assert not inspect.isabstract(cls)


class TestLoad:
    """Loading and validation of the training and ideal files."""

    def test_valid_training_file_is_loaded_and_sorted(self, write_csv: CsvWriter) -> None:
        """A valid training file is loaded with five columns and sorted by x."""
        path = write_csv("train.csv", f"{TRAIN_HEADER}\n2,1,1,1,1\n1,2,2,2,2\n")
        frame = TrainingDataset(path).load()
        assert frame.shape == (2, 5)
        assert frame["x"].tolist() == [1.0, 2.0]

    def test_valid_ideal_file_is_loaded(self, write_csv: CsvWriter) -> None:
        """A valid ideal file is loaded with 51 columns."""
        row = "1," + ",".join("0" for _ in range(50))
        frame = IdealDataset(write_csv("ideal.csv", f"{IDEAL_HEADER}\n{row}\n")).load()
        assert frame.shape == (1, 51)

    def test_missing_file(self, tmp_path: Path) -> None:
        """A missing file raises ``DataLoadingError``."""
        with pytest.raises(DataLoadingError, match="not found"):
            TrainingDataset(tmp_path / "absent.csv").load()

    def test_empty_file(self, write_csv: CsvWriter) -> None:
        """An empty file raises ``DataLoadingError``."""
        with pytest.raises(DataLoadingError, match="empty"):
            TrainingDataset(write_csv("train.csv", "")).load()

    @pytest.mark.parametrize(
        ("content", "message"),
        [
            ("x,a,b,c,d\n1,2,3,4,5\n", "Unexpected header"),
            (f"{TRAIN_HEADER}\n1,2,abc,4,5\n", "Non-numeric"),
            (f"{TRAIN_HEADER}\n1,2,,4,5\n", "missing values"),
            (f"{TRAIN_HEADER}\n1,2,3,4,5\n1,2,3,4,5\n", "duplicate x"),
            (f"{TRAIN_HEADER}\n", "no data rows"),
        ],
    )
    def test_invalid_training_content(
        self, write_csv: CsvWriter, content: str, message: str
    ) -> None:
        """Wrong headers, non-numeric, missing or duplicate values are rejected."""
        with pytest.raises(DataValidationError, match=message):
            TrainingDataset(write_csv("train.csv", content)).load()

    def test_ideal_requires_fifty_functions(self, write_csv: CsvWriter) -> None:
        """An ideal file without the 50 function columns is rejected."""
        with pytest.raises(DataValidationError, match="Unexpected header"):
            IdealDataset(write_csv("ideal.csv", "x,y1\n1,2\n")).load()


class TestStream:
    """Line-by-line streaming of the test file."""

    def test_yields_rows_lazily_in_file_order(self, write_csv: CsvWriter) -> None:
        """``stream()`` is a generator that yields rows in file order, repeats allowed."""
        stream = TestDataset(write_csv("test.csv", "x,y\n1.5,2.5\n1.5,3.5\n")).stream()
        assert inspect.isgenerator(stream)
        assert next(stream) == (1.5, 2.5)
        assert list(stream) == [(1.5, 3.5)]  # repeated x is allowed

    @pytest.mark.parametrize(
        ("content", "message"),
        [
            ("a,b\n1,2\n", "Unexpected header"),
            ("x,y\n1,2\nfoo,3\n", "test.csv:3: non-numeric"),
            ("x,y\n1\n", "expected 2 fields"),
            ("x,y\n1,inf\n", "non-finite"),
        ],
    )
    def test_invalid_rows(self, write_csv: CsvWriter, content: str, message: str) -> None:
        """Malformed rows raise ``DataValidationError`` naming the line."""
        with pytest.raises(DataValidationError, match=message):
            list(TestDataset(write_csv("test.csv", content)).stream())

    def test_missing_file(self, tmp_path: Path) -> None:
        """Streaming a missing file raises ``DataLoadingError``."""
        with pytest.raises(DataLoadingError):
            list(TestDataset(tmp_path / "none.csv").stream())

    def test_repr_names_the_file(self, tmp_path: Path) -> None:
        """The representation of a dataset names its file."""
        assert "test.csv" in repr(TestDataset(tmp_path / "test.csv"))
