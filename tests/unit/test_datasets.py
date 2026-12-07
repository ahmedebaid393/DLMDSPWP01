"""Focused unit tests for CSV ingestion, schema validation, and streaming."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from src.exceptions import DataLoadingError, DataValidationError
from src.ingestion import (
    CsvDataset,
    FunctionTableDataset,
    IdealDataset,
    TestDataset,
    TrainingDataset,
)
from src.ingestion.schema import IDEAL_COLUMNS, TEST_COLUMNS, TRAINING_COLUMNS, function_number
from tests.conftest import CsvWriter


def test_dataset_inheritance_and_abstract_contract(tmp_path: Path) -> None:
    """Verify the abstract base class contract and concrete subclass hierarchy."""
    with pytest.raises(TypeError):
        CsvDataset(tmp_path / "any.csv")  # type: ignore[abstract]

    assert issubclass(FunctionTableDataset, CsvDataset)
    assert issubclass(TrainingDataset, FunctionTableDataset)
    assert issubclass(IdealDataset, FunctionTableDataset)
    assert issubclass(TestDataset, CsvDataset)
    assert not issubclass(TestDataset, FunctionTableDataset)


def test_training_and_ideal_load_valid_data(write_csv: CsvWriter) -> None:
    """Verify valid training and ideal CSV files load as sorted float DataFrames."""
    train_path = write_csv("train.csv", "x,y1,y2,y3,y4\n2,1,2,3,4\n1,5,6,7,8\n")
    train_frame = TrainingDataset(train_path).load()
    assert tuple(train_frame.columns) == TRAINING_COLUMNS
    assert train_frame["x"].tolist() == [1.0, 2.0]

    ideal_header = ",".join(IDEAL_COLUMNS)
    ideal_row = ",".join(["0.0"] + ["1.0"] * 50)
    ideal_path = write_csv("ideal.csv", f"{ideal_header}\n{ideal_row}\n")
    ideal_frame = IdealDataset(ideal_path).load()
    assert len(ideal_frame.columns) == 51
    assert function_number("y13") == 13
    with pytest.raises(ValueError, match="Not a function column"):
        function_number("x")


def test_load_rejects_missing_empty_and_invalid_files(
    tmp_path: Path, write_csv: CsvWriter
) -> None:
    """Verify DataLoadingError and DataValidationError on malformed training inputs."""
    with pytest.raises(DataLoadingError, match="not found"):
        TrainingDataset(tmp_path / "missing.csv").load()

    empty_path = write_csv("empty.csv", "")
    with pytest.raises(DataLoadingError, match="empty"):
        TrainingDataset(empty_path).load()

    invalid_cases = [
        ("bad_header.csv", "x,a,b,c,d\n1,2,3,4,5\n", "Unexpected header"),
        ("non_num.csv", "x,y1,y2,y3,y4\n1,2,abc,4,5\n", "Non-numeric"),
        ("missing_val.csv", "x,y1,y2,y3,y4\n1,2,,4,5\n", "missing values"),
        ("dup_x.csv", "x,y1,y2,y3,y4\n1,2,3,4,5\n1,2,3,4,5\n", "duplicate x"),
        ("no_rows.csv", "x,y1,y2,y3,y4\n", "no data rows"),
    ]
    for name, content, pattern in invalid_cases:
        with pytest.raises(DataValidationError, match=pattern):
            TrainingDataset(write_csv(name, content)).load()


def test_stream_yields_rows_lazily_in_order(write_csv: CsvWriter) -> None:
    """Verify TestDataset.stream returns a generator preserving repeated x-values."""
    test_path = write_csv("test.csv", "x,y\n1.0,2.5\n1.0,-3.5\n2.0,4.0\n")
    dataset = TestDataset(test_path)
    assert dataset.columns == TEST_COLUMNS

    stream = dataset.stream()
    assert inspect.isgenerator(stream)
    assert list(stream) == [(1.0, 2.5), (1.0, -3.5), (2.0, 4.0)]


def test_stream_rejects_malformed_rows(write_csv: CsvWriter) -> None:
    """Verify line-numbered validation errors for bad test CSV rows."""
    bad_cases = [
        ("bad_hdr.csv", "a,b\n1,2\n", "Unexpected header"),
        ("bad_num.csv", "x,y\n1,2\nfoo,3\n", "bad_num.csv:3: non-numeric"),
        ("bad_len.csv", "x,y\n1\n", "expected 2 fields"),
        ("bad_inf.csv", "x,y\n1,inf\n", "non-finite"),
    ]
    for name, content, pattern in bad_cases:
        with pytest.raises(DataValidationError, match=pattern):
            list(TestDataset(write_csv(name, content)).stream())
