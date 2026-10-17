"""Unit tests for the SQLite persistence layer in ``src.storage``."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import inspect

from src.domain import Assignment
from src.exceptions import DatabaseOperationError
from src.storage import Database, mapping_table, training_table


@pytest.fixture
def database(tmp_path: Path) -> Iterator[Database]:
    """Fresh database with the task schema in a temporary folder."""
    with Database(tmp_path / "nested" / "test.db") as db:
        db.rebuild_schema()
        yield db


def training_frame(xs: list[float]) -> pd.DataFrame:
    """Build a training table with the given x-values and constant y-values."""
    return pd.DataFrame({"x": xs, **{f"y{i}": [0.5] * len(xs) for i in range(1, 5)}})


@pytest.mark.parametrize(
    ("table", "columns"),
    [("training_data", 5), ("ideal_functions", 51), ("test_mapping", 4)],
)
def test_table_shapes_match_the_task(database: Database, table: str, columns: int) -> None:
    """The three tables have 5, 51 and 4 columns as required by the task."""
    assert len(inspect(database.engine).get_columns(table)) == columns


def test_parent_folder_is_created(database: Database) -> None:
    """The folder of the database file is created if it does not exist."""
    assert database.path.parent.is_dir()


def test_frame_round_trip(database: Database) -> None:
    """Rows written with ``insert_frame`` are read back unchanged and ordered by x."""
    database.insert_frame(training_table, training_frame([1.0, 2.0]))
    stored = database.read_table(training_table)
    assert stored["x"].tolist() == [1.0, 2.0]


def test_assignments_round_trip_with_repeated_x(database: Database) -> None:
    """Mapped points with repeated x-values are stored in the four task columns."""
    database.insert_assignments([Assignment(1.0, 2.0, 0.1, 13), Assignment(1.0, 3.0, 0.2, 24)])
    stored = database.read_table(mapping_table)
    assert list(stored.columns) == ["x", "y", "delta_y", "ideal_func_no"]
    assert stored["ideal_func_no"].tolist() == [13, 24]


def test_empty_insert_is_a_no_op(database: Database) -> None:
    """Inserting no rows leaves the table empty without error."""
    database.insert_assignments([])
    assert database.read_table(mapping_table).empty


def test_rebuild_discards_previous_rows(database: Database) -> None:
    """Rebuilding the schema removes rows of an earlier run."""
    database.insert_assignments([Assignment(1.0, 2.0, 0.1, 13)])
    database.rebuild_schema()
    assert database.read_table(mapping_table).empty


def test_failed_insert_rolls_back_the_whole_batch(database: Database) -> None:
    """A failing row rolls back the whole insertion."""
    with pytest.raises(DatabaseOperationError, match="training_data"):
        database.insert_frame(training_table, training_frame([1.0, 1.0]))  # duplicate key
    assert database.read_table(training_table).empty


def test_reading_a_missing_table_raises(tmp_path: Path) -> None:
    """Reading a table that does not exist raises ``DatabaseOperationError``."""
    with Database(tmp_path / "empty.db") as db, pytest.raises(DatabaseOperationError):
        db.read_table(mapping_table)
