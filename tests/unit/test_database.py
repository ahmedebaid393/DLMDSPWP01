"""Focused unit tests for SQLite persistence and SQLAlchemy schema integrity."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import inspect

from src.domain.models import Assignment
from src.exceptions import DatabaseOperationError
from src.storage import Database, ideal_table, mapping_table, training_table


def test_schema_matches_task_column_counts(tmp_path: Path) -> None:
    """Verify the three SQLite tables have exactly 5, 51, and 4 columns."""
    with Database(tmp_path / "schema.db") as db:
        db.rebuild_schema()
        inspector = inspect(db.engine)
        assert len(inspector.get_columns("training_data")) == 5
        assert len(inspector.get_columns("ideal_functions")) == 51
        assert len(inspector.get_columns("test_mapping")) == 4


def test_round_trip_and_repeated_x_in_mapping(tmp_path: Path) -> None:
    """Verify DataFrame/Assignment persistence, duplicate test x-values, and idempotent rebuild."""
    train_df = pd.DataFrame(
        {"x": [0.0, 1.0], "y1": [1.0, 2.0], "y2": [3.0, 4.0], "y3": [5.0, 6.0], "y4": [7.0, 8.0]}
    )
    assignments = [
        Assignment(x=1.0, y=2.1, delta_y=0.1, ideal_number=13),
        Assignment(x=1.0, y=5.9, delta_y=0.1, ideal_number=36),
    ]

    with Database(tmp_path / "roundtrip.db") as db:
        db.rebuild_schema()
        db.insert_frame(training_table, train_df)
        db.insert_assignments(assignments)

        assert len(db.read_table(training_table)) == 2
        stored_map = db.read_table(mapping_table)
        assert len(stored_map) == 2
        assert stored_map["ideal_func_no"].tolist() == [13, 36]

        # Rebuilding schema clears prior state cleanly
        db.rebuild_schema()
        assert db.read_table(training_table).empty
        assert db.read_table(ideal_table).empty


def test_failed_insert_rolls_back_atomically(tmp_path: Path) -> None:
    """Verify a failing bulk insert rolls back the entire transaction."""
    bad_df = pd.DataFrame(
        {"x": [0.0, 0.0], "y1": [1.0, 2.0], "y2": [1.0, 2.0], "y3": [1.0, 2.0], "y4": [1.0, 2.0]}
    )
    with Database(tmp_path / "rollback.db") as db:
        db.rebuild_schema()
        with pytest.raises(DatabaseOperationError, match="Cannot insert"):
            db.insert_frame(training_table, bad_df)
        assert db.read_table(training_table).empty
