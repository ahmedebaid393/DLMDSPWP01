"""Integration tests for the complete workflow in ``src.pipeline``."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import Table

from src.config import PipelineConfig
from src.exceptions import DataLoadingError, IdealFunctionsError
from src.pipeline import run_pipeline
from src.storage import Database, ideal_table, mapping_table, training_table

pytestmark = pytest.mark.integration


def table_sizes(path: Path) -> tuple[int, int, int]:
    """Return the row counts of the three task tables."""
    with Database(path) as db:
        return (
            len(db.read_table(training_table)),
            len(db.read_table(ideal_table)),
            len(db.read_table(mapping_table)),
        )


def test_end_to_end_on_synthetic_data(
    synthetic_config: PipelineConfig, synthetic_true_ideals: tuple[int, ...]
) -> None:
    """The pipeline recovers the known ideal functions and fills all three tables."""
    result = run_pipeline(synthetic_config)

    assert tuple(m.ideal_number for m in result.matches) == synthetic_true_ideals
    assert (len(result.mapping.assigned), len(result.mapping.unassigned)) == (2, 1)
    assert table_sizes(result.database_path) == (20, 20, 2)
    assert result.dashboard_path.is_file()


def test_selection_and_mapping_use_the_database_tables(
    synthetic_config: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Selection and mapping read their input from Tables 1 and 2."""
    tables_read: list[str] = []
    original_read = Database.read_table

    def recording_read(self: Database, table: Table) -> pd.DataFrame:
        """Record the table name and delegate to the original method."""
        tables_read.append(table.name)
        return original_read(self, table)

    monkeypatch.setattr(Database, "read_table", recording_read)
    run_pipeline(synthetic_config)

    assert tables_read == [training_table.name, ideal_table.name]


def test_rerun_is_idempotent(synthetic_config: PipelineConfig) -> None:
    """A second run produces the same database content."""
    run_pipeline(synthetic_config)
    result = run_pipeline(synthetic_config)
    assert table_sizes(result.database_path) == (20, 20, 2)


def test_missing_inputs_raise_a_package_error(tmp_path: Path) -> None:
    """Missing input files raise a project exception."""
    config = PipelineConfig(data_dir=tmp_path, output_dir=tmp_path / "out")
    with pytest.raises(DataLoadingError) as info:
        run_pipeline(config)
    assert isinstance(info.value, IdealFunctionsError)


@pytest.mark.course_data
def test_course_dataset(course_data_dir: Path, tmp_path: Path) -> None:
    """The pipeline runs on the course dataset if it is available."""
    result = run_pipeline(PipelineConfig(data_dir=course_data_dir, output_dir=tmp_path))
    assert len(result.matches) == 4
    assert result.mapping.total == 100
