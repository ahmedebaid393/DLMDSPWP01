"""Unit tests for the column schema in ``src.ingestion.schema``."""

from __future__ import annotations

import pytest

from src.ingestion.schema import IDEAL_COLUMNS, TRAINING_COLUMNS, function_number


def test_column_layout_matches_the_task() -> None:
    """The training and ideal layouts have 5 and 51 columns."""
    assert TRAINING_COLUMNS == ("x", "y1", "y2", "y3", "y4")
    assert len(IDEAL_COLUMNS) == 51
    assert IDEAL_COLUMNS[-1] == "y50"


def test_function_number_parses_column_names() -> None:
    """The function number is parsed from a column name."""
    assert function_number("y13") == 13


@pytest.mark.parametrize("name", ["x", "y", "yy3", "z13"])
def test_function_number_rejects_other_names(name: str) -> None:
    """Names that are not function columns raise ``ValueError``."""
    with pytest.raises(ValueError, match="Not a function column"):
        function_number(name)
