"""Column layout of the input files, shared by the loaders and the database schema."""

from __future__ import annotations

from typing import Final

#: A test observation ``(x, y)``.
Point = tuple[float, float]

X_COLUMN: Final[str] = "x"
TEST_Y_COLUMN: Final[str] = "y"

TRAINING_FUNCTION_COUNT: Final[int] = 4
IDEAL_FUNCTION_COUNT: Final[int] = 50


def function_columns(count: int) -> tuple[str, ...]:
    """Return the y-column names ``y1 ... y<count>``.

    Args:
        count: Number of function columns.

    Returns:
        The ordered column names.
    """
    return tuple(f"y{index}" for index in range(1, count + 1))


def function_number(column: str) -> int:
    """Return the numeric index of a function column, e.g. ``13`` for ``"y13"``.

    Args:
        column: A column name of the form ``y<n>``.

    Raises:
        ValueError: If the name does not follow that pattern.
    """
    if not column.startswith("y") or not column[1:].isdigit():
        raise ValueError(f"Not a function column: {column!r}")
    return int(column[1:])


TRAINING_COLUMNS: Final[tuple[str, ...]] = (X_COLUMN, *function_columns(TRAINING_FUNCTION_COUNT))
IDEAL_COLUMNS: Final[tuple[str, ...]] = (X_COLUMN, *function_columns(IDEAL_FUNCTION_COUNT))
TEST_COLUMNS: Final[tuple[str, ...]] = (X_COLUMN, TEST_Y_COLUMN)
