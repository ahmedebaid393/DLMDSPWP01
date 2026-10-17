"""SQLAlchemy Core definitions of the three task tables (task, Tables 1-3)."""

from __future__ import annotations

from typing import Final

from sqlalchemy import Column, Float, Integer, MetaData, Table

from src.ingestion.schema import (
    IDEAL_FUNCTION_COUNT,
    TRAINING_FUNCTION_COUNT,
    X_COLUMN,
    function_columns,
)

metadata: Final = MetaData()

training_table: Final = Table(
    "training_data",
    metadata,
    Column(X_COLUMN, Float, primary_key=True),
    *(Column(name, Float, nullable=False) for name in function_columns(TRAINING_FUNCTION_COUNT)),
)

ideal_table: Final = Table(
    "ideal_functions",
    metadata,
    Column(X_COLUMN, Float, primary_key=True),
    *(Column(name, Float, nullable=False) for name in function_columns(IDEAL_FUNCTION_COUNT)),
)

# Exactly the four prescribed columns. Test x values repeat, so there is no
# natural key; SQLite still provides an implicit rowid.
mapping_table: Final = Table(
    "test_mapping",
    metadata,
    Column("x", Float, nullable=False),
    Column("y", Float, nullable=False),
    Column("delta_y", Float, nullable=False),
    Column("ideal_func_no", Integer, nullable=False),
)
