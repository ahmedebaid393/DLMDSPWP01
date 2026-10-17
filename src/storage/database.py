"""SQLite persistence for the task tables.

The database is rebuilt from scratch on every run, so repeated runs are
idempotent. Every bulk write runs in a single transaction.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any

import pandas as pd
from sqlalchemy import Table, create_engine, insert, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from src.domain.models import Assignment
from src.exceptions import DatabaseOperationError
from src.storage.tables import mapping_table, metadata


class Database:
    """Owns the SQLAlchemy engine for one SQLite file.

    Use it as a context manager so that pooled connections are always released::

        with Database(path) as db:
            db.rebuild_schema()
    """

    def __init__(self, path: Path) -> None:
        """Create the engine; the file itself is created on first use.

        Args:
            path: Location of the SQLite file. Parent folders are created.

        Raises:
            DatabaseOperationError: If the folder or the engine cannot be created.
        """
        self.path = path
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._engine: Engine = create_engine(f"sqlite:///{path}")
        except (OSError, SQLAlchemyError) as exc:
            raise DatabaseOperationError(f"Cannot open database {path}: {exc}") from exc

    def __enter__(self) -> Database:
        """Return the open database."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release all pooled connections."""
        self.close()

    @property
    def engine(self) -> Engine:
        """Underlying SQLAlchemy engine (for inspection in tests and tools)."""
        return self._engine

    def rebuild_schema(self) -> None:
        """Drop and re-create all task tables.

        Raises:
            DatabaseOperationError: If the schema cannot be created.
        """
        try:
            metadata.drop_all(self._engine)
            metadata.create_all(self._engine)
        except SQLAlchemyError as exc:
            raise DatabaseOperationError(f"Cannot create schema: {exc}") from exc

    def insert_frame(self, table: Table, frame: pd.DataFrame) -> None:
        """Insert all rows of a DataFrame into ``table`` atomically.

        Args:
            table: Target table; its column names must match the frame's.
            frame: Rows to insert.

        Raises:
            DatabaseOperationError: If any row fails; no row is kept.
        """
        self._insert(table, frame.to_dict(orient="records"))

    def insert_assignments(self, assignments: Iterable[Assignment]) -> None:
        """Insert mapped test points into ``test_mapping`` atomically.

        Args:
            assignments: Mapped test points.

        Raises:
            DatabaseOperationError: If any row fails; no row is kept.
        """
        rows = [
            {"x": a.x, "y": a.y, "delta_y": a.delta_y, "ideal_func_no": a.ideal_number}
            for a in assignments
        ]
        self._insert(mapping_table, rows)

    def read_table(self, table: Table) -> pd.DataFrame:
        """Return the full content of ``table``, ordered by its primary key if it has one.

        Raises:
            DatabaseOperationError: If the query fails.
        """
        query = select(table).order_by(*table.primary_key.columns)
        try:
            with self._engine.connect() as connection:
                return pd.read_sql(query, connection)
        except SQLAlchemyError as exc:
            raise DatabaseOperationError(f"Cannot read {table.name}: {exc}") from exc

    def close(self) -> None:
        """Release all pooled connections."""
        self._engine.dispose()

    def _insert(self, table: Table, rows: Sequence[Mapping[str, Any]]) -> None:
        if not rows:
            return
        try:
            with self._engine.begin() as connection:
                connection.execute(insert(table), list(rows))
        except SQLAlchemyError as exc:
            raise DatabaseOperationError(f"Cannot insert into {table.name}: {exc}") from exc
