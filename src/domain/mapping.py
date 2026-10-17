"""Threshold-based mapping of test points onto the selected ideal functions.

A point is assigned to a selected function if its absolute deviation does not
exceed that function's threshold (task, footnote **). The task does not say
what happens when several functions qualify; the smallest deviation wins and an
exact tie resolves to the lowest ideal-function number.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import pandas as pd

from src.config import X_DECIMALS
from src.domain.models import Assignment, FunctionMatch, MappingResult
from src.exceptions import MatchingError
from src.ingestion.schema import X_COLUMN, Point


class TestPointMapper:
    """Maps test points onto a fixed set of selected ideal functions."""

    __test__ = False  # not a pytest test class

    def __init__(
        self,
        matches: Iterable[FunctionMatch],
        ideal: pd.DataFrame,
        *,
        x_decimals: int = X_DECIMALS,
    ) -> None:
        """Build an x-to-y lookup table for every selected ideal function.

        Args:
            matches: Selected functions with their thresholds.
            ideal: Ideal-function table.
            x_decimals: Rounding precision used to align test x values with the grid.

        Raises:
            MatchingError: If no match is given or a selected column is missing.
        """
        self._matches = tuple(sorted(matches, key=lambda m: m.ideal_number))
        if not self._matches:
            raise MatchingError("At least one selected ideal function is required.")
        missing = [m.ideal_column for m in self._matches if m.ideal_column not in ideal.columns]
        if missing:
            raise MatchingError(f"Ideal table lacks selected columns: {missing}.")

        self._x_decimals = x_decimals
        keys = ideal[X_COLUMN].round(x_decimals).tolist()
        self._lookup: Mapping[str, Mapping[float, float]] = {
            m.ideal_column: dict(zip(keys, ideal[m.ideal_column].tolist())) for m in self._matches
        }

    def map_point(self, x: float, y: float) -> Assignment | None:
        """Map one test point.

        Args:
            x: Test x value; must lie on the ideal-function grid.
            y: Test y value.

        Returns:
            The best qualifying assignment, or ``None`` if no function qualifies.

        Raises:
            MatchingError: If ``x`` is not on the grid.
        """
        key = round(x, self._x_decimals)
        best: Assignment | None = None
        for match in self._matches:
            ideal_y = self._lookup[match.ideal_column].get(key)
            if ideal_y is None:
                raise MatchingError(
                    f"x={x} is not on the ideal-function grid (tolerance 1e-{self._x_decimals})."
                )
            deviation = abs(y - ideal_y)
            if deviation <= match.threshold and (best is None or deviation < best.delta_y):
                best = Assignment(x=x, y=y, delta_y=deviation, ideal_number=match.ideal_number)
        return best

    def map_all(self, points: Iterable[Point]) -> MappingResult:
        """Map every point of an iterable, consuming it lazily.

        Args:
            points: Test points, typically ``TestDataset.stream()``.

        Returns:
            Assigned and unassigned points in input order.
        """
        assigned: list[Assignment] = []
        unassigned: list[Point] = []
        for x, y in points:
            assignment = self.map_point(x, y)
            if assignment is None:
                unassigned.append((x, y))
            else:
                assigned.append(assignment)
        return MappingResult(assigned=tuple(assigned), unassigned=tuple(unassigned))
