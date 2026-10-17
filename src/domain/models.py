"""Immutable value objects produced by the domain layer."""

from __future__ import annotations

from dataclasses import dataclass

from src.ingestion.schema import Point, function_number


@dataclass(frozen=True)
class FunctionMatch:
    """A training function paired with its least-squares ideal function.

    Attributes:
        training_column: Training column, e.g. ``"y1"``.
        ideal_column: Selected ideal column, e.g. ``"y13"``.
        sum_squared_error: Value of the least-squares criterion.
        max_deviation: Largest absolute training-vs-ideal deviation.
        threshold: Mapping threshold derived from ``max_deviation``.
    """

    training_column: str
    ideal_column: str
    sum_squared_error: float
    max_deviation: float
    threshold: float

    @property
    def ideal_number(self) -> int:
        """Number of the selected ideal function, e.g. ``13`` for ``"y13"``."""
        return function_number(self.ideal_column)


@dataclass(frozen=True)
class Assignment:
    """A test point mapped onto one ideal function.

    Attributes:
        x: Test x value.
        y: Test y value.
        delta_y: Absolute deviation from the assigned ideal function.
        ideal_number: Number of the assigned ideal function.
    """

    x: float
    y: float
    delta_y: float
    ideal_number: int


@dataclass(frozen=True)
class MappingResult:
    """Outcome of mapping a whole test stream.

    Attributes:
        assigned: Points that satisfied the criterion, in input order.
        unassigned: Points that satisfied it for no function, in input order.
    """

    assigned: tuple[Assignment, ...]
    unassigned: tuple[Point, ...]

    @property
    def total(self) -> int:
        """Number of processed test points."""
        return len(self.assigned) + len(self.unassigned)

    def assigned_to(self, ideal_number: int) -> tuple[Assignment, ...]:
        """Return the points assigned to a given ideal function."""
        return tuple(a for a in self.assigned if a.ideal_number == ideal_number)
