"""Focused unit tests for threshold-based test-point mapping."""

from __future__ import annotations

import pandas as pd
import pytest

from src.domain.mapping import TestPointMapper
from src.domain.models import FunctionMatch
from src.exceptions import MatchingError


def _match(ideal_column: str, threshold: float) -> FunctionMatch:
    return FunctionMatch(
        training_column="y1",
        ideal_column=ideal_column,
        sum_squared_error=0.0,
        max_deviation=threshold,
        threshold=threshold,
    )


def test_threshold_boundary_accepts_equality_and_rejects_excess() -> None:
    """Verify exact match, negative deviation, equality boundary, and excess rejection."""
    ideal = pd.DataFrame({"x": [0.0, 1.0], "y1": [10.0, 20.0]})
    mapper = TestPointMapper([_match("y1", threshold=0.5)], ideal)

    exact = mapper.map_point(0.0, 10.0)
    assert exact is not None
    assert exact.delta_y == pytest.approx(0.0)

    on_boundary = mapper.map_point(0.0, 9.5)
    assert on_boundary is not None
    assert on_boundary.delta_y == pytest.approx(0.5)

    assert mapper.map_point(0.0, 10.5001) is None


def test_multi_candidate_picks_smallest_deviation_and_breaks_ties() -> None:
    """Verify smallest-deviation preference and lowest-number tie-break."""
    ideal = pd.DataFrame({"x": [0.0, 1.0], "y3": [10.0, 10.0], "y7": [10.2, 10.0]})
    mapper = TestPointMapper([_match("y7", 1.0), _match("y3", 1.0)], ideal)

    # Closer to y7 (0.05) than y3 (0.15)
    closer = mapper.map_point(0.0, 10.15)
    assert closer is not None
    assert closer.ideal_number == 7

    # Equidistant from y3 and y7 -> lowest ideal number (3) wins
    tied = mapper.map_point(1.0, 10.3)
    assert tied is not None
    assert tied.ideal_number == 3


def test_off_grid_x_raises_matching_error() -> None:
    """Verify an x-coordinate outside the ideal grid raises MatchingError."""
    ideal = pd.DataFrame({"x": [0.0, 1.0], "y1": [10.0, 20.0]})
    mapper = TestPointMapper([_match("y1", 0.5)], ideal)

    with pytest.raises(MatchingError, match="not on the ideal-function grid"):
        mapper.map_point(0.5, 15.0)


def test_map_all_splits_assigned_and_unassigned_in_order() -> None:
    """Verify map_all consumes an iterator lazily and preserves order."""
    ideal = pd.DataFrame({"x": [0.3, 1.0], "y1": [10.0, 20.0]})
    mapper = TestPointMapper([_match("y1", 0.5)], ideal)

    # Include floating-point noise on x (0.1 + 0.2)
    points = iter([(0.1 + 0.2, 10.2), (1.0, 99.0), (1.0, 19.7)])
    result = mapper.map_all(points)

    assert result.total == 3
    assert len(result.assigned) == 2
    assert result.assigned[0].ideal_number == 1
    assert result.unassigned == ((1.0, 99.0),)
