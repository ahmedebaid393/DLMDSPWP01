"""Unit tests for the test-point mapping rule in ``src.domain.mapping``."""

from __future__ import annotations

import math
from collections.abc import Callable

import pandas as pd
import pytest

from src.domain import FunctionMatch, TestPointMapper
from src.exceptions import MatchingError

MapperFactory = Callable[[float, float], TestPointMapper]


@pytest.fixture
def make_mapper() -> MapperFactory:
    """Mapper over two flat ideal functions, y1 = 0 and y2 = 1, with given thresholds."""
    ideal = pd.DataFrame({"x": [0.0, 1.0, 2.0], "y1": [0.0] * 3, "y2": [1.0] * 3})

    def _factory(threshold_1: float, threshold_2: float) -> TestPointMapper:
        matches = [
            FunctionMatch("y1", "y1", 0.0, threshold_1 / math.sqrt(2), threshold_1),
            FunctionMatch("y2", "y2", 0.0, threshold_2 / math.sqrt(2), threshold_2),
        ]
        return TestPointMapper(matches, ideal)

    return _factory


def test_exact_match(make_mapper: MapperFactory) -> None:
    """A point lying on an ideal function is assigned with zero deviation."""
    result = make_mapper(0.5, 0.0).map_point(1.0, 0.0)
    assert result is not None
    assert (result.ideal_number, result.delta_y) == (1, 0.0)


def test_deviation_equal_to_threshold_is_accepted(make_mapper: MapperFactory) -> None:
    """A deviation equal to the threshold is accepted ("does not exceed")."""
    result = make_mapper(0.5, 0.1).map_point(0.0, 0.5)
    assert result is not None
    assert result.ideal_number == 1


def test_deviation_just_above_threshold_is_rejected(make_mapper: MapperFactory) -> None:
    """A deviation slightly above the threshold is rejected."""
    assert make_mapper(0.5, 0.1).map_point(0.0, 0.5000001) is None


def test_no_qualifying_function(make_mapper: MapperFactory) -> None:
    """A point far from all functions is not assigned."""
    assert make_mapper(0.1, 0.1).map_point(0.0, 10.0) is None


def test_smallest_deviation_wins(make_mapper: MapperFactory) -> None:
    """If several functions qualify, the one with the smallest deviation is chosen."""
    result = make_mapper(1.0, 1.0).map_point(0.0, 0.7)  # 0.7 from y1, 0.3 from y2
    assert result is not None
    assert result.ideal_number == 2
    assert result.delta_y == pytest.approx(0.3)


def test_exact_tie_resolves_to_lowest_number(make_mapper: MapperFactory) -> None:
    """An exact tie is resolved in favour of the lower ideal-function number."""
    result = make_mapper(1.0, 1.0).map_point(0.0, 0.5)
    assert result is not None
    assert result.ideal_number == 1


def test_deviation_is_absolute(make_mapper: MapperFactory) -> None:
    """The stored deviation is the absolute value of the difference."""
    result = make_mapper(0.5, 0.0).map_point(0.0, -0.4)
    assert result is not None
    assert result.delta_y == pytest.approx(0.4)


def test_x_with_float_noise_is_aligned(make_mapper: MapperFactory) -> None:
    """x-values that differ only by floating-point noise are matched to the grid."""
    assert make_mapper(1.0, 1.0).map_point(1.0 + 1e-9, 0.0) is not None


def test_x_off_grid_raises(make_mapper: MapperFactory) -> None:
    """An x-value that is not on the ideal-function grid raises ``MatchingError``."""
    with pytest.raises(MatchingError, match="not on the ideal-function grid"):
        make_mapper(1.0, 1.0).map_point(0.55, 0.0)


def test_map_all_preserves_order_and_splits(make_mapper: MapperFactory) -> None:
    """``map_all`` keeps the input order and separates assigned from unassigned points."""
    result = make_mapper(0.2, 0.2).map_all(iter([(0.0, 0.0), (1.0, 50.0), (2.0, 1.0)]))
    assert [a.ideal_number for a in result.assigned] == [1, 2]
    assert result.unassigned == ((1.0, 50.0),)
    assert result.total == 3
    assert len(result.assigned_to(2)) == 1


def test_requires_at_least_one_match() -> None:
    """A mapper without any selected function is rejected."""
    with pytest.raises(MatchingError, match="At least one"):
        TestPointMapper([], pd.DataFrame({"x": [0.0]}))


def test_rejects_unknown_ideal_column() -> None:
    """A selected ideal column missing from the table is rejected."""
    match = FunctionMatch("y1", "y9", 0.0, 0.1, 0.1)
    with pytest.raises(MatchingError, match="lacks selected columns"):
        TestPointMapper([match], pd.DataFrame({"x": [0.0], "y1": [0.0]}))
