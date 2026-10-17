"""Unit tests for the least-squares selection in ``src.domain.selection``."""

from __future__ import annotations

import math
from collections.abc import Callable

import pandas as pd
import pytest

from src.domain import IdealFunctionSelector
from src.exceptions import MatchingError

Tables = tuple[pd.DataFrame, pd.DataFrame]


@pytest.fixture
def tables() -> Tables:
    """Tiny tables with a hand-computable answer.

    Training y1 = 0: ideal y2 = 0.1 is best (SSE 4 * 0.01, max deviation 0.1).
    Training y2 = x: ideal y1 = x is an exact match (SSE 0).
    """
    x = [0.0, 1.0, 2.0, 3.0]
    training = pd.DataFrame({"x": x, "y1": [0.0] * 4, "y2": x})
    ideal = pd.DataFrame({"x": x, "y1": x, "y2": [0.1] * 4, "y3": [5.0] * 4})
    return training, ideal


def test_known_small_example(tables: Tables) -> None:
    """The selection, SSE, maximum deviation and threshold match a hand calculation."""
    first, second = IdealFunctionSelector(*tables).select()
    assert (first.ideal_column, second.ideal_column) == ("y2", "y1")
    assert first.sum_squared_error == pytest.approx(0.04)
    assert first.max_deviation == pytest.approx(0.1)
    assert first.threshold == pytest.approx(0.1 * math.sqrt(2))


def test_exact_match_has_zero_error(tables: Tables) -> None:
    """An exact match yields zero SSE and zero threshold."""
    second = IdealFunctionSelector(*tables).select()[1]
    assert second.sum_squared_error == 0.0
    assert second.threshold == 0.0


def test_threshold_factor_is_configurable(tables: Tables) -> None:
    """The threshold scales with the configured factor."""
    first = IdealFunctionSelector(*tables, threshold_factor=2.0).select()[0]
    assert first.threshold == pytest.approx(0.2)


def test_tie_resolves_to_lowest_ideal_number() -> None:
    """An exact SSE tie is resolved in favour of the lower ideal number."""
    x = [0.0, 1.0]
    training = pd.DataFrame({"x": x, "y1": [1.0, 1.0]})
    ideal = pd.DataFrame({"x": x, "y1": [2.0, 2.0], "y2": [0.0, 0.0]})
    assert IdealFunctionSelector(training, ideal).select()[0].ideal_column == "y1"


def test_selection_is_deterministic(tables: Tables) -> None:
    """Repeated selections return identical results."""
    selector = IdealFunctionSelector(*tables)
    assert selector.select() == selector.select()


def test_ideal_number_is_derived_from_column(tables: Tables) -> None:
    """The ideal-function number is derived from the column name."""
    assert IdealFunctionSelector(*tables).select()[0].ideal_number == 2


def test_float_noise_in_x_is_tolerated(tables: Tables) -> None:
    """x-values that differ only by floating-point noise are aligned."""
    training, ideal = tables
    ideal = ideal.assign(x=ideal["x"] + 1e-12)
    assert len(IdealFunctionSelector(training, ideal).select()) == 2


@pytest.mark.parametrize(
    "mutate",
    [
        lambda t, i: (t, i.assign(x=i["x"] + 0.5)),
        lambda t, i: (t, i.iloc[:2]),
        lambda t, i: (t.drop(columns="x"), i),
    ],
    ids=["shifted-grid", "row-count", "missing-x"],
)
def test_incompatible_tables_are_rejected(
    tables: Tables, mutate: Callable[[pd.DataFrame, pd.DataFrame], Tables]
) -> None:
    """Tables with different grids, row counts or no x column are rejected."""
    training, ideal = mutate(*tables)
    with pytest.raises(MatchingError):
        IdealFunctionSelector(training, ideal)
