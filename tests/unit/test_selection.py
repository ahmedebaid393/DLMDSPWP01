"""Focused unit tests for least-squares ideal-function selection."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.domain.selection import IdealFunctionSelector
from src.exceptions import MatchingError


def test_least_squares_selects_minimum_sse_and_computes_threshold() -> None:
    """Verify analytical SSE selection, max deviation, and sqrt(2) threshold."""
    training = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "y1": [0.1, 1.1, 2.1, 3.1]})
    ideal = pd.DataFrame(
        {
            "x": [0.0, 1.0, 2.0, 3.0],
            "y1": [0.0, 1.0, 2.0, 3.0],   # residual 0.1 at each point -> SSE = 0.04
            "y2": [1.0, 2.0, 3.0, 4.0],   # residual -0.9 at each point -> SSE = 3.24
        }
    )

    (match,) = IdealFunctionSelector(training, ideal).select()
    assert match.training_column == "y1"
    assert match.ideal_column == "y1"
    assert match.ideal_number == 1
    assert match.sum_squared_error == pytest.approx(0.04)
    assert match.max_deviation == pytest.approx(0.1)
    assert match.threshold == pytest.approx(0.1 * math.sqrt(2.0))


def test_exact_sse_tie_resolves_to_lowest_ideal_number() -> None:
    """Verify deterministic selection of the lowest function index on an exact tie."""
    training = pd.DataFrame({"x": [0.0, 1.0], "y1": [0.0, 0.0]})
    ideal = pd.DataFrame({"x": [0.0, 1.0], "y1": [1.0, 1.0], "y2": [-1.0, -1.0]})

    (match,) = IdealFunctionSelector(training, ideal).select()
    assert match.ideal_column == "y1"


def test_float_noise_in_x_is_aligned_within_tolerance() -> None:
    """Verify IEEE 754 representation noise below 1e-6 does not reject matching grids."""
    training = pd.DataFrame({"x": [0.1 + 0.2, 0.4], "y1": [1.0, 2.0]})
    ideal = pd.DataFrame({"x": [0.3, 0.4], "y1": [1.0, 2.0]})

    (match,) = IdealFunctionSelector(training, ideal).select()
    assert match.sum_squared_error == pytest.approx(0.0)


def test_incompatible_grids_raise_matching_error() -> None:
    """Verify MatchingError is raised for shifted grids, different lengths, or missing x."""
    base_train = pd.DataFrame({"x": [0.0, 1.0], "y1": [0.0, 1.0]})

    with pytest.raises(MatchingError, match="same x values"):
        IdealFunctionSelector(base_train, pd.DataFrame({"x": [0.0, 1.01], "y1": [0.0, 1.0]}))

    with pytest.raises(MatchingError, match="same x values"):
        IdealFunctionSelector(base_train, pd.DataFrame({"x": [0.0], "y1": [0.0]}))

    with pytest.raises(MatchingError, match="'x' column"):
        IdealFunctionSelector(
            pd.DataFrame({"y1": [0.0, 1.0]}), pd.DataFrame({"x": [0.0, 1.0], "y1": [0.0, 1.0]})
        )
