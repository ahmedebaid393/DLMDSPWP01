"""Least-squares selection of the ideal functions.

For every training function the ideal function minimising the sum of squared
y-deviations is chosen (task, footnote *). Exact ties in the criterion resolve
to the lowest ideal-function number, which keeps the result deterministic.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

from src.config import THRESHOLD_FACTOR, X_DECIMALS
from src.domain.models import FunctionMatch
from src.exceptions import MatchingError
from src.ingestion.schema import X_COLUMN


class IdealFunctionSelector:
    """Selects one ideal function per training function."""

    def __init__(
        self,
        training: pd.DataFrame,
        ideal: pd.DataFrame,
        *,
        threshold_factor: float = THRESHOLD_FACTOR,
        x_decimals: int = X_DECIMALS,
    ) -> None:
        """Validate that both tables are sampled on the same x grid.

        Args:
            training: Training table (``x`` plus function columns).
            ideal: Ideal-function table (``x`` plus function columns).
            threshold_factor: Multiplier of the largest training deviation.
            x_decimals: Tolerance, in decimal places, for comparing x values.

        Raises:
            MatchingError: If a table lacks ``x`` or the grids differ.
        """
        if X_COLUMN not in training.columns or X_COLUMN not in ideal.columns:
            raise MatchingError(f"Both tables need an {X_COLUMN!r} column.")
        same_grid = len(training) == len(ideal) and np.allclose(
            training[X_COLUMN].to_numpy(),
            ideal[X_COLUMN].to_numpy(),
            rtol=0.0,
            atol=10.0**-x_decimals,
        )
        if not same_grid:
            raise MatchingError("Training and ideal data must share the same x values.")
        self._training = training
        self._ideal = ideal
        self._threshold_factor = threshold_factor

    def select(self) -> tuple[FunctionMatch, ...]:
        """Choose the least-squares ideal function for every training column.

        Returns:
            One match per training column, in column order.
        """
        ideal_columns = [c for c in self._ideal.columns if c != X_COLUMN]
        ideal_values = self._ideal[ideal_columns].to_numpy(dtype=float)
        return tuple(
            self._select_for(column, ideal_columns, ideal_values)
            for column in self._training.columns
            if column != X_COLUMN
        )

    def _select_for(
        self, column: str, ideal_columns: list[str], ideal_values: npt.NDArray[np.float64]
    ) -> FunctionMatch:
        residuals = ideal_values - self._training[column].to_numpy(dtype=float)[:, np.newaxis]
        sse = np.einsum("ij,ij->j", residuals, residuals)
        # The first minimum wins an exact tie. The columns are ordered y1..y50,
        # so that minimum is also the lowest ideal-function number.
        best = int(np.argmin(sse))
        max_deviation = float(np.max(np.abs(residuals[:, best])))
        return FunctionMatch(
            training_column=column,
            ideal_column=ideal_columns[best],
            sum_squared_error=float(sse[best]),
            max_deviation=max_deviation,
            threshold=max_deviation * self._threshold_factor,
        )
