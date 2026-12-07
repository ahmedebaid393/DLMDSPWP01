"""Interactive Bokeh dashboard of a pipeline run.

One panel per training function shows the training observations, the selected
ideal function, its tolerance band and the assigned test points. Two further
panels show the deviations of the assigned points and all test points with the
unassigned ones highlighted.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import pandas as pd
from bokeh.io import save
from bokeh.layouts import gridplot
from bokeh.models import ColumnDataSource, HoverTool, Range1d
from bokeh.models.annotations import Span
from bokeh.palettes import Category10_10
from bokeh.plotting import figure
from bokeh.resources import CDN

from src.domain.models import FunctionMatch, MappingResult
from src.exceptions import VisualizationError
from src.ingestion.schema import X_COLUMN

_PANEL_WIDTH: Final = 800
_PANEL_HEIGHT: Final = 380
_TOOLS: Final = "pan,wheel_zoom,box_zoom,reset,save"


class Dashboard:
    """Builds and writes the dashboard for one set of results."""

    def __init__(
        self,
        training: pd.DataFrame,
        ideal: pd.DataFrame,
        matches: Sequence[FunctionMatch],
        mapping: MappingResult,
    ) -> None:
        """Store the data to be drawn.

        Args:
            training: Training table.
            ideal: Ideal-function table.
            matches: Selected ideal functions with thresholds.
            mapping: Assigned and unassigned test points.
        """
        self._training = training
        self._ideal = ideal
        self._matches = tuple(matches)
        self._mapping = mapping
        self._colors = {
            m.ideal_number: Category10_10[i % len(Category10_10)]
            for i, m in enumerate(self._matches)
        }

    def build(self) -> Any:
        """Return the complete two-column Bokeh layout."""
        panels = [self._pair_panel(m) for m in self._matches]
        panels += [self._deviation_panel(), self._overview_panel()]
        return gridplot([panels[i : i + 2] for i in range(0, len(panels), 2)])

    def save(self, path: Path) -> Path:
        """Write the dashboard to a standalone HTML file.

        Args:
            path: Target ``.html`` file; parent folders are created.

        Returns:
            The written path.

        Raises:
            VisualizationError: If the file cannot be written.
        """
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            save(self.build(), filename=path, resources=CDN, title="Ideal-function mapping")
        except (OSError, RuntimeError, ValueError) as exc:
            raise VisualizationError(f"Cannot write dashboard {path}: {exc}") from exc
        return path

    # ----------------------------------------------------------------- panels
    def _pair_panel(self, match: FunctionMatch) -> Any:
        x = self._ideal[X_COLUMN]
        ideal_y = self._ideal[match.ideal_column]
        color = self._colors[match.ideal_number]
        plot = self._figure(
            f"Training {match.training_column} vs ideal {match.ideal_column} "
            f"(SSE = {match.sum_squared_error:.2f}, threshold = {match.threshold:.4f})",
            y_label="y",
        )
        band = ColumnDataSource(
            {"x": x, "lower": ideal_y - match.threshold, "upper": ideal_y + match.threshold}
        )
        plot.varea(
            x="x",
            y1="lower",
            y2="upper",
            source=band,
            fill_color=color,
            fill_alpha=0.18,
            legend_label="tolerance band",
        )
        plot.scatter(
            x,
            self._training[match.training_column],
            size=3,
            color="grey",
            alpha=0.7,
            legend_label=f"training {match.training_column}",
        )
        plot.line(x, ideal_y, line_width=2, color=color, legend_label=f"ideal {match.ideal_column}")

        points = self._mapping.assigned_to(match.ideal_number)
        source = ColumnDataSource(
            {
                "x": [p.x for p in points],
                "y": [p.y for p in points],
                "delta": [p.delta_y for p in points],
            }
        )
        renderer = plot.scatter(
            "x",
            "y",
            source=source,
            size=9,
            marker="diamond",
            color="black",
            legend_label="assigned test points",
        )
        plot.add_tools(
            HoverTool(
                renderers=[renderer],
                tooltips=[("x", "@x"), ("y", "@y"), ("deviation", "@delta{0.0000}")],
            )
        )
        return self._finish(plot)

    def _deviation_panel(self) -> Any:
        plot = self._figure(
            "Deviation of assigned test points from their ideal function",
            y_label="|y - ideal(x)|",
        )
        for match in self._matches:
            color = self._colors[match.ideal_number]
            points = self._mapping.assigned_to(match.ideal_number)
            plot.scatter(
                [p.x for p in points],
                [p.delta_y for p in points],
                size=8,
                color=color,
                legend_label=f"{match.ideal_column} (limit {match.threshold:.4f})",
            )
            plot.add_layout(
                Span(
                    location=match.threshold,
                    dimension="width",
                    line_color=color,
                    line_dash="dashed",
                    line_alpha=0.6,
                )
            )
        max_threshold = max((m.threshold for m in self._matches), default=1.0)
        plot.y_range = Range1d(start=-0.03 * max_threshold, end=1.12 * max_threshold)
        return self._finish(plot)

    def _overview_panel(self) -> Any:
        plot = self._figure("All test points (crosses = not assigned)", y_label="y")
        for match in self._matches:
            points = self._mapping.assigned_to(match.ideal_number)
            plot.scatter(
                [p.x for p in points],
                [p.y for p in points],
                size=8,
                color=self._colors[match.ideal_number],
                legend_label=f"assigned to {match.ideal_column}",
            )
        if self._mapping.unassigned:
            xs, ys = zip(*self._mapping.unassigned)
            plot.scatter(
                list(xs),
                list(ys),
                size=8,
                marker="cross",
                color="firebrick",
                legend_label="not assigned",
            )
        return self._finish(plot)

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _figure(title: str, *, y_label: str) -> Any:
        return figure(
            title=title,
            x_axis_label="x",
            y_axis_label=y_label,
            width=_PANEL_WIDTH,
            height=_PANEL_HEIGHT,
            tools=_TOOLS,
        )

    @staticmethod
    def _finish(plot: Any) -> Any:
        """Style typography and move the legend outside the plotting area."""
        plot.title.text_font_size = "11pt"
        plot.xaxis.axis_label_text_font_size = "10pt"
        plot.yaxis.axis_label_text_font_size = "10pt"
        plot.xaxis.major_label_text_font_size = "9pt"
        plot.yaxis.major_label_text_font_size = "9pt"
        plot.legend.label_text_font_size = "9pt"
        plot.legend.click_policy = "hide"
        plot.add_layout(plot.legend[0], "right")
        return plot
