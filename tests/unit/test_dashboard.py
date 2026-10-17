"""Unit tests for the Bokeh dashboard in ``src.visualization``."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.domain import Assignment, FunctionMatch, MappingResult
from src.exceptions import VisualizationError
from src.visualization import Dashboard


@pytest.fixture
def dashboard() -> Dashboard:
    """Dashboard over one training/ideal pair with one assigned and one unassigned point."""
    x = [0.0, 1.0, 2.0]
    training = pd.DataFrame({"x": x, "y1": [0.1, 1.1, 1.9]})
    ideal = pd.DataFrame({"x": x, "y1": [0.0, 1.0, 2.0]})
    match = FunctionMatch("y1", "y1", 0.03, 0.1, 0.1414)
    mapping = MappingResult(assigned=(Assignment(1.0, 1.05, 0.05, 1),), unassigned=((2.0, 9.0),))
    return Dashboard(training, ideal, [match], mapping)


def test_layout_has_pair_deviation_and_overview_panels(dashboard: Dashboard) -> None:
    """The layout contains a pair panel, a deviation panel and an overview panel."""
    layout = dashboard.build()
    titles = [child[0].title.text for child in layout.children]
    assert len(titles) == 3
    assert titles[0].startswith("Training y1 vs ideal y1")


def test_save_writes_standalone_html(dashboard: Dashboard, tmp_path: Path) -> None:
    """``save`` writes a stand-alone HTML file."""
    path = dashboard.save(tmp_path / "out" / "dashboard.html")
    assert path.is_file()
    assert "Bokeh" in path.read_text(encoding="utf-8")


def test_unwritable_target_raises(dashboard: Dashboard, tmp_path: Path) -> None:
    """An unwritable target raises ``VisualizationError``."""
    blocker = tmp_path / "file"
    blocker.write_text("not a folder", encoding="utf-8")
    with pytest.raises(VisualizationError):
        dashboard.save(blocker / "dashboard.html")
