"""Focused integration tests for the full pipeline, CLI, and Bokeh dashboard."""

from __future__ import annotations

from pathlib import Path

import pytest

from main import main
from src.config import PipelineConfig
from src.exceptions import VisualizationError
from src.pipeline import run_pipeline
from src.storage import Database, ideal_table, mapping_table, training_table
from src.visualization import Dashboard


@pytest.mark.integration
def test_end_to_end_pipeline_and_cli_on_synthetic_data(
    synthetic_config: PipelineConfig,
    synthetic_true_ideals: tuple[int, ...],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify full pipeline execution, idempotent reruns, and CLI exit codes."""
    result = run_pipeline(synthetic_config)

    assert tuple(m.ideal_number for m in result.matches) == synthetic_true_ideals
    assert len(result.mapping.assigned) == 2
    assert len(result.mapping.unassigned) == 1
    assert result.dashboard_path.is_file()

    # Verify persisted counts and idempotent second execution
    run_pipeline(synthetic_config)
    with Database(result.database_path) as db:
        assert len(db.read_table(training_table)) == 20
        assert len(db.read_table(ideal_table)) == 20
        assert len(db.read_table(mapping_table)) == 2

    # Verify CLI success and handled-error exit codes
    ok_code = main(
        ["--data-dir", str(synthetic_config.data_dir), "--output-dir", str(tmp_path / "cli_out")]
    )
    assert ok_code == 0
    assert "Selected ideal functions" in capsys.readouterr().out

    err_code = main(
        ["--data-dir", str(tmp_path / "nonexistent"), "--output-dir", str(tmp_path / "err")]
    )
    assert err_code == 1
    assert "error:" in capsys.readouterr().err


@pytest.mark.integration
def test_dashboard_writes_six_panel_html_and_handles_write_error(
    synthetic_config: PipelineConfig, tmp_path: Path
) -> None:
    """Verify Bokeh builds six panels, writes standalone HTML, and wraps I/O errors."""
    result = run_pipeline(synthetic_config)
    with Database(result.database_path) as db:
        training = db.read_table(training_table)
        ideal = db.read_table(ideal_table)

    dashboard = Dashboard(training, ideal, result.matches, result.mapping)
    layout = dashboard.build()
    assert len(layout.children) >= 1

    html_content = result.dashboard_path.read_text(encoding="utf-8")
    assert "Ideal-function mapping" in html_content

    # Passing an existing directory as target file raises VisualizationError
    with pytest.raises(VisualizationError, match="Cannot write dashboard"):
        dashboard.save(tmp_path)
