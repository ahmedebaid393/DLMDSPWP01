"""Application service that runs the complete workflow."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from src.config import PipelineConfig
from src.domain import (
    FunctionMatch,
    IdealFunctionSelector,
    MappingResult,
    TestPointMapper,
)
from src.ingestion import IdealDataset, TestDataset, TrainingDataset
from src.storage import Database, ideal_table, training_table
from src.visualization import Dashboard

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineResult:
    """Artefacts and figures of one run.

    Attributes:
        matches: Selected ideal functions, one per training function.
        mapping: Assigned and unassigned test points.
        database_path: Written SQLite file.
        dashboard_path: Written HTML dashboard.
    """

    matches: tuple[FunctionMatch, ...]
    mapping: MappingResult
    database_path: Path
    dashboard_path: Path


def run_pipeline(config: PipelineConfig) -> PipelineResult:
    """Run the workflow in the order prescribed by the task.

    1. Create the SQLite database and load the training and ideal CSV files
       into Tables 1 and 2.
    2. Read both tables back and choose the four ideal functions from them.
    3. Read the test CSV line by line, map each point and save the result
       into Table 3.
    4. Visualise the data.

    Args:
        config: Input/output locations and parameters.

    Returns:
        The results of the run.

    Raises:
        IdealFunctionsError: Any subclass, on invalid input or I/O failure.
    """
    with Database(config.database_path) as database:
        database.rebuild_schema()
        database.insert_frame(training_table, TrainingDataset(config.training_path).load())
        database.insert_frame(ideal_table, IdealDataset(config.ideal_path).load())

        training = database.read_table(training_table)
        ideal = database.read_table(ideal_table)
        logger.info(
            "Read %d training rows and %d ideal rows from the database", len(training), len(ideal)
        )

        matches = IdealFunctionSelector(
            training, ideal, threshold_factor=config.threshold_factor, x_decimals=config.x_decimals
        ).select()
        for match in matches:
            logger.info(
                "%s -> %s (SSE=%.4f, threshold=%.4f)",
                match.training_column,
                match.ideal_column,
                match.sum_squared_error,
                match.threshold,
            )

        mapper = TestPointMapper(matches, ideal, x_decimals=config.x_decimals)
        mapping = mapper.map_all(TestDataset(config.test_path).stream())
        database.insert_assignments(mapping.assigned)
    logger.info("Mapped %d of %d test points", len(mapping.assigned), mapping.total)

    dashboard_path = Dashboard(training, ideal, matches, mapping).save(config.dashboard_path)
    return PipelineResult(matches, mapping, config.database_path, dashboard_path)
