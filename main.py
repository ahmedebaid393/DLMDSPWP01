"""Entry point of the project, started with ``make run``.

Parses the command-line options, runs the pipeline and prints a summary.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from src.config import PipelineConfig
from src.exceptions import IdealFunctionsError
from src.pipeline import PipelineResult, run_pipeline


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Select ideal functions by least squares and map test data onto them.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="folder containing train.csv, ideal.csv and test.csv (default: %(default)s)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="folder for the SQLite database and the dashboard (default: %(default)s)",
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="logging verbosity (default: %(default)s)",
    )
    return parser


def format_summary(result: PipelineResult) -> str:
    """Render a human-readable summary of a run.

    Args:
        result: Results of :func:`run_pipeline`.

    Returns:
        A multi-line report.
    """
    lines = [
        "Selected ideal functions (least squares):",
        f"{'train':<7}{'ideal':<7}{'SSE':>12}{'max dev':>10}{'threshold':>11}",
    ]
    lines += [
        f"{m.training_column:<7}{m.ideal_column:<7}{m.sum_squared_error:>12.4f}"
        f"{m.max_deviation:>10.4f}{m.threshold:>11.4f}"
        for m in result.matches
    ]
    mapping = result.mapping
    lines += [
        "",
        f"Test points: {mapping.total} | assigned: {len(mapping.assigned)} "
        f"| unassigned: {len(mapping.unassigned)}",
    ]
    lines += [
        f"  {m.ideal_column}: {len(mapping.assigned_to(m.ideal_number))}" for m in result.matches
    ]
    lines += ["", f"Database:  {result.database_path}", f"Dashboard: {result.dashboard_path}"]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the pipeline from the command line.

    Args:
        argv: Arguments without the program name; defaults to ``sys.argv[1:]``.

    Returns:
        ``0`` on success, ``1`` on a handled error.
    """
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(name)s: %(message)s")
    try:
        result = run_pipeline(PipelineConfig(data_dir=args.data_dir, output_dir=args.output_dir))
    except IdealFunctionsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(format_summary(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
