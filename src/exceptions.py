"""Exception hierarchy of the project.

All application-defined domain errors raised by this project derive from
:class:`IdealFunctionsError`, allowing callers to handle expected pipeline
failures with a single ``except`` clause while still distinguishing the
failing stage.
"""


class IdealFunctionsError(Exception):
    """Base class for all errors raised by this project."""


class DataLoadingError(IdealFunctionsError):
    """An input file is missing, unreadable or empty."""


class DataValidationError(IdealFunctionsError):
    """An input file has an unexpected schema or invalid values."""


class MatchingError(IdealFunctionsError):
    """Ideal-function selection or test-point mapping cannot be performed."""


class DatabaseOperationError(IdealFunctionsError):
    """The SQLite database cannot be created, written or read."""


class VisualizationError(IdealFunctionsError):
    """The dashboard cannot be rendered or written."""
