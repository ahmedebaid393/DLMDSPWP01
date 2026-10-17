# DLMDSPWP01 - Programming with Python Course Assignment

Least-squares selection of ideal functions and threshold-based mapping of test
data, persisted to SQLite and visualised with Bokeh. Written assignment for
IU course **DLMDSPWP01 - Programming with Python**.

## 1. What it does

| Step | Requirement (official task) | Implementation |
|------|-----------------------------|----------------|
| 1 | Load 4 training and 50 ideal functions into SQLite (Tables 1 and 2) | `storage.Database`, `storage.tables` |
| 2 | For each training function choose the ideal function minimising the sum of squared y-deviations (computed on the data read back from Tables 1 and 2) | `storage.Database.read_table`, `domain.IdealFunctionSelector` |
| 3 | Read the test data line by line; assign a point if its deviation is at most `sqrt(2)` x the largest training deviation of that function | `ingestion.TestDataset.stream`, `domain.TestPointMapper` |
| 4 | Store x, y, deviation and ideal-function number (Table 3) | `storage.Database.insert_assignments` |
| 5 | Visualise all data | `visualization.Dashboard` |
| 6 | OOP with inheritance, standard and user-defined exceptions, docstrings, unit tests | `src/`, `tests/` |

## 2. Architecture

```
DLMDSPWP01/
|-- main.py                 entry point (started by `make run`): options, error handling, summary
|-- src/
|   |-- config.py           PipelineConfig and task constants (threshold factor, x tolerance)
|   |-- exceptions.py       IdealFunctionsError and its subclasses
|   |-- pipeline.py         CSV -> tables 1+2 -> read back -> select -> map -> table 3 -> dashboard
|   |-- ingestion/          input layer: reads and validates the CSV files
|   |   |-- schema.py       column layout shared by loaders and database
|   |   `-- datasets.py     CsvDataset (abstract) -> FunctionTableDataset -> Training/Ideal; TestDataset (streaming)
|   |-- domain/             pure logic, no I/O
|   |   |-- models.py       FunctionMatch, Assignment, MappingResult (immutable)
|   |   |-- selection.py    IdealFunctionSelector (vectorised least squares)
|   |   `-- mapping.py      TestPointMapper (threshold rule, tie-breaking)
|   |-- storage/            persistence layer
|   |   |-- tables.py       SQLAlchemy Core table definitions
|   |   `-- database.py     Database (context manager, transactional writes)
|   `-- visualization/
|       `-- dashboard.py    Bokeh dashboard
|-- tests/
|   |-- conftest.py         shared fixtures (temporary CSVs, synthetic dataset, course data)
|   |-- unit/               one module per source module
|   `-- integration/        end-to-end pipeline and main.py
|-- pyproject.toml          tool configuration (pytest, coverage, ruff, mypy)
|-- requirements.txt        pinned runtime dependencies
|-- requirements-dev.txt    runtime + development tools
`-- Makefile                shortcuts for setup, checks and running
```

Dependencies point inwards: `pipeline` orchestrates `ingestion`, `domain`, `storage`
and `visualization`; `domain` performs no I/O and is tested with in-memory frames.

## 3. Setup

Requires Python 3.9 or newer.

```bash
make install          # creates .venv and installs the pinned dependencies and dev tools
```

or manually:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt     # or requirements.txt to only run the program
```

Copy `train.csv`, `ideal.csv` and `test.csv` into `data/`. CSV files are git-ignored on purpose.

## 4. Usage

```bash
make run                              # reads data/, writes outputs/
make run DATA=../dataset              # read the CSV files from another folder
make run ARGS="--log-level INFO"      # extra options, e.g. progress logs
```

Outputs: `outputs/assignment.db` (tables `training_data`, `ideal_functions`,
`test_mapping`) and `outputs/visualization.html`. The database is rebuilt on
every run, so runs are idempotent.

## 5. Quality gates

```bash
make lint        # ruff (pycodestyle, pyflakes, isort, pydocstyle/google, bugbear, ...)
make typecheck   # mypy --strict
make test        # pytest with branch coverage (fails below 90 %)
make check       # all of the above
```

The end-to-end test on the real course data runs when the CSVs are found in
`data/` or in the folder named by `IDEAL_FUNCTIONS_DATA_DIR`.

## 6. Design decisions

- **Inheritance**: `CsvDataset` (abstract) owns file checks, header validation and
loading; `FunctionTableDataset` adds the unique-x rule shared by training and
ideal data; `TestDataset` adds a generator that streams one validated row at a time.
- **Exceptions**: library errors (`OSError`, `ValueError`, pandas, SQLAlchemy) are
caught at the boundary and re-raised as `IdealFunctionsError` subclasses with
actionable messages; `main.py` handles only those, so real bugs still surface.
- **Ties (not defined by the task)**: selection keeps the lowest ideal number on an
exact SSE tie; mapping picks the smallest deviation, then the lowest number.
- **Threshold boundary**: a deviation equal to the limit is accepted ("does not exceed").
- **x alignment**: values are compared after rounding to 6 decimals because the grid
step deviates from 0.1 by about 1e-13.
- **Schema**: the wide 51-column ideal table and the 4-column result table follow
the task literally; result rows have no surrogate key because test x values repeat.

## 7. Results on the supplied dataset

| Training | Ideal | Sum of squared deviations | Max deviation | Threshold |
|----------|-------|--------------------------:|--------------:|----------:|
| y1 | y13 | 34.0807 | 0.4992 | 0.7060 |
| y2 | y24 | 33.4518 | 0.4990 | 0.7057 |
| y3 | y36 | 35.5727 | 0.4989 | 0.7056 |
| y4 | y40 | 34.9989 | 0.4998 | 0.7068 |

34 of 100 test points were assigned (y13: 8, y24: 9, y36: 10, y40: 7); 66 were not.

## 8. Git workflow for the team `develop` branch (additional task)

```bash
# Clone the develop branch
git clone --branch develop --single-branch git@github.com:ahmedebaid393/DLMDSPWP01.git

# Enter the cloned repository
cd DLMDSPWP01

# Check out a new feature branch
git checkout -b feature/new-function

# After implementing the function and running `make check`, stage and commit it
git add src/ tests/
git commit -m "Add new function with unit tests"

# Pick up newer team work, then publish the branch (the fetch is optional)
git fetch origin && git rebase origin/develop
git push -u origin feature/new-function
```

Open a pull request from `feature/new-function` into `develop`; after review and
approval by one or more teammates it is merged.
