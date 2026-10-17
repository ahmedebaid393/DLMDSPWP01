PYTHON ?= python3
VENV   := .venv
BIN    := $(VENV)/bin
DATA   ?= data
ARGS   ?=

.PHONY: help install lint format typecheck test check run clean

help:  ## Show available targets
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

$(BIN)/python:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip

install: $(BIN)/python  ## Create the virtualenv and install dependencies with dev tools
	$(BIN)/pip install -r requirements-dev.txt

lint:  ## Lint with ruff
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:  ## Auto-format and fix lint issues
	$(BIN)/ruff format .
	$(BIN)/ruff check --fix .

typecheck:  ## Static type check (mypy --strict)
	$(BIN)/mypy

test:  ## Run the test suite with coverage
	IDEAL_FUNCTIONS_DATA_DIR=$(DATA) $(BIN)/pytest --cov

check: lint typecheck test  ## Run the linter, the type check and the tests

run:  ## Run the pipeline on $(DATA)
	$(BIN)/python main.py --data-dir $(DATA) --output-dir outputs $(ARGS)

clean:  ## Remove generated artefacts and caches
	rm -rf outputs .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
	find . -name __pycache__ -prune -exec rm -rf {} +
