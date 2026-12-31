PYTHON ?= python3
BIN := .venv/bin

.PHONY: setup test lint

setup:            ## Create the environment
	$(PYTHON) -m venv .venv
	$(BIN)/pip install -q -e ".[dashboard,dev]"

test:
	$(BIN)/pytest --cov=nova --cov-report=term-missing

lint:
	$(BIN)/ruff check .
	$(BIN)/mypy
