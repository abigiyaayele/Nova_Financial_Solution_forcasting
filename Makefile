PYTHON ?= python3
BIN := .venv/bin

.PHONY: setup pipeline analyse forecast dashboard test lint clean

setup:            ## Create the environment
	$(PYTHON) -m venv .venv
	$(BIN)/pip install -q -e ".[dashboard,dev]"

pipeline:         ## Download the data and run every step
	$(BIN)/nova run

analyse:          ## Repeat the analysis without downloading or rescoring
	$(BIN)/nova analyse

forecast:         ## Print the forecasts from the saved model
	$(BIN)/nova forecast

dashboard:        ## Open the dashboard (needs a finished pipeline)
	$(BIN)/streamlit run dashboard.py

test:
	$(BIN)/pytest --cov=nova --cov-report=term-missing

lint:
	$(BIN)/ruff check .
	$(BIN)/mypy

clean:            ## Remove trained models and prepared tables, keep the downloads
	rm -rf models data/processed
