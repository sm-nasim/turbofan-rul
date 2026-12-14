# One-command reproduction. Usage: make all   (or any single target)
PY ?= python

.PHONY: all setup data benchmark uncertainty export figures test lint app

all: data benchmark uncertainty export figures

setup:
	$(PY) -m pip install -r requirements-dev.txt && $(PY) -m pip install -e .

data:
	$(PY) scripts/download_data.py

benchmark:
	$(PY) scripts/run_benchmark.py

uncertainty:
	$(PY) scripts/uncertainty.py --subset FD001 --model lstm

export:
	$(PY) scripts/export_models.py --subset FD001 --model lstm

figures:
	$(PY) scripts/make_figures.py --subset FD001 --model lstm

test:
	$(PY) -m pytest -q

lint:
	ruff check .

app:
	$(PY) app/app.py
