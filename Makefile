.PHONY: install data analysis notebook test lint all

install:
	pip install -e ".[dev]"

analysis:          ## download data (cached) and rebuild results + figures
	python scripts/run_pipeline.py

notebook:
	jupyter nbconvert --to notebook --execute --inplace notebooks/walkthrough.ipynb

test:
	pytest -q

lint:
	ruff check . && ruff format --check .

all: lint test analysis notebook
