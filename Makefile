.PHONY: install test lint demo build

install:
	python -m pip install -e ".[dev,app]"

test:
	pytest

lint:
	ruff check src tests app examples

demo:
	streamlit run app/streamlit_app.py

build:
	python -m build
