.PHONY: install test lint format typecheck check eval

install:
	uv sync

test:
	uv run pytest -q

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run mypy src tests

check: lint typecheck test

# Replays recorded runs (evals/recordings); never calls the paid API.
eval:
	uv run ops-agent eval
