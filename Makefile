.PHONY: install test lint format typecheck check eval smoke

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

# Every connection of a running compose stack, with a scripted model and no Anthropic key.
# Needs the stack up and SMOKE_* set: see tests/smoke/README.md.
smoke:
	OPS_SMOKE=1 uv run pytest -q -p no:cacheprovider tests/smoke
