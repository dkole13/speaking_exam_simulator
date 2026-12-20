.PHONY: init sync test check db repetition interview

init:
	uv sync
	uv run pre-commit install

sync:
	uv sync --all-groups

test:
	uv run pytest

check:
	uv run ruff check
	uv run pytest

db:
	uv run scripts/create_db.py

repetition:
	uv run python -m src.start repetition

interview:
	uv run python -m src.start interview