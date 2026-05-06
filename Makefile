.PHONY: install test lint format typecheck run-baseline run-multi clean

install:
	uv sync

test:
	uv run pytest

lint:
	uv run ruff check src tests

format:
	uv run ruff format src tests

typecheck:
	uv run mypy src

run-baseline:
	uv run python -m multi_agent_research_lab.cli baseline --query "Research GraphRAG state-of-the-art"

run-multi:
	uv run python -m multi_agent_research_lab.cli multi-agent --query "Research GraphRAG state-of-the-art"

clean:
	uv run rm -rf .pytest_cache .ruff_cache .mypy_cache dist build *.egg-info
