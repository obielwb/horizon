.PHONY: help install lint format-check type test check fmt demo crew eval

DATASET ?= evals/datasets/golden.jsonl
RUNS ?=

help: ## Show available targets
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

install: ## Install all dependency groups and the git hooks
	uv sync --all-groups
	uv run pre-commit install

lint: ## Ruff lint
	uv run ruff check .

format-check: ## Ruff format, check only
	uv run ruff format --check .

type: ## mypy (strict)
	uv run mypy

test: ## Offline test suite with coverage
	uv run pytest -m "not live" --cov=horizon --cov-report=term-missing

check: lint format-check type test ## Everything CI runs

fmt: ## Auto-fix lint issues and format
	uv run ruff check --fix .
	uv run ruff format .

demo: ## Run the six-agent crew offline on fictional companies (no keys)
	uv run horizon run --demo

crew: ## Run the crew through the CrewAI CLI (v1-compatible entry point)
	uv run crewai run

eval: ## Evaluate runs: make eval RUNS="runs/<id-a>/result.json runs/<id-b>/result.json"
	@test -n "$(RUNS)" || { echo "usage: make eval RUNS=\"runs/<id>/result.json ...\""; exit 1; }
	uv run horizon eval --dataset $(DATASET) $(RUNS)
