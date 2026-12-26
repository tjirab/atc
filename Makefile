.DEFAULT_GOAL := help
.PHONY: help sync serve lint test coverage check

COMPARE_BRANCH ?= origin/main

help: ## Show available targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

sync: ## Install dependencies via uv
	uv sync --group dev

serve: ## Start the atc web dashboard and coordinator daemon
	uv run atc serve

lint: ## Run ruff linter
	uv run ruff check .

test: ## Run pytest suite in parallel
	uv run pytest -n auto -v

coverage: ## Run parallel tests with coverage and enforce 100% diff coverage
	uv run pytest -n auto --cov=src/atc --cov-report=xml --cov-report=term-missing
	@if git rev-parse --verify "$(COMPARE_BRANCH)" >/dev/null 2>&1; then \
		uv run diff-cover coverage.xml --compare-branch="$(COMPARE_BRANCH)" --fail-under=100; \
	fi

check: lint coverage ## Run lint, parallel tests, and 100% diff coverage
