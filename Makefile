.DEFAULT_GOAL := help
.PHONY: help sync serve lint test check

help: ## Show available targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

sync: ## Install dependencies via uv
	uv sync --group dev

serve: ## Start the atc web dashboard and coordinator daemon
	uv run atc serve

lint: ## Run ruff linter
	uv run ruff check .

test: ## Run pytest suite
	uv run pytest -v

check: lint test ## Run lint and tests
