.PHONY: help setup models install test format ci-local runserver clean

# Default target
help:
	@echo "Available commands:"
	@echo "  setup        - Install dependencies and download the models (run once)"
	@echo "  models       - Download every checkpoint (v1, v2, v3)"
	@echo "  install      - Install all dependencies"
	@echo "  test         - Run all tests"
	@echo "  format       - Format code"
	@echo "  ci-local     - Run all CI checks locally"
	@echo "  runserver    - Run the Django development server"
	@echo "  clean        - Clean up generated files"

# One-time setup: dependencies, database and the checkpoints (~20 MB each).
# Safe to re-run; checkpoints already in models/ are kept.
setup: install models
	uv run python -m api.manage migrate --no-input

# Download every checkpoint (v1, v2, v3) that is not in models/ yet
models:
	uv run python -m scripts.download_checkpoint --model all --skip-existing

# Install dependencies
install:
	@echo "Installing dependencies..."
	uv sync --dev

# Run tests
test:
	@echo "Running tests..."
	uv run pytest

# Format code
format:
	@echo "Formatting code..."
	uv run ruff check . --select I --fix && uv run ruff format .

# Run all CI checks locally
ci-local:
	@./scripts/ci-local.sh

# Run the Django development server
runserver:
	@echo "Running the Django development server..."
	uv run python -m api.manage runserver 9000

# Clean up generated files
clean:
	@echo "Cleaning up generated files..."
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete