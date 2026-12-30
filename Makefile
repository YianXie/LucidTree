.PHONY: help setup models data install test format ci-local runserver clean

# Default target
help:
	@echo "Available commands:"
	@echo "  setup        - Install dependencies and download the models (run once)"
	@echo "  models       - Download every checkpoint (v1, v2, v3, v3-9x9)"
	@echo "  data         - Download the training data (DATA=raw|pro|kata1|v1|v2|v3|all, default raw)"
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

# Download every checkpoint (v1, v2, v3, v3-9x9) that is not in models/ yet
models:
	uv run python -m scripts.download_checkpoint --model all --skip-existing

# Download training data from Hugging Face into data/ (skips what is already there).
# DATA=raw (default): pro + kata1 game records, ~1.2 GB download, 14 GB unpacked.
# DATA=pro or kata1: one of them. DATA=v1/v2/v3: that model's prebuilt shards
# (1.8 GB / 845 MB / 7.4 GB). DATA=all: everything.
DATA ?= raw
data:
	uv run python -m scripts.download_data --data $(DATA)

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