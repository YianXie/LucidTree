#!/bin/bash
set -e

echo "Installing dependencies..."

mkdir -p .uvbin

# Install uv locally
curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR=".uvbin" sh

# Put uv on PATH
export PATH="$PWD/.uvbin:$PATH"

echo "Syncing dependencies and creating venv..."
uv sync --no-dev  # creates .venv; skips the dev group (linters, test tools)

echo "Collecting static files..."
uv run python -m api.manage collectstatic --no-input

echo "Migrating database..."
uv run python -m api.manage migrate --no-input

echo "Downloading checkpoint..."
uv run python -m scripts.download_checkpoint