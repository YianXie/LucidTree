#!/bin/bash
set -e

echo "Installing dependencies..."

mkdir -p .uvbin

# Install uv locally
# Pinned installer version, so a new uv release can't change the build.
UV_VERSION="0.11.32"
curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" | UV_INSTALL_DIR=".uvbin" sh

# Put uv on PATH
export PATH="$PWD/.uvbin:$PATH"

echo "Syncing dependencies and creating venv..."
uv sync --no-dev  # creates .venv; skips the dev group (linters, test tools)

echo "Collecting static files..."
uv run python -m api.manage collectstatic --no-input

echo "Migrating database..."
uv run python -m api.manage migrate --no-input

echo "Downloading checkpoints..."
# Every published version: the API defaults to the newest, and requests that
# name an older one (params.model) keep working.
uv run python -m scripts.download_checkpoint --all