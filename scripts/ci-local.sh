#!/bin/bash

# Local CI script to run the same checks as GitHub Actions
set -e

echo "🚀 Running local CI checks..."

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}✓${NC} $1"
}

print_error() {
    echo -e "${RED}✗${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}⚠${NC} $1"
}

echo -e "\n${YELLOW}Backend Checks${NC}"
echo "=================="

# Install dependencies
echo "Installing backend dependencies..."
uv sync --dev

# Run Ruff lint (includes import sorting and flake8-bandit security rules)
echo "Linting with Ruff..."
if uv run ruff check .; then
    print_status "Ruff lint passed"
else
    print_error "Ruff lint failed. Run 'uv run ruff check . --fix' to fix."
    exit 1
fi

# Run Ruff formatting check
echo "Checking code formatting with Ruff..."
if uv run ruff format --check .; then
    print_status "Ruff formatting check passed"
else
    print_error "Ruff formatting check failed. Run 'make format' to fix."
    exit 1
fi

# Run ty type checking
echo "Static type checking with ty..."
if uv run ty check; then
    print_status "ty type checking passed"
else
    print_error "ty type checking failed."
    exit 1
fi

# Run pip audit (security checks)
echo "Running pip audit..."
# CVE-2026-137940: crash in Pillow's ImageMath, which nothing here uses. No fixed
# release as of 2026-12-24 (latest is 13.0.0): drop the flag once there is one.
if uv run pip-audit --ignore-vuln CVE-2026-137940; then
    print_status "pip audit passed"
else
    print_error "pip audit found issues."
    exit 1
fi

echo -e "\n${GREEN}🎉 All CI checks passed!${NC}"
echo "Your code is ready to be pushed to the repository."
