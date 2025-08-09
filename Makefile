# Makefile for Lens Flare Remover
# Using uv for Python package management

.PHONY: help install install-gpu clean test lint format run-gui quick-process

help:
	@echo "Lens Flare Remover - Make Commands"
	@echo "=================================="
	@echo "make install      - Install dependencies with uv"
	@echo "make install-gpu  - Install with GPU support"
	@echo "make clean        - Clean cache and temporary files"
	@echo "make test         - Run tests"
	@echo "make lint         - Run code linters"
	@echo "make format       - Format code with black"
	@echo "make run-gui      - Launch GUI editor"
	@echo "make quick-process INPUT=<dir> OUTPUT=<dir> - Quick batch process"

install:
	@echo "Installing with uv..."
	@command -v uv >/dev/null 2>&1 || (echo "Installing uv..." && curl -LsSf https://astral.sh/uv/install.sh | sh)
	@uv venv
	@uv pip install -r requirements.txt
	@echo "✓ Installation complete. Run 'source .venv/bin/activate' to activate."

install-gpu:
	@echo "Installing with GPU support..."
	@command -v uv >/dev/null 2>&1 || (echo "Installing uv..." && curl -LsSf https://astral.sh/uv/install.sh | sh)
	@uv venv
	@uv pip install -r requirements.txt
	@uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
	@echo "✓ Installation with GPU support complete."

clean:
	@echo "Cleaning up..."
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete
	@find . -type f -name "*.pyo" -delete
	@find . -type f -name ".coverage" -delete
	@find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	@rm -rf .pytest_cache
	@rm -rf .mypy_cache
	@rm -rf .ruff_cache
	@echo "✓ Cleanup complete."

test:
	@echo "Running tests..."
	@uv pip install pytest
	@uv run pytest

lint:
	@echo "Running linters..."
	@uv pip install ruff mypy
	@uv run ruff check .
	@uv run mypy .

format:
	@echo "Formatting code..."
	@uv pip install black
	@uv run black .

run-gui:
	@echo "Launching GUI editor..."
	@uv run python run.py gui

quick-process:
	@if [ -z "$(INPUT)" ] || [ -z "$(OUTPUT)" ]; then \
		echo "Error: Please specify INPUT and OUTPUT directories"; \
		echo "Usage: make quick-process INPUT=/path/to/input OUTPUT=/path/to/output"; \
		exit 1; \
	fi
	@echo "Processing images from $(INPUT) to $(OUTPUT)..."
	@uv run python run.py quick "$(INPUT)" "$(OUTPUT)"