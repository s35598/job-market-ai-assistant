# Job Market AI Assistant - Development Commands

.PHONY: install install-dev lint format test test-cov run-ui run-api clean help

# Default target
help:
	@echo "Job Market AI Assistant - Available commands:"
	@echo ""
	@echo "  make install      Install production dependencies"
	@echo "  make install-dev  Install development dependencies"
	@echo "  make lint         Run linting (ruff)"
	@echo "  make format       Format code (ruff)"
	@echo "  make test         Run tests"
	@echo "  make test-cov     Run tests with coverage"
	@echo "  make run-ui       Start Streamlit UI"
	@echo "  make run-api      Start FastAPI server"
	@echo "  make docker-build Build Docker image"
	@echo "  make docker-run   Run Docker container"
	@echo "  make clean        Remove generated files"
	@echo ""

# Installation
install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"

# Code quality
lint:
	ruff check src/ tests/

format:
	ruff format src/ tests/
	ruff check --fix src/ tests/

# Testing
test:
	pytest tests/ -v

test-cov:
	pytest tests/ -v --cov=src/job_market_ai --cov-report=html --cov-report=term

# Running
run-ui:
	streamlit run src/job_market_ai/app.py --server.port 8501

run-api:
	uvicorn job_market_ai.api:app --host 0.0.0.0 --port 8000 --reload

# CLI shortcuts
ingest:
	python -m job_market_ai.cli ingest

query:
	@echo "Usage: make query Q='your question here'"
	python -m job_market_ai.cli query "$(Q)"

stats:
	python -m job_market_ai.cli stats

# Docker
docker-build:
	docker build -t job-market-ai:latest .

docker-run:
	docker run -p 8501:8501 -p 8000:8000 job-market-ai:latest

# Cleanup
clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info
	rm -rf .pytest_cache/
	rm -rf .ruff_cache/
	rm -rf htmlcov/
	rm -rf .coverage
	rm -rf data/*.duckdb
	rm -rf data/vector_store/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
