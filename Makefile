# EXTRA=gpu for local CUDA training (default), EXTRA=cpu for CPU-only machines and CI.
EXTRA ?= gpu
RUN = uv run --extra $(EXTRA)

.PHONY: setup lint format test check gpu-check up down ps

setup:
	uv sync --extra $(EXTRA)

lint:
	$(RUN) ruff check .
	$(RUN) ruff format --check .
	$(RUN) mypy

format:
	$(RUN) ruff check --fix .
	$(RUN) ruff format .

test:
	$(RUN) pytest

check: lint test

gpu-check:
	$(RUN) python scripts/check_gpu.py

up:
	docker compose up -d --wait

down:
	docker compose down

ps:
	docker compose ps
