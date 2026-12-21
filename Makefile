# EXTRA=gpu for local CUDA training (default), EXTRA=cpu for CPU-only machines and CI.
EXTRA ?= gpu
RUN = uv run --extra $(EXTRA)

.PHONY: setup lint format test check gpu-check up down ps simulate features realism train evaluate pipeline serve
SEED ?= 42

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

simulate:
	$(RUN) python -m fraud_detection.simulator.runner --seed $(SEED)

features:
	$(RUN) python -m fraud_detection.features.offline_replay

realism:
	$(RUN) python -m fraud_detection.simulator.realism

train:
	$(RUN) python -m fraud_detection.models.train_lgbm

evaluate:
	$(RUN) python -m fraud_detection.models.evaluate

pipeline: simulate features realism train evaluate

serve:
	$(RUN) uvicorn --factory fraud_detection.serving.app:create_default_app --port 8000

up:
	docker compose up -d --wait

down:
	docker compose down

ps:
	docker compose ps
