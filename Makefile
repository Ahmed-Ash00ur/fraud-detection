# EXTRA=gpu for local CUDA training (default), EXTRA=cpu for CPU-only machines and CI.
EXTRA ?= gpu
RUN = uv run --extra $(EXTRA)

.PHONY: setup lint format test check gpu-check up down ps simulate features realism train evaluate pipeline serve graph gnn hybrid seeds compare elliptic ieee
SEED ?= 42
SEEDS ?= 42 1 2 3 4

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

graph:
	$(RUN) python -m fraud_detection.graph.structural

gnn:
	$(RUN) python -m fraud_detection.graph.train_sage

hybrid: graph gnn
	$(RUN) python -m fraud_detection.models.train_lgbm --features hybrid
	$(RUN) python -m fraud_detection.models.export_onnx --features hybrid

seeds:
	PY="$(RUN) python" bash scripts/run_seeds.sh $(SEEDS)

compare: seeds
	$(RUN) python -m fraud_detection.models.compare --seeds $(SEEDS) --out reports

serve:
	$(RUN) uvicorn --factory fraud_detection.serving.app:create_default_app --port 8000

# Public datasets; README.md says how to get them.
elliptic:
	$(RUN) python -m fraud_detection.external.validate_elliptic --test

ieee:
	$(RUN) python -m fraud_detection.external.validate_ieee --test

up:
	docker compose up -d --wait

down:
	docker compose down

ps:
	docker compose ps
