# EXTRA=gpu for local CUDA training (default), EXTRA=cpu for CPU-only machines and CI.
EXTRA ?= gpu
RUN = uv run --extra $(EXTRA)

.PHONY: setup lint format test check gpu-check up down ps simulate features realism train evaluate pipeline serve graph gnn hybrid seeds compare elliptic ieee export load-state worker sink budget replay load-test policies feedback review dashboard live retraining measures plots retrain rollback resume check-alerts demo demo-check demo-down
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

export:
	$(RUN) python -m fraud_detection.models.export_onnx --features tabular

pipeline: simulate features realism train evaluate export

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

# The review budget and the graph decision, on worlds used for nothing else.
policies:
	PY="$(RUN) python" bash scripts/run_seeds.sh 11 12 13 14 15
	$(RUN) python -m fraud_detection.models.policies --seeds 11 12 13 14 15 --out reports

# Retraining after the tactic change, on worlds used for nothing else.
retraining:
	PY="$(RUN) python" SETS=tabular bash scripts/run_seeds.sh 21 22 23 24 25 26 27 28 29 30
	$(RUN) python -m fraud_detection.models.retrain_backtest --seeds 21 22 23 24 25 26 27 28 29 30 --out reports

# Are the probabilities right, and what does each budget save? On the worlds of `make policies`,
# plus the drift of the scores on those of `make retraining`. Nothing is chosen with it.
measures:
	$(RUN) python -m fraud_detection.models.measures --out reports

# The pictures in docs/, from the files in reports/.
plots:
	$(RUN) python scripts/plot_reports.py

# The live system, after `make up pipeline load-state`. `make live` runs all of it in one terminal.
LIVE_DAY ?= 60
TPS ?= 30

load-state:
	$(RUN) python -m fraud_detection.stream.replay load --until-day $(LIVE_DAY)

# Idle connections stay open for 75 s: with the default 5 s, a caller that reuses one as it closes
# gets an error.
serve:
	$(RUN) uvicorn --factory fraud_detection.serving.app:create_default_app --port 8000 --workers 2 --no-access-log --timeout-keep-alive 75

worker:
	$(RUN) python -m fraud_detection.stream.worker

sink:
	$(RUN) python -m fraud_detection.stream.sink

budget:
	$(RUN) python -m fraud_detection.stream.budget_controller

feedback:
	$(RUN) python -m fraud_detection.stream.feedback

# Looks at every finished day; trains, tests and switches models by itself.
retrain:
	$(RUN) python -m fraud_detection.stream.retrainer

rollback resume:
	$(RUN) python -m fraud_detection.stream.retrainer $@

# For analysts: the API on port 8001 and the dashboard on port 8501. Both only on this computer.
review:
	$(RUN) uvicorn --factory fraud_detection.review.app:create_default_app --port 8001 --no-access-log

dashboard:
	$(RUN) streamlit run src/fraud_detection/review/dashboard.py

live:
	$(MAKE) -j8 serve worker sink budget feedback retrain review dashboard

replay:
	$(RUN) python -m fraud_detection.stream.replay send --from-day $(LIVE_DAY) --tps $(TPS)

load-test:
	$(RUN) python scripts/load_test.py --out reports

# Public datasets; README.md says how to get them.
elliptic:
	$(RUN) python -m fraud_detection.external.validate_elliptic --test

ieee:
	$(RUN) python -m fraud_detection.external.validate_ieee --test

# Everything in Docker, with its own data: see docker-compose.demo.yml.
DEMO = docker compose -f docker-compose.demo.yml

demo:
	$(DEMO) up --build -d

demo-check:
	python3 scripts/check_demo.py

demo-down:
	$(DEMO) down

check-alerts:
	docker run --rm --entrypoint promtool -v ./deploy/prometheus:/rules:ro prom/prometheus:v3.17.0 test rules /rules/alerts_test.yml

up:
	docker compose up -d --wait

down:
	docker compose down

ps:
	docker compose ps
