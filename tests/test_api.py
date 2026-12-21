"""End to end: simulate, train, then score the same payments offline and over HTTP."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from conftest import ROOT, World
from fastapi.testclient import TestClient

from fraud_detection.common.config import load_yaml
from fraud_detection.decisioning.cost_engine import DecisionPolicy
from fraud_detection.features.processor import FEATURES
from fraud_detection.features.state_backend import InMemoryBackend
from fraud_detection.models.dataset import Window, build_slice
from fraud_detection.models.train_lgbm import Model, ModelConfig, train
from fraud_detection.serving.app import create_app


@pytest.fixture(scope="module")
def model(world: World, tmp_path_factory: pytest.TempPathFactory) -> Model:
    tx = world.tables["transactions"]
    frame = pl.concat(
        [
            tx.select("transaction_id", "event_ts_ms"),
            pl.DataFrame({n: world.features[:, i] for i, n in enumerate(FEATURES)}),
        ],
        how="horizontal",
    )
    cfg = ModelConfig(
        seed=1,
        train=Window(3, 18, 25),
        early_stop=Window(19, 23, 30),
        calibrate=Window(24, 29, 36),
        lightgbm={"learning_rate": 0.1, "num_leaves": 15, "min_data_in_leaf": 20},
        num_boost_round=60,
        early_stopping_rounds=20,
        num_threads=2,
    )
    labels, start = world.tables["fraud_labels"], world.cfg.start_ms
    fitted = train(
        cfg,
        *(build_slice(frame, labels, start, w) for w in (cfg.train, cfg.early_stop, cfg.calibrate)),
    )
    directory: Path = tmp_path_factory.mktemp("registry")
    fitted.save(directory)
    return Model.load(directory)


def client(world: World, model: Model) -> TestClient:
    policy = load_yaml(ROOT / "configs/decision_policy.yaml", DecisionPolicy)
    return TestClient(create_app(model, world.processor, InMemoryBackend(), policy))


def test_api_scores_equal_offline_scores(world: World, model: Model) -> None:
    n = 1500
    offline = model.score(world.features[:n])
    api = client(world, model)
    online = []
    for row in world.tables["transactions"].head(n).iter_rows(named=True):
        response = api.post("/v1/score", json=row)
        assert response.status_code == 200, response.text
        online.append(response.json()["raw_score"])
    np.testing.assert_array_equal(np.array(online), offline)


def test_api_rejects_bad_input(world: World, model: Model) -> None:
    api = client(world, model)
    good = world.tables["transactions"].row(0, named=True)
    assert api.get("/health").json() == {"status": "ok"}
    for bad in ({"amount": -5}, {"channel": "BITCOIN"}, {"mcc": "x"}, {"is_fraud": True}):
        assert api.post("/v1/score", json={**good, **bad}).status_code == 422
