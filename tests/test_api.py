"""End to end: simulate, train, then score the same payments offline and over HTTP."""

from pathlib import Path

import numpy as np
from conftest import ROOT, World
from fastapi.testclient import TestClient

from fraud_detection.common.schemas import PaymentEvent
from fraud_detection.common.settings import Settings
from fraud_detection.features.state_backend import EntityState
from fraud_detection.features.state_store import (
    LocalStore,
    StateStore,
    StateUnavailable,
    TransactionConflict,
)
from fraud_detection.models.train_lgbm import Model
from fraud_detection.serving.app import create_app
from fraud_detection.serving.scorer import Scorer


def scorer(world: World, model_dir: Path) -> Scorer:
    policy = ROOT / "configs/decision_policy.yaml"
    return Scorer.load(Settings(raw_dir=world.raw, model_dir=model_dir, policy=policy))


def client(world: World, model_dir: Path, store: StateStore | None = None) -> TestClient:
    return TestClient(create_app(scorer(world, model_dir), store or LocalStore()))


def test_api_scores_equal_offline_scores(world: World, model_dir: Path) -> None:
    n = 1500
    model = Model.load(model_dir)
    offline = model.score(world.features[:n])
    api = client(world, model_dir)
    online = []
    for row in world.tables["transactions"].head(n).iter_rows(named=True):
        response = api.post("/v1/score", json=row)
        assert response.status_code == 200, response.text
        online.append((response.json()["raw_score"], response.json()["fraud_probability"]))
    # The API scores with ONNX, which works in 32-bit numbers.
    expected = np.column_stack([offline, model.calibrator(offline)])
    np.testing.assert_allclose(np.array(online), expected, rtol=0, atol=1e-5)


def test_api_rejects_bad_input(world: World, model_dir: Path) -> None:
    api = client(world, model_dir)
    good = world.tables["transactions"].row(0, named=True)
    assert api.get("/health").json() == {"status": "ok", "unpublished": 0}
    for bad in ({"amount": -5}, {"channel": "BITCOIN"}, {"mcc": "x"}, {"is_fraud": True}):
        assert api.post("/v1/score", json={**good, **bad}).status_code == 422


def test_api_says_when_it_cannot_answer(world: World, model_dir: Path) -> None:
    class Broken(LocalStore):
        error: Exception = StateUnavailable()

        async def observe(self, event: PaymentEvent) -> EntityState:
            raise self.error

        async def is_ready(self) -> bool:
            return False

    store = Broken()
    api = client(world, model_dir, store)
    good = world.tables["transactions"].row(0, named=True)
    assert api.get("/health").status_code == 200
    assert api.get("/ready").status_code == 503
    assert api.post("/v1/score", json=good).status_code == 503
    store.error = TransactionConflict()
    assert api.post("/v1/score", json=good).status_code == 409
