"""Thin scoring API: event -> features -> LightGBM -> cost-based decision.

State lives in this process until Redis replaces it in Phase 3, so run a single worker:
`uvicorn --factory fraud_detection.serving.app:create_default_app`
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from fraud_detection.common.config import load_yaml
from fraud_detection.common.schemas import PaymentEvent
from fraud_detection.decisioning.cost_engine import Action, DecisionPolicy, decide
from fraud_detection.features.offline_replay import events_from, load_reference
from fraud_detection.features.processor import FeatureProcessor
from fraud_detection.features.state_backend import InMemoryBackend
from fraud_detection.models.train_lgbm import Model

DAY_MS = 86_400_000


class ScoreRequest(BaseModel):
    """Mirrors `PaymentEvent`, with validation at the network boundary."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    transaction_id: int
    event_ts_ms: int = Field(gt=0)
    channel: Literal["P2P_INSTANT", "WALLET_CASH_IN", "WALLET_CASH_OUT", "CARD_ECOM", "CARD_POS"]
    payer_account_id: str = Field(min_length=1, max_length=36)
    payee_id: str = Field(min_length=1, max_length=36)
    payee_type: Literal["ACCOUNT", "MERCHANT", "CASH_OUT_AGENT"]
    amount: float = Field(gt=0, le=10_000_000)
    payer_balance_before: float = Field(ge=0)
    device_id: str | None = Field(default=None, max_length=36)
    ip_subnet_24: str | None = Field(default=None, max_length=43)
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    mcc: str = Field(pattern=r"^\d{4}$")
    auth_method: Literal["BIOMETRIC", "PIN", "OTP_SMS", "CARD_CVV", "NONE"]
    session_age_sec: int = Field(ge=0)
    failed_auth_count_15m: int = Field(ge=0)


class ScoreResponse(BaseModel):
    transaction_id: int
    decision: Action
    fraud_probability: float
    raw_score: float
    expected_cost_egp: float
    latency_ms: float


def create_app(
    model: Model, processor: FeatureProcessor, backend: InMemoryBackend, policy: DecisionPolicy
) -> FastAPI:
    app = FastAPI(title="Fraud scoring", version="0.1.0")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    # No await inside: each payment is read, scored and recorded before the next one starts.
    @app.post("/v1/score")
    async def score(request: ScoreRequest) -> ScoreResponse:
        started = time.perf_counter()
        event = PaymentEvent(**request.model_dump())
        features = processor.extract(event, backend.read(event))
        raw = model.score(np.array([features], dtype=np.float32))
        backend.update(event)
        probability = float(model.calibrator(raw)[0])
        action, cost = decide(policy, probability, event.amount)
        return ScoreResponse(
            transaction_id=event.transaction_id,
            decision=action,
            fraud_probability=probability,
            raw_score=float(raw[0]),
            expected_cost_egp=round(cost, 2),
            latency_ms=round((time.perf_counter() - started) * 1000, 3),
        )

    return app


def create_default_app() -> FastAPI:
    """Load everything from disk and warm the state with the last days of history."""
    raw = Path(os.environ.get("FRAUD_RAW_DIR", "data/raw"))
    registry = Path(os.environ.get("FRAUD_MODEL_DIR", "data/registry/tabular"))
    warm_days = int(os.environ.get("FRAUD_WARM_DAYS", "30"))
    backend = InMemoryBackend()
    history = pl.read_parquet(raw / "transactions.parquet")
    newest = history["event_ts_ms"].max()
    assert isinstance(newest, int)
    for event in events_from(history.filter(pl.col("event_ts_ms") > newest - warm_days * DAY_MS)):
        backend.update(event)
    return create_app(
        Model.load(registry),
        FeatureProcessor(load_reference(raw)),
        backend,
        load_yaml(os.environ.get("FRAUD_POLICY", "configs/decision_policy.yaml"), DecisionPolicy),
    )
