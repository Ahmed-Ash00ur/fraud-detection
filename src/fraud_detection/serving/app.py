"""Scoring API for callers that wait for the answer.

`uvicorn --factory fraud_detection.serving.app:create_default_app --workers 2`

State lives in Redis, so any number of processes can serve the same customers.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Protocol

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from fraud_detection.common.settings import Settings
from fraud_detection.decisioning.cost_engine import Action
from fraud_detection.features.redis_store import RedisStore
from fraud_detection.features.state_store import (
    StateStore,
    StateUnavailable,
    TransactionConflict,
)
from fraud_detection.serving.request import ScoreRequest
from fraud_detection.serving.scorer import Decision, Scorer
from fraud_detection.stream.publisher import DecisionPublisher


class ScoreResponse(BaseModel):
    transaction_id: int
    decision: Action
    fraud_probability: float
    raw_score: float
    expected_cost_egp: float
    frozen: str | None  # payer, payee or device, when an analyst froze it
    model_version: str
    latency_ms: float


class Publisher(Protocol):
    unpublished: int

    async def start(self) -> None: ...

    def publish(self, decision: Decision) -> None: ...

    async def stop(self) -> None: ...


def create_app(
    scorer: Scorer,
    store: StateStore,
    publisher: Publisher | None = None,
    follow: Settings | None = None,
) -> FastAPI:
    """With `follow`, a model that goes live in the registry is used without a restart."""

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if publisher is not None:
            await publisher.start()
        following = asyncio.create_task(scorer.follow(follow)) if follow is not None else None
        yield
        if following is not None:
            following.cancel()
        if publisher is not None:
            await publisher.stop()
        if isinstance(store, RedisStore):
            await store.close()

    app = FastAPI(title="Fraud scoring", version="0.3.0", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str | int]:
        """The process is alive. Unpublished decisions were answered but not recorded."""
        return {"status": "ok", "unpublished": publisher.unpublished if publisher else 0}

    @app.get("/ready")
    async def ready() -> dict[str, str]:
        if not await store.is_ready():
            raise HTTPException(503, "customer history is not loaded")
        return {"status": "ready", "model_version": scorer.version}

    @app.post("/v1/score")
    async def score(request: ScoreRequest) -> ScoreResponse:
        started = time.perf_counter()
        payment = request.payment()
        try:
            state = await store.observe(payment)
        except TransactionConflict as error:
            raise HTTPException(409, "transaction_id was used for another payment") from error
        except StateUnavailable as error:
            raise HTTPException(503, "customer history is unavailable") from error
        decision = scorer(payment, state)
        if publisher is not None:
            publisher.publish(decision)
        return ScoreResponse(
            transaction_id=payment.transaction_id,
            decision=decision.decision,
            fraud_probability=decision.fraud_probability,
            raw_score=decision.raw_score,
            expected_cost_egp=decision.expected_cost_egp,
            frozen=decision.frozen,
            model_version=decision.model_version,
            latency_ms=round((time.perf_counter() - started) * 1000, 3),
        )

    return app


def create_default_app() -> FastAPI:
    settings = Settings.from_env()
    return create_app(
        Scorer.load(settings),
        RedisStore.connect(settings.redis_url, settings.redis_prefix),
        DecisionPublisher(settings),
        follow=settings,
    )
