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
from prometheus_client import CONTENT_TYPE_LATEST, Histogram
from pydantic import BaseModel
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from fraud_detection import __version__
from fraud_detection.common.settings import Settings
from fraud_detection.decisioning.cost_engine import Action
from fraud_detection.features.redis_store import RedisStore
from fraud_detection.features.state_store import (
    StateStore,
    StateUnavailable,
    TransactionConflict,
)
from fraud_detection.monitoring.metrics import ANSWER_TIMES, exposition
from fraud_detection.serving.request import ScoreRequest
from fraud_detection.serving.scorer import Decision, Scorer
from fraud_detection.stream.publisher import DecisionPublisher

SCORE = "/v1/score"
REQUESTS = Histogram(
    "fraud_request_seconds",
    "Time to answer a payment inside the API, from the first byte handled to the last one sent.",
    ["status"],
    buckets=ANSWER_TIMES,
)


class ScoreResponse(BaseModel):
    transaction_id: int
    decision: Action
    fraud_probability: float
    raw_score: float
    expected_cost_egp: float
    frozen: str | None  # payer, payee or device, when an analyst froze it
    model_version: str
    latency_ms: float


class Timed:
    """Times every request for a score, also those refused before the endpoint sees them."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] != SCORE:
            await self._app(scope, receive, send)
            return
        started, status = time.perf_counter(), "500"

        async def note_status(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = str(message["status"])
            await send(message)

        try:
            await self._app(scope, receive, note_status)
        finally:
            REQUESTS.labels(status).observe(time.perf_counter() - started)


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

    app = FastAPI(title="Fraud scoring", version=__version__, lifespan=lifespan)
    app.add_middleware(Timed)

    @app.get("/health")
    async def health() -> dict[str, str | int]:
        """The process is alive. Unpublished decisions were answered but not recorded."""
        return {"status": "ok", "unpublished": publisher.unpublished if publisher else 0}

    @app.get("/ready")
    async def ready() -> dict[str, str]:
        if not await store.is_ready():
            raise HTTPException(503, "customer history is not loaded")
        return {"status": "ready", "model_version": scorer.version}

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(exposition(), media_type=CONTENT_TYPE_LATEST)

    @app.post(SCORE)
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
