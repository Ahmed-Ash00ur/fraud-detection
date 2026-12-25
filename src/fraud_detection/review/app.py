"""API for analysts: their cases, and what they decide.

`uvicorn --factory fraud_detection.review.app:create_default_app --port 8001`

It is separate from the scoring API, which must not wait for PostgreSQL. There is no login, so it
must only listen on this computer.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

import psycopg
from fastapi import Depends, FastAPI, HTTPException

from fraud_detection import __version__
from fraud_detection.common.config import load_yaml
from fraud_detection.common.settings import Settings
from fraud_detection.decisioning.cost_engine import DecisionPolicy
from fraud_detection.review.cases import (
    AlreadyDecided,
    CannotFreeze,
    CaseDetail,
    CaseList,
    Db,
    Feedback,
    Label,
    Queue,
    UnknownPayment,
    connect,
    list_cases,
    load_case,
    record,
)
from fraud_detection.stream.schema import SCHEMA


def create_app(settings: Settings) -> FastAPI:
    budget = load_yaml(settings.policy, DecisionPolicy).daily_alert_budget

    async def database() -> AsyncIterator[Db]:
        try:
            db = await connect(settings.database_url)
        except psycopg.OperationalError as error:
            raise HTTPException(503, "the database is unavailable") from error
        async with db:
            yield db

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        async with await connect(settings.database_url) as db:
            await db.execute(SCHEMA.encode())
        yield

    app = FastAPI(title="Fraud review", version=__version__, lifespan=lifespan)
    Database = Annotated[Db, Depends(database)]

    @app.get("/v1/cases")
    async def cases(db: Database, queue: Queue = "waiting") -> CaseList:
        return await list_cases(db, queue, budget)

    @app.get("/v1/cases/{transaction_id}")
    async def case(db: Database, transaction_id: int) -> CaseDetail:
        try:
            return await load_case(db, transaction_id)
        except UnknownPayment as error:
            raise HTTPException(404, "this payment is not known") from error

    @app.post("/v1/feedback")
    async def feedback(db: Database, verdict: Feedback) -> Label:
        try:
            return await record(db, verdict)
        except UnknownPayment as error:
            raise HTTPException(404, "this payment is not known") from error
        except CannotFreeze as error:
            raise HTTPException(422, str(error)) from error
        except AlreadyDecided as error:
            raise HTTPException(409, str(error)) from error

    return app


def create_default_app() -> FastAPI:
    return create_app(Settings.from_env())
