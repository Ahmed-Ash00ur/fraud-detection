"""The live path with real services: HTTP and topic in, decisions out, rows in PostgreSQL."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from pathlib import Path

import msgspec
import psycopg
import pytest
from aiokafka import AIOKafkaConsumer, TopicPartition
from aiokafka.admin import AIOKafkaAdminClient
from conftest import ROOT, World
from fastapi.testclient import TestClient
from redis import Redis
from services import database_schema, need, redis_namespace

from fraud_detection.common.schemas import PaymentEvent
from fraud_detection.common.settings import Settings
from fraud_detection.features.offline_replay import events_from
from fraud_detection.features.redis_store import RedisStore, load_history
from fraud_detection.features.state_backend import EntityState
from fraud_detection.features.state_store import LocalStore, StateUnavailable
from fraud_detection.models.train_lgbm import Model
from fraud_detection.serving.app import create_app
from fraud_detection.serving.scorer import Scorer
from fraud_detection.stream import sink, worker
from fraud_detection.stream.publisher import DecisionPublisher
from fraud_detection.stream.topics import Topics, create_topics, new_producer


@pytest.fixture
def live(world: World, model_dir: Path) -> Iterator[Settings]:
    need(19092, "Redpanda")
    with redis_namespace() as base, database_schema(base.database_url) as url:
        settings = msgspec.structs.replace(
            base,
            topic_prefix=base.redis_prefix.replace(":", "."),
            database_url=url,
            raw_dir=world.raw,
            model_dir=model_dir,
            policy=ROOT / "configs/decision_policy.yaml",
        )
        try:
            yield settings
        finally:
            asyncio.run(delete_topics(settings))


async def delete_topics(settings: Settings) -> None:
    admin = AIOKafkaAdminClient(bootstrap_servers=settings.kafka_bootstrap)
    await admin.start()
    try:
        await admin.delete_topics(list(msgspec.structs.astuple(Topics.named(settings))))
    finally:
        await admin.close()


async def end_offsets(settings: Settings, topic: str) -> int:
    consumer = AIOKafkaConsumer(bootstrap_servers=settings.kafka_bootstrap)
    await consumer.start()
    try:
        parts = [TopicPartition(topic, p) for p in range(3)]
        return sum((await consumer.end_offsets(parts)).values())
    finally:
        await consumer.stop()


async def publish(settings: Settings, bodies: list[bytes]) -> None:
    """Keys as in production, so payments that must stay in order could be separated."""
    producer = new_producer(settings)
    await producer.start()
    try:
        for i, body in enumerate(bodies):
            await producer.send(Topics.named(settings).payments, body, key=str(i % 97).encode())
        await producer.flush()
    finally:
        await producer.stop()


async def until(
    done: Callable[[], bool], tasks: list[asyncio.Task[None]], timeout_s: float = 40
) -> None:
    async with asyncio.timeout(timeout_s):
        while not done():
            for task in tasks:
                if task.done():
                    task.result()
            await asyncio.sleep(0.1)


def stored(settings: Settings) -> dict[int, tuple[str, float, object]]:
    with psycopg.connect(settings.database_url) as db:
        rows = db.execute("SELECT transaction_id, decision, raw_score, reasons FROM decisions")
        return {r[0]: (r[1], r[2], r[3]) for r in rows}


def test_payments_flow_from_topic_to_database(world: World, live: Settings) -> None:
    """Includes a crash after scoring but before the offsets were committed."""
    tx = world.tables["transactions"].head(3000)
    history, recent = list(events_from(tx))[:2700], list(events_from(tx))[2700:]
    load_history(Redis.from_url(live.redis_url), live.redis_prefix, history)
    scorer, booster = Scorer.load(live), Model.load(live.model_dir).booster
    bodies = [msgspec.json.encode(p) for p in recent]
    wrong_channel = msgspec.structs.replace(recent[0], transaction_id=1, channel="BITCOIN")
    changed = msgspec.structs.replace(recent[0], amount=recent[0].amount + 1)
    bad = [b"not json", msgspec.json.encode(wrong_channel), msgspec.json.encode(changed)]

    async def go() -> int:
        await create_topics(live)
        store = RedisStore.connect(live.redis_url, live.redis_prefix)
        # The first 100 were scored by a worker that then died: Redis knows them, nobody else does.
        for body in bodies[:100]:
            await worker.score_one(body, scorer, store, asyncio.Event())
        await publish(live, bodies + bad + bodies[:50])  # and 50 arrive twice
        stop = asyncio.Event()
        tasks = [
            asyncio.create_task(worker.run(live, scorer, store, stop)),
            asyncio.create_task(sink.run(live, booster, stop)),
        ]
        try:
            await until(lambda: count(live) == len(recent), tasks)
            await asyncio.sleep(1)  # time for a wrong extra row to appear
        finally:
            stop.set()
            await asyncio.gather(*tasks)
            await store.close()
        return await end_offsets(live, Topics.named(live).rejected)

    assert asyncio.run(go()) == len(bad)
    rows = stored(live)
    offline = Model.load(live.model_dir).score(world.features[2700:3000])
    assert rows.keys() == {p.transaction_id for p in recent}
    for p, expected in zip(recent, offline, strict=True):
        assert rows[p.transaction_id][1] == pytest.approx(expected, abs=1e-5)


def count(settings: Settings) -> int:
    try:
        return len(stored(settings))
    except psycopg.errors.UndefinedTable:
        return 0


def test_api_decisions_reach_the_topic(world: World, live: Settings) -> None:
    app = create_app(Scorer.load(live), LocalStore(), DecisionPublisher(live))
    with TestClient(app) as api:
        for row in world.tables["transactions"].head(20).iter_rows(named=True):
            assert api.post("/v1/score", json=row).status_code == 200
        # Leaving the block stops the app, which first publishes what is waiting.
    assert api.get("/health").json()["unpublished"] == 0
    assert asyncio.run(end_offsets(live, Topics.named(live).decisions)) == 20


def test_reasons_are_the_largest_increases(world: World, model_dir: Path) -> None:
    model = Model.load(model_dir)
    x = world.features[model.score(world.features).argsort()[-3:]]
    rows = [[None if v != v else float(v) for v in row] for row in x]
    for reasons in sink.explain(model.booster, rows):
        assert 1 <= len(reasons) <= sink.TOP_REASONS
        assert all(r.log_odds > 0 for r in reasons)
        assert reasons == sorted(reasons, key=lambda r: -r.log_odds)


def test_worker_waits_for_history(world: World, model_dir: Path) -> None:
    """A payment is neither skipped nor scored blind while the state is unavailable."""

    class Recovering(LocalStore):
        failures = 1

        async def observe(self, event: PaymentEvent) -> EntityState:
            if self.failures:
                self.failures -= 1
                raise StateUnavailable
            return await super().observe(event)

    settings = Settings(
        raw_dir=world.raw, model_dir=model_dir, policy=ROOT / "configs/decision_policy.yaml"
    )
    body = msgspec.json.encode(next(events_from(world.tables["transactions"])))
    decision = asyncio.run(
        worker.score_one(body, Scorer.load(settings), Recovering(), asyncio.Event())
    )
    assert decision is not None
