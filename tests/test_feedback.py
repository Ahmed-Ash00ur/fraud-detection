"""The feedback loop with real services: a verdict changes what happens to the next payment."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import httpx
import msgspec
import psycopg
import pytest
from aiokafka import AIOKafkaConsumer
from conftest import ROOT, World
from redis import Redis
from services import until

from fraud_detection.common.schemas import PaymentEvent
from fraud_detection.common.settings import Settings
from fraud_detection.features.offline_replay import events_from
from fraud_detection.features.redis_store import RedisStore, frozen_key, load_history
from fraud_detection.features.state_backend import EntityState
from fraud_detection.models.train_lgbm import Model
from fraud_detection.review.app import create_app
from fraud_detection.serving.scorer import Decision, Scorer
from fraud_detection.stream import feedback, sink
from fraud_detection.stream.schema import SCHEMA
from fraud_detection.stream.topics import Topics, create_topics, new_producer

MAX_DELAY_S = 2.0  # PLAN.md section 0, item 27


@pytest.fixture
def chain(world: World) -> dict[str, PaymentEvent]:
    """A victim pays m1, who pays m2, who pays back. One more payment is unrelated."""
    base = next(
        e for e in events_from(world.tables["transactions"][5000:]) if e.channel == "P2P_INSTANT"
    )
    names = world.tables["accounts"]["account_id"].to_list()
    victim, m1, m2, a, b = (n for n in names[-5:])

    def pay(i: int, payer: str, payee: str, amount: float) -> PaymentEvent:
        return msgspec.structs.replace(
            base,
            transaction_id=10_000_000 + i,
            event_ts_ms=base.event_ts_ms + i * 60_000,
            payer_account_id=payer,
            payee_id=payee,
            payee_type="ACCOUNT",
            amount=amount,
            payer_balance_before=amount * 2,
            device_id=f"device-of-{payer}",
            ip_subnet_24=f"net-of-{payer}",
        )

    return {
        "theft": pay(1, victim, m1, 9000),
        "hop": pay(2, m1, m2, 8900),
        "cash": pay(3, m2, m1, 8800),
        "other": pay(4, a, b, 100),
        "hop again": pay(5, m1, m2, 8900),
    }


def test_a_verdict_stops_the_next_payment(
    world: World, live: Settings, chain: dict[str, PaymentEvent]
) -> None:
    client = Redis.from_url(live.redis_url)
    load_history(client, live.redis_prefix, events_from(world.tables["transactions"][4000:5000]))
    scorer, booster = Scorer.load(live), Model.load(live.model_dir).booster
    key, mule = frozen_key(live.redis_prefix), chain["theft"].payee_id
    member = f"account:{mule}"

    async def takes(change: Callable[[], Awaitable[object]], frozen: bool) -> float:
        started = time.perf_counter()
        await change()
        await until(lambda: bool(client.sismember(key, member)) is frozen, tasks)
        return time.perf_counter() - started

    tasks: list[asyncio.Task[None]] = []
    with psycopg.connect(live.database_url) as db:
        db.execute(SCHEMA.encode())

    async def go() -> None:
        await create_topics(live)
        store = RedisStore.connect(live.redis_url, live.redis_prefix)
        producer, stop = new_producer(live), asyncio.Event()
        await producer.start()
        tasks.append(asyncio.create_task(sink.run(live, booster, stop)))
        tasks.append(asyncio.create_task(feedback.run(live, stop)))
        api = httpx.AsyncClient(
            transport=httpx.ASGITransport(create_app(live)), base_url="http://test"
        )

        async def score(name: str) -> Decision:
            decision = scorer(chain[name], await store.observe(chain[name]))
            await producer.send(Topics.named(live).decisions, msgspec.json.encode(decision))
            return decision

        async def judge(**verdict: object) -> int:
            body = {"transaction_id": chain["theft"].transaction_id, "analyst": "A", **verdict}
            response = await api.post("/v1/feedback", json=body)
            assert response.status_code == 200, response.text
            return int(response.json()["label_id"])

        try:
            assert (await score("theft")).frozen is None
            await until(lambda: stored(live, chain["theft"].transaction_id), tasks)

            fraud = {"is_fraud": True, "typology": "APP_SCAM", "freeze": ["payee"]}
            assert await takes(lambda: judge(**fraud), True) < MAX_DELAY_S
            hop, cash, other = [await score(n) for n in ("hop", "cash", "other")]
            assert (hop.decision, hop.frozen) == ("BLOCK", "payer")
            assert (cash.decision, cash.frozen) == ("BLOCK", "payee")
            assert other.frozen is None

            async def lose() -> None:
                client.delete(key)
                await until(lambda: not client.exists(key) or True, tasks)

            assert await takes(lose, True) < MAX_DELAY_S  # Redis lost its data

            first = (await api.get(f"/v1/cases/{chain['theft'].transaction_id}")).json()
            assert first["freezes"] == [{"kind": "account", "entity_id": mule, "live": True}]
            replaces = first["labels"][0]["label_id"]
            honest = lambda: judge(is_fraud=False, replaces=replaces)  # noqa: E731
            assert await takes(honest, False) < MAX_DELAY_S
            assert (await score("hop again")).frozen is None
            # A repeated request keeps the answer it got, also after the freeze was lifted.
            assert (await score("hop")).frozen == "payer"
            await until(lambda: not unpublished(live), tasks)
        finally:
            stop.set()
            await asyncio.gather(*tasks)
            await producer.stop()
            await store.close()
            await api.aclose()

    asyncio.run(go())
    published = asyncio.run(labels_on_topic(live, 2))
    assert [(e.is_fraud, e.typology) for e in published] == [(True, "APP_SCAM"), (False, None)]
    assert {e.transaction_id for e in published} == {chain["theft"].transaction_id}
    assert all(e.reported_at_ms >= e.event_ts_ms for e in published)


def stored(settings: Settings, transaction_id: int) -> bool:
    with psycopg.connect(settings.database_url) as db:
        query = b"SELECT 1 FROM decisions WHERE transaction_id = %s"
        return db.execute(query, (transaction_id,)).fetchone() is not None


def unpublished(settings: Settings) -> bool:
    with psycopg.connect(settings.database_url) as db:
        query = b"SELECT 1 FROM fraud_labels WHERE published_at IS NULL"
        return db.execute(query).fetchone() is not None


async def labels_on_topic(settings: Settings, n: int) -> list[feedback.LabelEvent]:
    consumer = AIOKafkaConsumer(
        Topics.named(settings).labels,
        bootstrap_servers=settings.kafka_bootstrap,
        auto_offset_reset="earliest",
    )
    await consumer.start()
    try:
        async with asyncio.timeout(20):
            found = [(await consumer.getone()).value for _ in range(n)]
    finally:
        await consumer.stop()
    events = [msgspec.json.decode(value, type=feedback.LabelEvent) for value in found]
    return sorted(events, key=lambda event: event.label_id)


def test_a_freeze_changes_the_decision_but_not_the_score(world: World, model_dir: Path) -> None:
    settings = Settings(
        raw_dir=world.raw,
        model_dir=model_dir,
        policy=ROOT / "configs/decision_policy.yaml",
    )
    scorer = Scorer.load(settings)
    for payment in events_from(world.tables["transactions"].head(200)):
        free = scorer(payment, EntityState(payer_count_1h=3, review_price=0.0))
        held = scorer(payment, EntityState(payer_count_1h=3, review_price=0.0, frozen="device"))
        assert (held.raw_score, held.fraud_probability) == (free.raw_score, free.fraud_probability)
        assert (held.decision, held.review_value_egp, held.frozen) == ("BLOCK", 0.0, "device")
        assert held.features is not None  # so that the sink can explain the score
