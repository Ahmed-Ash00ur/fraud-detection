"""Carry the verdicts of analysts from PostgreSQL to the rest of the live system.

`python -m fraud_detection.stream.feedback`

Two independent jobs: publish new labels to the labels topic, and keep the frozen accounts and
devices in Redis equal to those in PostgreSQL. The whole set is compared each time, so it also
comes back after Redis has lost its data. A label can be published twice; `label_id` tells.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

import msgspec
import psycopg
from aiokafka.errors import KafkaError
from psycopg.rows import class_row
from redis.asyncio import Redis
from redis.exceptions import RedisError

from fraud_detection.common.settings import Settings
from fraud_detection.features.redis_store import frozen_key
from fraud_detection.monitoring.metrics import LAST_ROUND, serve_metrics
from fraud_detection.stream.schema import SCHEMA
from fraud_detection.stream.topics import Topics, create_topics, new_producer
from fraud_detection.stream.worker import stop_on_signal

log = logging.getLogger(__name__)
Pause = Callable[[], Awaitable[bool]]
Job = Callable[[Settings, Pause], Awaitable[None]]
OUTAGES = (KafkaError, RedisError, psycopg.OperationalError, OSError)


class LabelEvent(msgspec.Struct, frozen=True):
    """A verdict and what made the payment an alert. The newest `label_id` of a payment counts."""

    label_id: int
    transaction_id: int
    event_ts_ms: int
    reported_at_ms: int
    is_fraud: bool
    typology: str | None
    label_source: str
    decision: str
    fraud_probability: float
    review_value_egp: float
    review_price_egp: float
    model_version: str


UNPUBLISHED = b"""
SELECT l.label_id, l.transaction_id, (extract(epoch FROM d.event_ts) * 1000)::bigint AS event_ts_ms,
       (extract(epoch FROM l.reported_at) * 1000)::bigint AS reported_at_ms, l.is_fraud, l.typology,
       l.label_source, d.decision, d.fraud_probability, d.review_value_egp, d.review_price_egp,
       d.model_version
FROM fraud_labels l JOIN decisions d USING (transaction_id)
WHERE l.published_at IS NULL ORDER BY l.label_id LIMIT 500"""
PUBLISHED = b"UPDATE fraud_labels SET published_at = now() WHERE label_id = ANY(%s)"
ACTIVE = b"SELECT label_id, kind || ':' || entity_id FROM freezes WHERE released_at IS NULL"
LIVE = b"UPDATE freezes SET live_at = now() WHERE label_id = ANY(%s) AND live_at IS NULL"


async def sync_freezes(db: psycopg.AsyncConnection, redis: Redis, key: str) -> None:
    rows = await (await db.execute(ACTIVE)).fetchall()
    wanted = {str(entity).encode() for _, entity in rows}
    present = set(await redis.smembers(key))
    if new := wanted - present:
        await redis.sadd(key, *new)
    if lifted := present - wanted:
        await redis.srem(key, *lifted)
    if new or lifted:
        log.info("froze %d, lifted %d", len(new), len(lifted))
    await db.execute(LIVE, ([label for label, _ in rows],))


async def freeze_job(settings: Settings, pause: Pause) -> None:
    redis = Redis.from_url(settings.redis_url, socket_timeout=1, socket_connect_timeout=1)
    try:
        async with await psycopg.AsyncConnection.connect(
            settings.database_url, autocommit=True
        ) as db:
            while await pause():
                await sync_freezes(db, redis, frozen_key(settings.redis_prefix))
                LAST_ROUND.labels("feedback: freezes").set_to_current_time()
    finally:
        await redis.aclose()


async def publish_job(settings: Settings, pause: Pause) -> None:
    await create_topics(settings)
    topic = Topics.named(settings).labels
    producer = new_producer(settings)
    try:
        await producer.start()
        async with await psycopg.AsyncConnection.connect(
            settings.database_url, autocommit=True
        ) as db:
            while await pause():
                async with db.cursor(row_factory=class_row(LabelEvent)) as cursor:
                    labels = await (await cursor.execute(UNPUBLISHED)).fetchall()
                for label in labels:
                    await producer.send_and_wait(
                        topic, msgspec.json.encode(label), key=str(label.transaction_id).encode()
                    )
                if labels:
                    await db.execute(PUBLISHED, ([label.label_id for label in labels],))
                LAST_ROUND.labels("feedback: labels").set_to_current_time()
    finally:
        await producer.stop()


async def run(settings: Settings, stop: asyncio.Event) -> None:
    async with await psycopg.AsyncConnection.connect(settings.database_url) as db:
        await db.execute(SCHEMA.encode())

    async def pause() -> bool:
        """Wait for the next round. False when the program should end."""
        await asyncio.sleep(settings.feedback_every_s)
        return not stop.is_set()

    async def keep(job: Job) -> None:
        while not stop.is_set():
            try:
                await job(settings, pause)
            except OUTAGES as error:  # nothing is lost: PostgreSQL knows what is still to do
                log.warning("%s: trying again: %s", job.__name__, error)
                await asyncio.sleep(1)

    await asyncio.gather(keep(freeze_job), keep(publish_job))


async def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = Settings.from_env()
    serve_metrics(settings)
    await run(settings, stop_on_signal())


if __name__ == "__main__":
    asyncio.run(main())
