"""Score payments that arrive on the payments topic.

`python -m fraud_detection.stream.worker`

Offsets are committed after the decisions are published. If the worker dies in between, the same
payments arrive again; Redis recognises their ids, so they get the same answer and count once.
"""

from __future__ import annotations

import asyncio
import logging
import signal
import time

import msgspec
from aiokafka import AIOKafkaConsumer
from prometheus_client import Counter, Histogram
from pydantic import ValidationError

from fraud_detection.common.settings import Settings
from fraud_detection.features.redis_store import RedisStore
from fraud_detection.features.state_store import (
    StateStore,
    StateUnavailable,
    TransactionConflict,
)
from fraud_detection.monitoring.metrics import LAST_ROUND, serve_metrics
from fraud_detection.serving.request import ScoreRequest
from fraud_detection.serving.scorer import Decision, Scorer
from fraud_detection.stream.topics import Topics, create_topics, new_producer

log = logging.getLogger(__name__)
REFUSED = Counter("fraud_payments_refused", "Messages that can never be scored.")
WAITED = Histogram(
    "fraud_payment_wait_seconds",
    "From the moment a payment was put on the topic until it was decided.",
    buckets=(0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.2, 0.5, 1, 2, 5, 10, 30, 60, 300),
)


def stop_on_signal() -> asyncio.Event:
    stop = asyncio.Event()
    for name in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(name, stop.set)
    return stop


async def score_one(
    value: bytes, scorer: Scorer, store: StateStore, stop: asyncio.Event
) -> Decision | None:
    """The decision, or None for a message that can never be scored."""
    try:
        payment = ScoreRequest.model_validate_json(value).payment()
    except ValidationError as error:
        log.warning("refused a message with %d errors", error.error_count())
        return None
    while True:
        try:
            return scorer(payment, await store.observe(payment))
        except TransactionConflict as error:
            log.warning("payment %d: %s", payment.transaction_id, error)
            return None
        except StateUnavailable as error:
            # Wait. Skipping would lose the payment, and scoring blind would be wrong.
            if stop.is_set():
                raise
            log.warning("waiting for the state: %s", error)
            await asyncio.sleep(1)


async def run(settings: Settings, scorer: Scorer, store: StateStore, stop: asyncio.Event) -> None:
    topics = Topics.named(settings)
    await create_topics(settings)
    consumer = AIOKafkaConsumer(
        topics.payments,
        bootstrap_servers=settings.kafka_bootstrap,
        group_id=f"{settings.topic_prefix}scorer",
        enable_auto_commit=False,
        auto_offset_reset="earliest",
    )
    producer = new_producer(settings)
    await consumer.start()
    await producer.start()
    following = asyncio.create_task(scorer.follow(settings))
    try:
        while not stop.is_set():
            batch = await consumer.getmany(timeout_ms=200, max_records=300)
            LAST_ROUND.labels("worker").set_to_current_time()
            sent = []
            # One at a time: each payment is part of the history of the next.
            for record in (r for records in batch.values() for r in records):
                decision = await score_one(record.value or b"", scorer, store, stop)
                if decision is None:
                    REFUSED.inc()
                WAITED.observe(max(time.time() - record.timestamp / 1000, 0))
                topic = topics.rejected if decision is None else topics.decisions
                body = record.value if decision is None else msgspec.json.encode(decision)
                sent.append(await producer.send(topic, body, key=record.key))
            if not sent:
                continue
            await asyncio.gather(*sent)
            await consumer.commit()
    finally:
        following.cancel()
        await producer.stop()
        await consumer.stop()


async def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = Settings.from_env()
    serve_metrics(settings)
    store = RedisStore.connect(settings.redis_url, settings.redis_prefix)
    try:
        await run(settings, Scorer.load(settings), store, stop_on_signal())
    finally:
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
