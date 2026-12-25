"""Publish the API's decisions in the background, so a slow broker never delays an answer."""

from __future__ import annotations

import asyncio
import logging

import msgspec
from aiokafka import AIOKafkaProducer
from aiokafka.errors import KafkaError
from prometheus_client import Counter

from fraud_detection.common.settings import Settings
from fraud_detection.serving.scorer import Decision
from fraud_detection.stream.topics import Topics, create_topics, new_producer

log = logging.getLogger(__name__)
QUEUE_SIZE = 20_000
STOP_TIMEOUT_S = 10.0
PUBLISHED = Counter("fraud_decisions_published", "Decisions of the API that reached the topic.")
LOST = Counter("fraud_decisions_lost", "Decisions of the API that were answered but not recorded.")


class DecisionPublisher:
    """Holds decisions while the broker is away. When the queue is full it counts what it drops."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._topic = Topics.named(settings).decisions
        self._queue: asyncio.Queue[Decision] = asyncio.Queue(QUEUE_SIZE)
        self._task: asyncio.Task[None] | None = None
        self._pending = 0
        self.unpublished = 0

    async def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    def publish(self, decision: Decision) -> None:
        try:
            self._queue.put_nowait(decision)
            self._pending += 1
        except asyncio.QueueFull:
            self._lost(1)

    async def stop(self) -> None:
        if self._task is None:
            return
        try:
            await asyncio.wait_for(self._queue.join(), STOP_TIMEOUT_S)
        except TimeoutError:
            self._lost(self._pending)
        self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)

    def _lost(self, n: int) -> None:
        self.unpublished += n
        LOST.inc(n)
        log.error("%d decisions were not published so far", self.unpublished)

    async def _connect(self) -> AIOKafkaProducer:
        while True:
            producer = new_producer(self._settings)
            try:
                await create_topics(self._settings)
                await producer.start()
                return producer
            except (KafkaError, OSError) as error:
                await producer.stop()
                log.warning("no connection to the broker, trying again: %s", error)
                await asyncio.sleep(1)

    async def _run(self) -> None:
        producer = await self._connect()
        try:
            while True:
                batch = [await self._queue.get()]
                while not self._queue.empty() and len(batch) < 500:
                    batch.append(self._queue.get_nowait())
                await self._send(producer, batch)
                PUBLISHED.inc(len(batch))
                self._pending -= len(batch)
                for _ in batch:
                    self._queue.task_done()
        finally:
            await producer.stop()

    async def _send(self, producer: AIOKafkaProducer, batch: list[Decision]) -> None:
        # A batch that fails is sent again. The sink ignores decisions it already has.
        while True:
            try:
                sent = [
                    await producer.send(
                        self._topic, msgspec.json.encode(d), key=d.payment.payer_account_id.encode()
                    )
                    for d in batch
                ]
                await asyncio.gather(*sent)
                return
            except KafkaError as error:
                log.warning("publishing failed, trying again: %s", error)
                await asyncio.sleep(1)
