"""Topic names and partitions.

Payments have a single partition. A payment's features depend on the history of both its payer and
its payee, so no key keeps every related payment together: with three partitions, a backlog was
scored out of order and one score in six differed from training. One partition means one active
worker; a second one stands by. More would need a step that first gathers each account's history.
"""

from __future__ import annotations

import msgspec
from aiokafka import AIOKafkaProducer
from aiokafka.admin import AIOKafkaAdminClient, NewTopic
from aiokafka.errors import TopicAlreadyExistsError, for_code

from fraud_detection.common.settings import Settings

PAYMENT_PARTITIONS = 1
PARTITIONS = 3  # of the other topics


class Topics(msgspec.Struct, frozen=True):
    payments: str
    decisions: str
    rejected: str  # messages that can never be scored, kept for a person to look at
    labels: str  # verdicts of analysts

    @classmethod
    def named(cls, settings: Settings) -> Topics:
        p = settings.topic_prefix
        return cls(f"{p}payments", f"{p}decisions", f"{p}rejected", f"{p}labels")


async def create_topics(settings: Settings) -> None:
    admin = AIOKafkaAdminClient(bootstrap_servers=settings.kafka_bootstrap)
    await admin.start()
    try:
        topics = Topics.named(settings)
        # One request per topic, so that an existing one does not hide the others.
        for name in msgspec.structs.astuple(topics):
            partitions = PAYMENT_PARTITIONS if name == topics.payments else PARTITIONS
            response = await admin.create_topics([NewTopic(name, partitions, 1)])
            for _, code, *_ in response.topic_errors:
                error = for_code(code)
                if code and error is not TopicAlreadyExistsError:
                    raise error(name)
    finally:
        await admin.close()


def new_producer(settings: Settings) -> AIOKafkaProducer:
    return AIOKafkaProducer(
        bootstrap_servers=settings.kafka_bootstrap, enable_idempotence=True, linger_ms=5
    )
