"""Real Redis, Redpanda and PostgreSQL for tests, each test in its own namespace."""

from __future__ import annotations

import asyncio
import os
import socket
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import msgspec
import psycopg
import pytest
from aiokafka.admin import AIOKafkaAdminClient
from redis import Redis

from fraud_detection.common.settings import Settings
from fraud_detection.features.redis_store import clear
from fraud_detection.stream.topics import Topics


def need(port: int, name: str) -> None:
    """Skip when a service is not running, except in CI, where that is a failure."""
    try:
        socket.create_connection(("localhost", port), timeout=1).close()
    except OSError:
        message = f"{name} is not running: `make up`"
        if os.environ.get("REQUIRE_SERVICES"):
            pytest.fail(message)
        pytest.skip(message)


@contextmanager
def redis_namespace() -> Iterator[Settings]:
    need(6379, "Redis")
    settings = Settings(redis_prefix=f"test-{uuid.uuid4().hex}:")
    try:
        yield settings
    finally:
        clear(Redis.from_url(settings.redis_url), settings.redis_prefix)


@contextmanager
def database_schema(url: str) -> Iterator[str]:
    """A database URL whose tables land in a schema that is dropped afterwards."""
    need(5432, "PostgreSQL")
    schema = f"test_{uuid.uuid4().hex}"
    with psycopg.connect(url, autocommit=True) as db:
        db.execute(f"CREATE SCHEMA {schema}".encode())
        try:
            yield f"{url}?options=-csearch_path%3D{schema}"
        finally:
            db.execute(f"DROP SCHEMA {schema} CASCADE".encode())


async def delete_topics(settings: Settings) -> None:
    admin = AIOKafkaAdminClient(bootstrap_servers=settings.kafka_bootstrap)
    await admin.start()
    try:
        await admin.delete_topics(list(msgspec.structs.astuple(Topics.named(settings))))
    finally:
        await admin.close()


async def until(
    done: Callable[[], bool], tasks: list[asyncio.Task[None]], timeout_s: float = 40
) -> None:
    async with asyncio.timeout(timeout_s):
        while not done():
            for task in tasks:
                if task.done():
                    task.result()
            await asyncio.sleep(0.1)
