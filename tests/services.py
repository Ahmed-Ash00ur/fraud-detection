"""Real Redis, Redpanda and PostgreSQL for tests, each test in its own namespace."""

from __future__ import annotations

import os
import socket
import uuid
from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
import pytest
from redis import Redis

from fraud_detection.common.settings import Settings
from fraud_detection.features.redis_store import clear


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
