"""The state in Redis gives the features the model was trained on, also when things go wrong."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager

import msgspec
import numpy as np
import pytest
from conftest import World
from redis import Redis
from services import redis_namespace

from fraud_detection.common.schemas import PaymentEvent
from fraud_detection.common.settings import Settings
from fraud_detection.features.offline_replay import events_from
from fraud_detection.features.redis_store import (
    CONNECTIONS,
    RedisStore,
    clear,
    frozen_key,
    load_history,
)
from fraud_detection.features.state_backend import DAY, HOUR, MINUTE, EntityState, InMemoryBackend
from fraud_detection.features.state_store import StateUnavailable, TransactionConflict

T0 = 1_770_000_000_000


@pytest.fixture
def live() -> Iterator[Settings]:
    with redis_namespace() as settings:
        yield settings


@asynccontextmanager
async def connected(settings: Settings) -> AsyncIterator[RedisStore]:
    store = RedisStore.connect(settings.redis_url, settings.redis_prefix)
    try:
        yield store
    finally:
        await store.close()


def observe_all(settings: Settings, payments: list[PaymentEvent]) -> list[EntityState]:
    async def go() -> list[EntityState]:
        async with connected(settings) as store:
            return [await store.observe(p) for p in payments]

    return asyncio.run(go())


def start_empty(settings: Settings) -> None:
    load_history(Redis.from_url(settings.redis_url), settings.redis_prefix, [])


def payment(i: int, ts: int, **changes: object) -> PaymentEvent:
    base = PaymentEvent(
        transaction_id=i,
        event_ts_ms=ts,
        channel="P2P_INSTANT",
        payer_account_id="A",
        payee_id="B",
        payee_type="ACCOUNT",
        amount=100.0,
        payer_balance_before=1000.0,
        device_id="D",
        ip_subnet_24="10.0.0.0/24",
        lat=30.0,
        lon=31.2,
        mcc="4829",
        auth_method="PIN",
        session_age_sec=10,
        failed_auth_count_15m=0,
    )
    return msgspec.structs.replace(base, **changes)


def test_features_equal_the_training_features(world: World, live: Settings) -> None:
    tx = world.tables["transactions"]
    history = len(tx) - 1000
    client = Redis.from_url(live.redis_url)
    load_history(client, live.redis_prefix, events_from(tx.head(history)))
    recent = list(events_from(tx.tail(1000)))
    states = observe_all(live, recent)
    online = [world.processor.extract(p, s) for p, s in zip(recent, states, strict=True)]
    offline = world.features[history:]
    np.testing.assert_allclose(np.array(online, np.float32), offline, rtol=0, atol=1e-6)


def test_window_edges_and_equal_times_match_memory(live: Settings) -> None:
    start_empty(live)
    gaps = [0, 0, MINUTE, 1, 5 * MINUTE, HOUR, DAY - HOUR, 1, DAY, DAY + 1]
    times = np.cumsum(gaps).tolist()
    payments = [
        payment(i, T0 + t, payer_account_id="AC"[i % 2], amount=10.01 + i)
        for i, t in enumerate(times)
    ]
    payments += [
        payment(50, payments[-1].event_ts_ms, channel="WALLET_CASH_IN"),
        payment(51, payments[-1].event_ts_ms + 5, channel="WALLET_CASH_OUT", device_id=None),
        payment(52, payments[-1].event_ts_ms + 9, payer_account_id="C", payee_id="A"),
    ]
    memory, expected = InMemoryBackend(), []
    for p in payments:
        expected.append(memory.read(p))
        memory.update(p)
    assert observe_all(live, payments) == expected


def test_a_repeated_request_counts_once(live: Settings) -> None:
    start_empty(live)
    first, second = payment(1, T0), payment(2, T0 + 1000)
    states = observe_all(live, [first, second, second, first, payment(3, T0 + 2000)])
    assert states[1] == states[2]
    assert states[0] == states[3]
    assert states[4].payer_count_24h == 2
    with pytest.raises(TransactionConflict):
        observe_all(live, [msgspec.structs.replace(first, amount=999.0)])


def test_simultaneous_payments_all_see_each_other(live: Settings) -> None:
    """Forty payments of one account at once: exactly one sees none before it, one sees one..."""
    start_empty(live)

    async def go() -> list[EntityState]:
        async with connected(live) as store:
            return await asyncio.gather(
                *(store.observe(payment(i, T0 + i, payee_id=f"P{i}")) for i in range(40))
            )

    assert sorted(s.payer_known_devices for s in asyncio.run(go())) == [0] + [1] * 39
    after = observe_all(live, [payment(99, T0 + 100)])[0]
    assert (after.payer_count_24h, after.payer_amount_24h) == (40, 40 * 10_000)


def test_a_late_payment_sees_its_own_window(live: Settings) -> None:
    start_empty(live)
    late = T0 + DAY - MINUTE
    states = observe_all(
        live,
        [
            payment(1, T0 - 30_000),  # inside the day before the late payment only
            payment(2, T0 + DAY, payee_id="NEW"),
            payment(3, late, payee_id="NEW"),
        ],
    )
    assert states[1].payer_count_24h == 0
    assert states[2].payer_count_24h == 1
    assert states[2].payee_first_ts is None  # the sighting of NEW is still in the future
    assert observe_all(live, [payment(4, T0 + DAY + 1, payee_id="NEW")])[0].payee_first_ts == late


def test_payments_that_come_at_once_wait_for_a_connection(live: Settings) -> None:
    start_empty(live)

    async def go() -> list[EntityState]:
        async with connected(live) as store:
            at_once = [store.observe(payment(i, T0 + i)) for i in range(3 * CONNECTIONS)]
            return await asyncio.gather(*at_once)

    assert len(asyncio.run(go())) == 3 * CONNECTIONS


def test_missing_history_is_refused(live: Settings) -> None:
    with pytest.raises(StateUnavailable):
        observe_all(live, [payment(1, T0)])
    start_empty(live)
    observe_all(live, [payment(1, T0)])
    clear(Redis.from_url(live.redis_url), live.redis_prefix)  # as if Redis had restarted
    with pytest.raises(StateUnavailable):
        observe_all(live, [payment(2, T0 + 1)])
    nowhere = msgspec.structs.replace(live, redis_url="redis://localhost:1")
    with pytest.raises(StateUnavailable):
        observe_all(nowhere, [payment(3, T0 + 2)])


def test_a_payment_that_touches_something_frozen_says_so(live: Settings) -> None:
    start_empty(live)
    client, key = Redis.from_url(live.redis_url), frozen_key(live.redis_prefix)

    def held(i: int, **changes: object) -> str | None:
        return observe_all(live, [payment(i, T0 + i, **changes)])[0].frozen

    assert held(1) is None
    for i, (entity, side) in enumerate(
        [("account:A", "payer"), ("account:B", "payee"), ("device:D", "device")], start=2
    ):
        client.sadd(key, entity)
        assert held(i) == side
        client.srem(key, entity)
        assert held(i) == side  # a repeated request keeps its answer
    client.sadd(key, "device:", "device:B", "account:D")  # other kinds, and no device at all
    assert held(9) is None
    assert held(10, device_id=None) is None
