"""Entity state in Redis, shared by every API process and stream worker.

The work happens in `redis_state.lua`. Redis runs a script alone, so two payments of one account
can never both miss each other, and a payment costs one round trip.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable
from itertools import batched
from pathlib import Path

import msgspec
from prometheus_client import Histogram
from redis import Redis
from redis.asyncio import BlockingConnectionPool
from redis.asyncio import Redis as AsyncRedis
from redis.exceptions import RedisError, ResponseError

from fraud_detection.common.schemas import PaymentEvent
from fraud_detection.features.state_backend import EntityState, piastres, set_baseline
from fraud_detection.features.state_store import StateUnavailable, TransactionConflict
from fraud_detection.monitoring.metrics import ANSWER_TIMES

SCRIPT = Path(__file__).with_name("redis_state.lua").read_text(encoding="utf-8")
CONNECTIONS = 100  # of one process
REMEMBER_S = 3600  # how long a repeated request is recognised
STATE = Histogram(
    "fraud_state_seconds", "Time to read and update the history in Redis.", buckets=ANSWER_TIMES
)


def price_key(prefix: str) -> str:
    return f"{prefix}review-price"


def frozen_key(prefix: str) -> str:
    """A set of `account:<id>` and `device:<id>`."""
    return f"{prefix}frozen"


def script_keys(prefix: str, event: PaymentEvent) -> list[str]:
    payer, payee = event.payer_account_id, event.payee_id
    return [
        f"{prefix}ready",
        f"{prefix}seen:{event.transaction_id}",
        f"{prefix}payer:{payer}",
        f"{prefix}sent:{payer}",
        f"{prefix}inflow:{payer}",
        f"{prefix}inflow:{payee}",
        f"{prefix}senders:{payee}",
        f"{prefix}cashout:{payer}",
        f"{prefix}cashout:{payee}",
        f"{prefix}device:{event.device_id or ''}",
        f"{prefix}subnet:{event.ip_subnet_24 or ''}",
        price_key(prefix),
        frozen_key(prefix),
    ]


def script_args(event: PaymentEvent, remember_s: int) -> list[str | int]:
    fingerprint = hashlib.blake2b(msgspec.json.encode(event), digest_size=8).hexdigest()
    return [
        event.event_ts_ms,
        piastres(event.amount),
        repr(float(event.amount)),
        repr(math.log1p(event.amount)),
        event.transaction_id,
        event.payer_account_id,
        event.payee_id,
        event.device_id or "",
        event.ip_subnet_24 or "",
        repr(float(event.lat)),
        repr(float(event.lon)),
        event.channel,
        fingerprint,
        remember_s,
    ]


def parse(answer: bytes) -> EntityState:
    """Read the numbers in the order in which the script writes them."""
    v = answer.split()

    def optional(i: int) -> int | None:
        return None if v[i] == b"-" else int(v[i])

    state = EntityState(
        payer_count_1m=int(v[0]),
        payer_count_5m=int(v[1]),
        payer_count_1h=int(v[2]),
        payer_count_24h=int(v[3]),
        payer_amount_5m=int(v[4]),
        payer_amount_1h=int(v[5]),
        payer_amount_24h=int(v[6]),
        payer_last_ts=optional(11),
        payer_last_lat=float(v[12]),
        payer_last_lon=float(v[13]),
        payer_inflow_30m=int(v[14]),
        payer_known_devices=int(v[15]),
        device_first_ts=optional(16),
        device_accounts_24h=int(v[17]),
        subnet_accounts_24h=int(v[18]),
        payee_first_ts=optional(19),
        payee_in_count_1h=int(v[20]),
        payee_in_count_24h=int(v[21]),
        payee_in_amount_24h=int(v[22]),
        payee_senders_1h=int(v[23]),
        payee_senders_24h=int(v[24]),
        payee_cashout_24h=int(v[25]),
        review_price=None if v[26] == b"-" else float(v[26]),
        frozen=None if v[27] == b"-" else v[27].decode(),
    )
    set_baseline(state, float(v[7]), float(v[8]), float(v[9]), float(v[10]))
    return state


class RedisStore:
    def __init__(self, client: AsyncRedis, prefix: str, remember_s: int = REMEMBER_S) -> None:
        self._client = client
        self._prefix = prefix
        self._remember_s = remember_s
        self._script = client.register_script(SCRIPT)

    @classmethod
    def connect(cls, url: str, prefix: str) -> RedisStore:
        # A caller may try again after a timeout: the script recognises the transaction.
        # When all connections are busy, a payment waits for one. The default pool refuses it at
        # once, which turned every stall of half a second into refused payments.
        pool = BlockingConnectionPool.from_url(
            url,
            max_connections=CONNECTIONS,
            timeout=1,
            socket_timeout=1,
            socket_connect_timeout=1,
        )
        return cls(AsyncRedis.from_pool(pool), prefix)

    async def observe(self, event: PaymentEvent) -> EntityState:
        try:
            with STATE.time():
                answer = await self._script(
                    keys=script_keys(self._prefix, event), args=script_args(event, self._remember_s)
                )
        except ResponseError as error:
            if str(error).startswith("CONFLICT"):
                raise TransactionConflict(str(error)) from error
            raise StateUnavailable(str(error)) from error
        except RedisError as error:
            raise StateUnavailable(str(error)) from error
        return parse(answer)

    async def is_ready(self) -> bool:
        try:
            return bool(await self._client.exists(f"{self._prefix}ready"))
        except RedisError:
            return False

    async def close(self) -> None:
        await self._client.aclose()


def clear(client: Redis, prefix: str) -> int:
    """Delete the keys under `prefix`, and nothing else in this Redis."""
    if not prefix:
        raise ValueError("refusing to clear without a prefix")
    deleted = 0
    for keys in batched(client.scan_iter(match=f"{prefix}*", count=5000), 5000):
        deleted += int(client.unlink(*keys))
    return deleted


def load_history(client: Redis, prefix: str, events: Iterable[PaymentEvent]) -> int:
    """Record past payments in time order, then mark the state as ready."""
    if client.exists(f"{prefix}ready"):
        raise RuntimeError("the state is already loaded; clear it first")
    sha, loaded = client.script_load(SCRIPT), 0
    for group in batched(events, 1000):
        pipe = client.pipeline(transaction=False)
        for event in group:
            keys = script_keys(prefix, event)
            pipe.evalsha(sha, len(keys), *keys, *script_args(event, 0))
        pipe.execute()
        loaded += len(group)
    client.set(f"{prefix}ready", 1)
    return loaded
