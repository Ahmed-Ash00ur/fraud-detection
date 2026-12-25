"""Keep reviews near the daily budget by setting the price of a review in Redis.

`python -m fraud_detection.stream.budget_controller`

It uses the same function as the backtest, and event time, so replays work too. The price expires
when this program stops; payments are then decided with the fallback price of the policy.
"""

from __future__ import annotations

import asyncio
import logging
import math

import numpy as np
import psycopg
from prometheus_client import Gauge
from redis.asyncio import Redis

from fraud_detection.common.config import load_yaml
from fraud_detection.common.settings import Settings
from fraud_detection.decisioning.budget import LOOKBACK_DAYS, review_price
from fraud_detection.decisioning.cost_engine import DecisionPolicy
from fraud_detection.features.processor import UTC_OFFSET_MS
from fraud_detection.features.redis_store import price_key
from fraud_detection.features.state_backend import DAY
from fraud_detection.monitoring.metrics import LAST_ROUND, serve_metrics
from fraud_detection.stream.schema import SCHEMA
from fraud_detection.stream.worker import stop_on_signal

log = logging.getLogger(__name__)
NO_MORE_REVIEWS = 1e12  # JSON has no infinity
PRICE_LIFETIME_S = 120
PRICE = Gauge(
    "fraud_review_price_egp",
    "What a review has to save to be worth a place. No value when today's reviews are used up.",
)
# Redis refuses writes when it is full, and then no payment can be scored.
REDIS_USED = Gauge("fraud_redis_used_bytes", "Memory that Redis uses.")
REDIS_LIMIT = Gauge("fraud_redis_limit_bytes", "Memory at which Redis refuses writes.")
NEWEST = b"""
SELECT (extract(epoch FROM event_ts) * 1000)::bigint, model_version
FROM decisions ORDER BY event_ts DESC LIMIT 1"""
USED = b"""
SELECT count(*) FROM decisions
WHERE decision = 'REVIEW' AND event_ts >= to_timestamp(%s / 1000.0)"""
# After a switch of models, the values that the old one gave say little about the new one. The
# retrainer has scored those payments again; everything newer is taken as it was decided.
PAST = b"""
WITH again AS (SELECT event_ts, review_value_egp FROM rescored WHERE model_version = %(model)s),
     past AS (
         SELECT * FROM again
         UNION ALL
         SELECT event_ts, review_value_egp FROM decisions
         WHERE review_value_egp > 0
           AND event_ts > coalesce((SELECT max(event_ts) FROM again), '-infinity')
     )
SELECT (extract(epoch FROM event_ts) * 1000)::bigint, review_value_egp FROM past
WHERE event_ts >= to_timestamp(%(since)s / 1000.0)
  AND event_ts < to_timestamp(%(until)s / 1000.0)"""


async def current_price(db: psycopg.AsyncConnection, policy: DecisionPolicy) -> float | None:
    """The price for the time of the newest decision, or None without a day of history."""
    newest = await (await db.execute(NEWEST)).fetchone()
    if newest is None:
        return None
    local = newest[0] + UTC_OFFSET_MS
    midnight = newest[0] - local % DAY  # in Cairo
    used = await (await db.execute(USED, (midnight,))).fetchone()
    assert used is not None
    remaining = policy.daily_alert_budget - used[0]
    if remaining <= 0:
        return NO_MORE_REVIEWS
    week = {"model": newest[1], "since": midnight - LOOKBACK_DAYS * DAY, "until": midnight}
    rows = await (await db.execute(PAST, week)).fetchall()
    if not rows:
        return None
    since = midnight - np.array([r[0] for r in rows], dtype=np.int64)  # above 0, up to 7 days
    values = np.array([r[1] for r in rows], dtype=np.float64)
    days = len(np.unique((since - 1) // DAY))
    return review_price(values, (-since) % DAY, local % DAY, remaining, days)


async def note(redis: Redis, price: float | None) -> None:
    """Tell Prometheus about the round that just ended."""
    PRICE.set(math.nan if price is None or price >= NO_MORE_REVIEWS else price)
    memory = await redis.info("memory")
    REDIS_USED.set(memory["used_memory"])
    REDIS_LIMIT.set(memory["maxmemory"])
    LAST_ROUND.labels("budget").set_to_current_time()


async def run(settings: Settings, policy: DecisionPolicy, stop: asyncio.Event) -> None:
    redis = Redis.from_url(settings.redis_url)
    key = price_key(settings.redis_prefix)
    try:
        async with await psycopg.AsyncConnection.connect(
            settings.database_url, autocommit=True
        ) as db:
            await db.execute(SCHEMA.encode())
            while not stop.is_set():
                price = await current_price(db, policy)
                if price is not None:
                    await redis.set(key, repr(price), ex=PRICE_LIFETIME_S)
                await note(redis, price)
                await asyncio.sleep(settings.price_every_s)
    finally:
        await redis.delete(key)
        await redis.aclose()


async def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = Settings.from_env()
    serve_metrics(settings)
    await run(settings, load_yaml(settings.policy, DecisionPolicy), stop_on_signal())


if __name__ == "__main__":
    asyncio.run(main())
