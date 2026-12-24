"""Keep reviews near the daily budget by setting the price of a review in Redis.

`python -m fraud_detection.stream.budget_controller`

It uses the same function as the backtest, and event time, so replays work too. The price expires
when this program stops; payments are then decided with the fallback price of the policy.
"""

from __future__ import annotations

import asyncio
import logging

import numpy as np
import psycopg
from redis.asyncio import Redis

from fraud_detection.common.config import load_yaml
from fraud_detection.common.settings import Settings
from fraud_detection.decisioning.budget import LOOKBACK_DAYS, review_price
from fraud_detection.decisioning.cost_engine import DecisionPolicy
from fraud_detection.features.processor import UTC_OFFSET_MS
from fraud_detection.features.redis_store import price_key
from fraud_detection.features.state_backend import DAY
from fraud_detection.stream.schema import SCHEMA
from fraud_detection.stream.worker import stop_on_signal

log = logging.getLogger(__name__)
NO_MORE_REVIEWS = 1e12  # JSON has no infinity
PRICE_LIFETIME_S = 120
NEWEST = b"""
SELECT (extract(epoch FROM event_ts) * 1000)::bigint
FROM decisions ORDER BY event_ts DESC LIMIT 1"""
USED = b"""
SELECT count(*) FROM decisions
WHERE decision = 'REVIEW' AND event_ts >= to_timestamp(%s / 1000.0)"""
PAST = b"""
SELECT (extract(epoch FROM event_ts) * 1000)::bigint, review_value_egp FROM decisions
WHERE review_value_egp > 0
  AND event_ts >= to_timestamp(%s / 1000.0) AND event_ts < to_timestamp(%s / 1000.0)"""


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
    week = (midnight - LOOKBACK_DAYS * DAY, midnight)
    rows = await (await db.execute(PAST, week)).fetchall()
    if not rows:
        return None
    since = midnight - np.array([r[0] for r in rows], dtype=np.int64)  # above 0, up to 7 days
    values = np.array([r[1] for r in rows], dtype=np.float64)
    days = len(np.unique((since - 1) // DAY))
    return review_price(values, (-since) % DAY, local % DAY, remaining, days)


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
                await asyncio.sleep(settings.price_every_s)
    finally:
        await redis.delete(key)
        await redis.aclose()


async def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = Settings.from_env()
    await run(settings, load_yaml(settings.policy, DecisionPolicy), stop_on_signal())


if __name__ == "__main__":
    asyncio.run(main())
