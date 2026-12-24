"""Prepare and drive the live system with simulated payments.

`python -m fraud_detection.stream.replay load --until-day 60`        history into Redis
`python -m fraud_detection.stream.replay send --from-day 60 --tps 30` payments into the topic

While sending, it also plays the bank's complaints system: a fraud report reaches PostgreSQL before
the first payment that was made after it.
"""

from __future__ import annotations

import argparse
import asyncio
import time
from collections import deque

import msgspec
import polars as pl
import psycopg
from redis import Redis

from fraud_detection.common.settings import Settings
from fraud_detection.features.offline_replay import events_from
from fraud_detection.features.redis_store import clear, load_history
from fraud_detection.models.dataset import load_start_ms
from fraud_detection.stream.schema import SCHEMA
from fraud_detection.stream.topics import Topics, create_topics, new_producer

DAY_MS = 86_400_000
REPORT = b"""
INSERT INTO fraud_reports (reported_at, transaction_id, typology, label_source)
VALUES (to_timestamp(%s / 1000.0), %s, %s, %s) ON CONFLICT DO NOTHING"""
Report = tuple[int, int, str, str]  # when, which payment, what, from whom


def payments_between(settings: Settings, first_day: int, end_day: int | None) -> pl.DataFrame:
    """Payments from `first_day` up to but not including `end_day`. The simulation starts on 0."""
    start = load_start_ms(settings.raw_dir)
    ts = pl.col("event_ts_ms")
    frame = pl.scan_parquet(settings.raw_dir / "transactions.parquet")
    frame = frame.filter(ts >= start + first_day * DAY_MS)
    if end_day is not None:
        frame = frame.filter(ts < start + end_day * DAY_MS)
    return frame.collect()


def load(settings: Settings, from_day: int, until_day: int | None) -> None:
    client = Redis.from_url(settings.redis_url)
    started = time.perf_counter()
    clear(client, settings.redis_prefix)
    history = payments_between(settings, from_day, until_day)
    n = load_history(client, settings.redis_prefix, events_from(history))
    print(f"loaded {n} payments in {time.perf_counter() - started:.0f}s")


def reports_until(settings: Settings, end_ms: int) -> list[Report]:
    labels = pl.scan_parquet(settings.raw_dir / "fraud_labels.parquet")
    labels = labels.filter(pl.col("is_fraud") & (pl.col("reported_at_ms") <= end_ms))
    columns = ("reported_at_ms", "transaction_id", "fraud_typology", "label_source")
    return labels.select(columns).sort("reported_at_ms", "transaction_id").collect().rows()


async def send(settings: Settings, from_day: int, limit: int | None, tps: float) -> None:
    topics = Topics.named(settings)
    frame = payments_between(settings, from_day, None)
    frame = frame if limit is None else frame.head(limit)
    await create_topics(settings)
    producer = new_producer(settings)
    db = await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True)
    await db.execute(SCHEMA.encode())
    reports = deque(reports_until(settings, frame["event_ts_ms"].max()))  # type: ignore[arg-type]
    await producer.start()
    try:
        started = time.perf_counter()
        for i, payment in enumerate(events_from(frame)):
            if tps:
                await asyncio.sleep(started + i / tps - time.perf_counter())
            news = []
            while reports and reports[0][0] <= payment.event_ts_ms:
                news.append(reports.popleft())
            if news:
                async with db.cursor() as cursor:
                    await cursor.executemany(REPORT, news)
            key = payment.payer_account_id.encode()
            await producer.send(topics.payments, msgspec.json.encode(payment), key=key)
        await producer.flush()
    finally:
        await producer.stop()
        await db.close()
    print(f"sent {len(frame)} payments in {time.perf_counter() - started:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("load", help="replace the state in Redis with past payments")
    p.add_argument("--from-day", type=int, default=0)
    p.add_argument("--until-day", type=int)
    p = commands.add_parser("send", help="publish payments to the payments topic")
    p.add_argument("--from-day", type=int, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--tps", type=float, default=0, help="payments per second; 0 is no limit")
    args = parser.parse_args()
    settings = Settings.from_env()
    if args.command == "load":
        load(settings, args.from_day, args.until_day)
    else:
        asyncio.run(send(settings, args.from_day, args.limit, args.tps))


if __name__ == "__main__":
    main()
