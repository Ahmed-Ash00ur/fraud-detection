"""The story that `docker-compose.demo.yml` tells: a tactic change, noticed and answered live.

`python -m fraud_detection.stream.demo prepare`   everything up to the evening of day 73
`python -m fraud_detection.stream.demo play`      payments from day 74 on; fraud changes on day 75

The first `prepare` simulates the world, trains the model and loads the history, and Redis saves
that history to disk. Whenever Redis starts again, it is back at the evening of day 73, so
`prepare` then only clears what the last run left behind.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import msgspec
import psycopg
from aiokafka.admin import AIOKafkaAdminClient
from redis import Redis

from fraud_detection.common.settings import Settings
from fraud_detection.models.registry import Registry
from fraud_detection.stream.replay import load, send
from fraud_detection.stream.schema import SCHEMA
from fraud_detection.stream.topics import Topics

HISTORY_DAYS = 73
PIPELINE = (
    ("simulating 90 days of payments", "simulator.runner"),
    ("computing features", "features.offline_replay"),
    ("training the first model", "models.train_lgbm"),
    ("exporting it", "models.export_onnx", "--features", "tabular"),
)
TRAINED = Path("data/trained")
CLEAR = b"""
TRUNCATE rescored, model_log, evenings, fraud_reports, freezes, fraud_labels, decisions
RESTART IDENTITY"""
# Everybody who can open Grafana can run any query through it, so it may only read.
READER = b"""
DO $$ BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'grafana') THEN
        CREATE ROLE grafana LOGIN PASSWORD 'grafana';
    END IF;
END $$;
GRANT USAGE ON SCHEMA public TO grafana;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO grafana"""


def say(text: str) -> None:
    print(text, flush=True)


def train_once() -> None:
    if TRAINED.exists():
        return
    for text, module, *options in PIPELINE:
        say(f"{text} ...")
        command = [sys.executable, "-m", f"fraud_detection.{module}", *options]
        quiet = {**os.environ, "PYTHONWARNINGS": "ignore"}
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, env=quiet)
    TRAINED.touch()


async def forget_messages(settings: Settings) -> None:
    """Delete the topics. The broker then also forgets how far each reader had come."""
    admin = AIOKafkaAdminClient(bootstrap_servers=settings.kafka_bootstrap)
    await admin.start()
    try:
        await admin.delete_topics(list(msgspec.structs.astuple(Topics.named(settings))))
    finally:
        await admin.close()


def prepare(settings: Settings) -> None:
    started = time.perf_counter()
    redis = Redis.from_url(settings.redis_url)
    running = f"{settings.redis_prefix}demo-is-running"
    if redis.exists(running):
        say("the demo is already running; nothing to prepare")
        return
    train_once()
    if not redis.exists(f"{settings.redis_prefix}ready"):
        say(f"loading the payments of {HISTORY_DAYS} days into Redis ...")
        load(settings, 0, HISTORY_DAYS)
        redis.save()
    with psycopg.connect(settings.database_url, autocommit=True) as db:
        db.execute(SCHEMA.encode())
        db.execute(CLEAR)
        db.execute(READER)
    asyncio.run(forget_messages(settings))
    Registry(settings.model_dir).reset()
    shutil.rmtree(settings.model_dir / "versions", ignore_errors=True)
    redis.set(running, 1)
    say(f"ready after {time.perf_counter() - started:.0f} s")


def play(settings: Settings, tps: float, api: str) -> None:
    with psycopg.connect(settings.database_url) as db:
        decided = [row[0] for row in db.execute(b"SELECT transaction_id FROM decisions")]
    say(f"sending {tps:.0f} payments a second; fraudsters change their tactics on day 75")
    asyncio.run(send(settings, HISTORY_DAYS, None, tps, api, decided=decided))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "play"])
    parser.add_argument("--tps", type=float, default=250)
    parser.add_argument("--api", default="http://localhost:8000")
    args = parser.parse_args()
    if os.environ.get("FRAUD_DEMO") != "yes":
        raise SystemExit(
            "this deletes all decisions and verdicts; only for the demo's own database"
        )
    settings = Settings.from_env()
    if args.command == "prepare":
        prepare(settings)
    else:
        play(settings, args.tps, args.api)


if __name__ == "__main__":
    main()
