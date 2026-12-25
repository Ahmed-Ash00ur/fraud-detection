"""Measure how fast the API answers at a fixed rate of payments (PLAN.md section 0, item 22).

`python scripts/load_test.py`   needs `make up`, and the data and model of a simulated world

Requests leave on a fixed schedule whether or not earlier ones were answered, and latency counts
from the scheduled moment. A tool that waits for answers slows down together with the server and
never sees its queue.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
import platform
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import msgspec
import numpy as np
import uvloop
from aiokafka import AIOKafkaConsumer, TopicPartition
from aiokafka.admin import AIOKafkaAdminClient
from numpy.typing import NDArray
from redis import Redis

from fraud_detection.common.settings import Settings
from fraud_detection.features.offline_replay import events_from
from fraud_detection.features.redis_store import clear, load_history
from fraud_detection.stream.replay import payments_between
from fraud_detection.stream.topics import PARTITIONS, Topics

HOST, PORT = "127.0.0.1", 8010
TARGETS_MS = {"p50": 10.0, "p95": 25.0, "p99": 50.0}


class Run(msgspec.Struct):
    requests: int
    errors: int
    rate: float
    p50: float
    p95: float
    p99: float
    p999: float
    max: float
    server_p50: float
    server_p99: float

    def passed(self) -> bool:
        return self.errors == 0 and all(getattr(self, k) < v for k, v in TARGETS_MS.items())


class Client:
    """Keep-alive HTTP connections; opens another one whenever all are busy."""

    def __init__(self) -> None:
        self._free: list[tuple[asyncio.StreamReader, asyncio.StreamWriter]] = []

    async def post(self, request: bytes) -> tuple[int, bytes]:
        while self._free and self._free[-1][0].at_eof():  # closed by the server while idle
            self._free.pop()[1].close()
        pair = self._free.pop() if self._free else await asyncio.open_connection(HOST, PORT)
        reader, writer = pair
        writer.write(request)
        head = await reader.readuntil(b"\r\n\r\n")
        size = int(head.lower().split(b"content-length:")[1].split(b"\r\n")[0])
        body = await reader.readexactly(size)
        self._free.append(pair)
        return int(head[9:12]), body

    def close(self) -> None:
        for _, writer in self._free:
            writer.close()


def http(body: bytes) -> bytes:
    head = (
        f"POST /v1/score HTTP/1.1\r\nHost: {HOST}\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n\r\n"
    )
    return head.encode() + body


async def drive(client: Client, requests: list[bytes], rate: float) -> Run:
    n = len(requests)
    latency, server = np.full(n, np.nan), np.full(n, np.nan)
    started = time.perf_counter() + 0.1

    async def one(i: int) -> None:
        due = started + i / rate
        try:
            async with asyncio.timeout(10):
                status, body = await client.post(requests[i])
        except (OSError, EOFError, TimeoutError) as error:
            print(f"request {i} failed: {error!r}", flush=True)
            return
        if status != 200:
            print(f"request {i} was answered with {status}: {body!r}", flush=True)
        else:
            latency[i] = (time.perf_counter() - due) * 1000
            server[i] = json.loads(body)["latency_ms"]

    async with asyncio.TaskGroup() as group:
        for i in range(n):
            wait = started + i / rate - time.perf_counter()
            if wait > 0:
                await asyncio.sleep(wait)
            group.create_task(one(i))
        sent_in = time.perf_counter() - started
    return summary(latency, server, n / sent_in)


def summary(latency: NDArray[np.float64], server: NDArray[np.float64], rate: float) -> Run:
    ok = ~np.isnan(latency)
    p = np.percentile(latency[ok], [50, 95, 99, 99.9, 100]).round(2).tolist()
    s = np.percentile(server[ok], [50, 99]).round(2).tolist()
    return Run(len(latency), int((~ok).sum()), round(rate, 1), *p, *s)


async def recorded(settings: Settings, delete: bool) -> int:
    """Decisions that reached the topic. Afterwards the topics of this test are deleted."""
    topics = Topics.named(settings)
    consumer = AIOKafkaConsumer(bootstrap_servers=settings.kafka_bootstrap)
    await consumer.start()
    try:
        parts = [TopicPartition(topics.decisions, p) for p in range(PARTITIONS)]
        total = sum((await consumer.end_offsets(parts)).values())
    finally:
        await consumer.stop()
    if delete:
        admin = AIOKafkaAdminClient(bootstrap_servers=settings.kafka_bootstrap)
        await admin.start()
        await admin.delete_topics(list(msgspec.structs.astuple(topics)))
        await admin.close()
    return total


def start_server(settings: Settings, workers: int) -> subprocess.Popen[bytes]:
    values = msgspec.structs.asdict(settings)
    env = {**os.environ, **{f"FRAUD_{k.upper()}": str(v) for k, v in values.items()}}
    # As in the demo: the processes share their metrics.
    env["PROMETHEUS_MULTIPROC_DIR"] = tempfile.mkdtemp(prefix="metrics-")
    app = "fraud_detection.serving.app:create_default_app"
    command = [sys.executable, "-m", "uvicorn", "--factory", app, "--host", HOST]
    command += ["--port", str(PORT), "--workers", str(workers), "--no-access-log"]
    command += ["--timeout-keep-alive", "75"]
    server = subprocess.Popen([*command, "--log-level", "warning"], env=env)
    for _ in range(120):
        try:
            with urllib.request.urlopen(f"http://{HOST}:{PORT}/ready", timeout=1):
                return server
        except (urllib.error.URLError, OSError):
            if server.poll() is not None:
                raise SystemExit("the API did not start") from None
            time.sleep(0.5)
    server.terminate()
    raise SystemExit("the API was not ready in time")


def report(runs: list[Run], args: argparse.Namespace, sent: int, stored: int) -> str:
    worst = max(runs, key=lambda r: r.p99)
    lines = [
        "# Phase 3: API latency",
        "",
        f"{args.rate:.0f} payments a second for {args.seconds} seconds, {len(runs)} runs after a "
        f"{args.warmup}-second warm-up. {args.workers} API processes. Consecutive payments of a "
        f"simulated world, with {args.history_days} days of history in Redis.",
        "Milliseconds from the moment a request was due to be sent until its answer was read.",
        "",
        "| Run | Rate | Errors | p50 | p95 | p99 | p99.9 | max | p50 in the API | p99 in the API |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *(
            f"| {i} | {r.rate:.0f}/s | {r.errors} of {r.requests} | {r.p50} | {r.p95} | {r.p99} "
            f"| {r.p999} | {r.max} | {r.server_p50} | {r.server_p99} |"
            for i, r in enumerate(runs, 1)
        ),
        "| target | | 0 | < 10 | < 25 | < 50 | | | | |",
        "",
        f"Worst run by p99: {worst.p99} ms. "
        f"All targets met in every run: {'yes' if all(r.passed() for r in runs) else 'no'}. "
        f"Decisions published to Redpanda: {stored} of {sent}.",
        "",
        f"Measured on {platform.machine()} with {os.cpu_count()} hardware threads under WSL2. The "
        "load generator, the API, Redis and Redpanda shared this one laptop, and nothing crossed "
        "a network, so these numbers describe the software, not a deployment.",
        "",
    ]
    return "\n".join(lines)


async def measure(requests: list[bytes], args: argparse.Namespace) -> tuple[Run, list[Run]]:
    """The warm-up, then the runs that count."""
    client, warm = Client(), int(args.rate * args.warmup)
    warmup = await drive(client, requests[:warm], args.rate)
    print("warm-up", warmup, flush=True)
    size, runs = int(args.rate * args.seconds), []
    for i in range(args.runs):
        gc.collect()
        begin = warm + i * size
        runs.append(await drive(client, requests[begin : begin + size], args.rate))
        print(runs[-1], flush=True)
    client.close()
    return warmup, runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/seeds/101"))
    parser.add_argument("--out", type=Path, help="folder for the report")
    parser.add_argument("--rate", type=float, default=500)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--first-day", type=int, default=60)
    parser.add_argument("--history-days", type=int, default=30)
    args = parser.parse_args()

    name = f"load-{uuid.uuid4().hex[:8]}"
    settings = Settings(
        redis_prefix=f"{name}:",
        topic_prefix=f"{name}.",
        raw_dir=args.data / "raw",
        model_dir=args.data / "registry/tabular",
    )
    needed = int(args.rate * (args.warmup + args.runs * args.seconds))
    frame = payments_between(settings, args.first_day, None).head(needed)
    if len(frame) < needed:
        raise SystemExit(f"only {len(frame)} payments from day {args.first_day}, need {needed}")
    requests = [http(msgspec.json.encode(p)) for p in events_from(frame)]
    redis = Redis.from_url(settings.redis_url)
    try:
        begin = args.first_day - args.history_days
        history = payments_between(settings, begin, args.first_day)
        n = load_history(redis, settings.redis_prefix, events_from(history))
        print(f"loaded {n} payments, Redis uses {redis.info('memory')['used_memory_human']}")
        server = start_server(settings, args.workers)
        try:
            gc.freeze()
            warmup, runs = uvloop.run(measure(requests, args))
        finally:
            server.send_signal(signal.SIGTERM)  # publishes what is still waiting
            server.wait(timeout=30)
        stored = asyncio.run(recorded(settings, delete=True))
    finally:
        clear(redis, settings.redis_prefix)
    text = report(runs, args, needed, stored)
    print(text)
    if args.out:
        (args.out / "phase3_latency.md").write_text(text, encoding="utf-8")
        body = {"workers": args.workers, "published": stored, "runs": runs}
        raw = msgspec.json.format(msgspec.json.encode(body), indent=2)
        (args.out / "phase3_latency.json").write_bytes(raw + b"\n")
    failed = warmup.errors + sum(r.errors for r in runs)
    if failed or stored != needed:
        raise SystemExit(
            f"{failed} requests failed, {warmup.errors} of them in the warm-up; "
            f"{needed - failed - stored} answered decisions did not reach the topic"
        )


if __name__ == "__main__":
    main()
