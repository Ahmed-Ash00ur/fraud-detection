"""What the running programs tell Prometheus about themselves.

Only what a program does right now: rate, time, errors, backlog. What happened to the money is in
PostgreSQL, on the clock of the payments; a replay runs days in minutes, and Prometheus would mix
the two clocks.

A program that runs once serves its metrics on `FRAUD_METRICS_PORT`. The API runs as several
processes behind one port, so they share files in `PROMETHEUS_MULTIPROC_DIR` and any one of them
answers for all. Without that directory `/metrics` describes one process.
"""

from __future__ import annotations

import os

from prometheus_client import REGISTRY, CollectorRegistry, Gauge, generate_latest, start_http_server
from prometheus_client.multiprocess import MultiProcessCollector

from fraud_detection.common.settings import Settings

# Seconds. Close together around the few milliseconds that an answer normally takes.
ANSWER_TIMES = (
    0.0005, 0.001, 0.0015, 0.002, 0.003, 0.004, 0.006, 0.008, 0.012, 0.025, 0.05, 0.1, 0.25, 1, 5,
)  # fmt: skip
LAST_ROUND = Gauge(
    "fraud_last_round_timestamp_seconds",
    "When the main loop of a program last came round. An old value means that it hangs.",
    ["program"],
)


def serve_metrics(settings: Settings) -> None:
    """Answer Prometheus from a thread of its own. Port 0 means no metrics."""
    if settings.metrics_port:
        start_http_server(settings.metrics_port)


def exposition() -> bytes:
    if "PROMETHEUS_MULTIPROC_DIR" not in os.environ:
        return generate_latest(REGISTRY)
    together = CollectorRegistry()
    MultiProcessCollector(together)  # type: ignore[no-untyped-call]
    return generate_latest(together)
