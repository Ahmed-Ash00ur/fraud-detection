"""Store decisions in PostgreSQL, with reasons for the ones a person will look at.

`python -m fraud_detection.stream.sink`

Offsets are committed after the database commit and rows are keyed by transaction, so a decision
that arrives twice is stored once. On a database error the program stops with nothing lost: after a
restart the uncommitted messages arrive again.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime

import lightgbm as lgb
import msgspec
import numpy as np
import psycopg
from aiokafka import AIOKafkaConsumer
from psycopg.types.json import Jsonb

from fraud_detection.common.settings import Settings
from fraud_detection.features.processor import FEATURES
from fraud_detection.models.registry import Registry
from fraud_detection.monitoring.metrics import LAST_ROUND, serve_metrics
from fraud_detection.serving.scorer import Decision
from fraud_detection.stream.schema import SCHEMA
from fraud_detection.stream.topics import Topics, create_topics
from fraud_detection.stream.worker import stop_on_signal

log = logging.getLogger(__name__)
TOP_REASONS = 5
COLUMNS = (
    "transaction_id", "event_ts", "channel", "payer_account_id", "payee_id", "payee_type",
    "amount", "payer_balance_before", "device_id", "ip_subnet_24", "mcc", "auth_method",
    "decision", "frozen", "fraud_probability", "raw_score", "expected_cost_egp", "review_value_egp",
    "review_price_egp", "model_version", "reasons", "features", "feature_values", "scored_at",
)  # fmt: skip
INSERT = (
    f"INSERT INTO decisions ({', '.join(COLUMNS)}) VALUES ({', '.join(['%s'] * len(COLUMNS))}) "
    "ON CONFLICT (transaction_id) DO NOTHING"
)


class Reason(msgspec.Struct):
    feature: str
    value: float | None
    log_odds: float  # how much this feature raised the score


def explain(booster: lgb.Booster, rows: list[list[float | None]]) -> list[list[Reason]]:
    """Exact TreeSHAP values, largest increase first."""
    if not rows:
        return []
    x = np.array(rows, dtype=np.float32)  # None becomes NaN
    contributions = np.asarray(booster.predict(x, pred_contrib=True, num_threads=1))[:, :-1]
    return [
        [
            Reason(FEATURES[i], row[i], round(float(shap[i]), 4))
            for i in np.argsort(-shap)[:TOP_REASONS]
            if shap[i] > 0
        ]
        for row, shap in zip(rows, contributions, strict=True)
    ]


def time_of(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, UTC)


class Explainer:
    """Explains each decision with the model that made it, also right after a switch."""

    def __init__(self, registry: Registry) -> None:
        self._registry = registry
        self._boosters: dict[str, lgb.Booster] = {}

    def _booster(self, version: str) -> lgb.Booster:
        if version not in self._boosters:
            self._boosters[version] = self._registry.model(version).booster
        return self._boosters[version]

    def __call__(self, decisions: list[Decision]) -> dict[int, list[Reason]]:
        by_model: dict[str, list[Decision]] = {}
        for d in decisions:
            if d.decision != "APPROVE":
                by_model.setdefault(d.model_version, []).append(d)
        return {
            d.payment.transaction_id: reasons
            for version, alerts in by_model.items()
            for d, reasons in zip(
                alerts,
                explain(self._booster(version), [d.features for d in alerts]),
                strict=True,
            )
        }


def rows_for(decisions: list[Decision], explainer: Explainer) -> list[tuple[object, ...]]:
    reasons = explainer(decisions)
    return [
        (
            p.transaction_id, time_of(p.event_ts_ms), p.channel, p.payer_account_id, p.payee_id,
            p.payee_type, p.amount, p.payer_balance_before, p.device_id, p.ip_subnet_24, p.mcc,
            p.auth_method, d.decision, d.frozen, d.fraud_probability, d.raw_score,
            d.expected_cost_egp, d.review_value_egp, d.review_price_egp, d.model_version,
            Jsonb(msgspec.to_builtins(reasons[p.transaction_id])) if alert else None,
            Jsonb(dict(zip(FEATURES, d.features, strict=True))) if alert else None,
            d.features,
            time_of(d.scored_at_ms),
        )
        for d in decisions
        for p, alert in ((d.payment, d.decision != "APPROVE"),)
    ]  # fmt: skip


async def run(settings: Settings, explainer: Explainer, stop: asyncio.Event) -> None:
    await create_topics(settings)
    consumer = AIOKafkaConsumer(
        Topics.named(settings).decisions,
        bootstrap_servers=settings.kafka_bootstrap,
        group_id=f"{settings.topic_prefix}sink",
        enable_auto_commit=False,
        auto_offset_reset="earliest",
    )
    async with await psycopg.AsyncConnection.connect(settings.database_url) as db:
        await db.execute(SCHEMA.encode())
        await db.commit()
        await consumer.start()
        try:
            while not stop.is_set():
                batch = await consumer.getmany(timeout_ms=200, max_records=1000)
                LAST_ROUND.labels("sink").set_to_current_time()
                values = [r.value for records in batch.values() for r in records]
                if not values:
                    continue
                decisions = [msgspec.json.decode(v, type=Decision) for v in values]
                async with db.cursor() as cursor:
                    await cursor.executemany(INSERT, rows_for(decisions, explainer))
                await db.commit()
                await consumer.commit()
        finally:
            await consumer.stop()


async def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = Settings.from_env()
    serve_metrics(settings)
    await run(settings, Explainer(Registry(settings.model_dir)), stop_on_signal())


if __name__ == "__main__":
    asyncio.run(main())
