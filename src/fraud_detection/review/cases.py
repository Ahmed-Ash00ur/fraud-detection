"""Cases for analysts, read from PostgreSQL, and their verdicts, written to it."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Literal, Self

import psycopg
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field, model_validator

from fraud_detection.features.processor import UTC_OFFSET_MS
from fraud_detection.review.network import Network, around
from fraud_detection.review.reasons import in_words, key_facts

Typology = Literal["ATO", "APP_SCAM", "CARD_TESTING", "MULE_HOP"]
Side = Literal["payer", "payee", "device"]
Queue = Literal["waiting", "blocked", "decided"]
Db = psycopg.AsyncConnection[dict[str, Any]]
CAIRO = timedelta(milliseconds=UTC_OFFSET_MS)
MAX_CASES = 200


class Feedback(BaseModel):
    """A verdict. `replaces` is the label the analyst saw, or null if there was none."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    transaction_id: int = Field(ge=0, lt=2**63)
    is_fraud: bool
    typology: Typology | None = None
    freeze: list[Side] = Field(default=[], max_length=3)
    analyst: str = Field(min_length=1, max_length=60)
    note: str = Field(default="", max_length=1000)
    replaces: int | None = None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.is_fraud != (self.typology is not None):
            raise ValueError("a fraud needs a typology, an honest payment has none")
        if self.freeze and not self.is_fraud:
            raise ValueError("an honest payment freezes nothing")
        return self


class Label(BaseModel):
    label_id: int
    is_fraud: bool
    typology: Typology | None
    analyst: str
    note: str
    reported_at: datetime
    created_at: datetime


class Case(BaseModel):
    transaction_id: int
    event_ts: datetime
    channel: str
    payer_account_id: str
    payee_id: str
    payee_type: str
    amount: float
    decision: str
    frozen: Side | None
    fraud_probability: float
    review_value_egp: float
    is_fraud: bool | None  # the newest verdict


class Summary(BaseModel):
    now: datetime | None  # time of the newest payment
    waiting: int
    waiting_egp: float
    reviews_today: int
    budget: int
    decided: int
    fraud: int


class CaseList(BaseModel):
    summary: Summary
    cases: list[Case]


class Freeze(BaseModel):
    kind: Literal["account", "device"]
    entity_id: str
    live: bool  # scoring already blocks it


class Reason(BaseModel):
    text: str
    weight: float  # log-odds that this added to the score


class CaseDetail(Case):
    payer_balance_before: float
    device_id: str | None
    auth_method: str
    review_price_egp: float
    model_version: str
    reasons: list[Reason]
    facts: list[str]
    labels: list[Label]  # newest first
    freezes: list[Freeze]  # by this case, still in force
    network: Network


class UnknownPayment(Exception):
    """No decision about this payment is stored."""


class CannotFreeze(Exception):
    """The payment has no such party, or it is not one that may be frozen."""


class AlreadyDecided(Exception):
    """Somebody gave another verdict first."""

    def __init__(self, label: Label | None) -> None:
        super().__init__(f"already decided by {label.analyst}" if label else "nothing to replace")
        self.label = label


def likely_typology(channel: str) -> Typology:
    """The first guess on the screen. A scam victim sends a transfer; a mule withdraws the money."""
    if channel.startswith("CARD"):
        return "CARD_TESTING"
    return "MULE_HOP" if channel == "WALLET_CASH_OUT" else "APP_SCAM"


def suggested_freeze(typology: Typology, payee_type: str, device_id: str | None) -> list[Side]:
    """Never the victim: whoever was tricked into paying, or whose account or card was stolen."""
    sides: dict[Typology, tuple[Side, ...]] = {
        "APP_SCAM": ("payee",),
        "ATO": ("payee", "device"),
        "MULE_HOP": ("payer", "payee"),
        "CARD_TESTING": ("device",),
    }
    possible = {"payer": True, "payee": payee_type == "ACCOUNT", "device": device_id is not None}
    return [side for side in sides[typology] if possible[side]]


CASE = """
SELECT d.transaction_id, event_ts, channel, payer_account_id, payee_id, payee_type, amount,
       decision, frozen, fraud_probability, review_value_egp, l.is_fraud
FROM decisions d LEFT JOIN current_labels l USING (transaction_id)"""
QUEUES: dict[Queue, str] = {
    "waiting": f"{CASE} WHERE decision = 'REVIEW' AND l.label_id IS NULL "
    "ORDER BY review_value_egp DESC, d.transaction_id LIMIT %s",
    "blocked": f"{CASE} WHERE decision = 'BLOCK' AND l.label_id IS NULL "
    "ORDER BY event_ts DESC, d.transaction_id LIMIT %s",
    "decided": f"{CASE} WHERE l.label_id IS NOT NULL ORDER BY l.label_id DESC LIMIT %s",
}
NOW = "SELECT event_ts FROM decisions ORDER BY event_ts DESC LIMIT 1"
WAITING = """
SELECT count(*) AS waiting, coalesce(sum(review_value_egp), 0) AS waiting_egp
FROM decisions d LEFT JOIN current_labels l USING (transaction_id)
WHERE decision = 'REVIEW' AND l.label_id IS NULL"""
TODAY = "SELECT count(*) AS n FROM decisions WHERE decision = 'REVIEW' AND event_ts >= %s"
DECIDED = """
SELECT count(*) AS decided, count(*) FILTER (WHERE is_fraud) AS fraud FROM current_labels"""
LABELS = "SELECT * FROM fraud_labels WHERE transaction_id = %s ORDER BY label_id DESC"
FREEZES = """
SELECT kind, entity_id, live_at IS NOT NULL AS live FROM freezes
WHERE label_id = %s AND released_at IS NULL ORDER BY kind, entity_id"""
INSERT = """
INSERT INTO fraud_labels (transaction_id, replaces, is_fraud, typology, analyst, note, reported_at)
VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING *"""
RELEASE = """
UPDATE freezes SET released_at = now() WHERE released_at IS NULL
  AND label_id IN (SELECT label_id FROM fraud_labels WHERE transaction_id = %s)"""
FREEZE = "INSERT INTO freezes (label_id, kind, entity_id) VALUES (%s, %s, %s)"


async def connect(url: str) -> Db:
    return await psycopg.AsyncConnection.connect(url, row_factory=dict_row, connect_timeout=5)


async def _all(db: Db, query: str, *params: object) -> list[dict[str, Any]]:
    return await (await db.execute(query.encode(), params)).fetchall()


async def _one(db: Db, query: str, *params: object) -> dict[str, Any] | None:
    return await (await db.execute(query.encode(), params)).fetchone()


async def newest_payment(db: Db) -> datetime | None:
    row = await _one(db, NOW)
    return row["event_ts"] if row else None


async def list_cases(db: Db, queue: Queue, budget: int) -> CaseList:
    now = await newest_payment(db)
    reviews = 0
    if now is not None:
        midnight = (now + CAIRO).replace(hour=0, minute=0, second=0, microsecond=0) - CAIRO
        today = await _one(db, TODAY, midnight)
        reviews = today["n"] if today else 0
    counts = (await _one(db, WAITING) or {}) | (await _one(db, DECIDED) or {})
    return CaseList(
        summary=Summary(now=now, reviews_today=reviews, budget=budget, **counts),
        cases=[Case(**row) for row in await _all(db, QUEUES[queue], MAX_CASES)],
    )


async def load_case(db: Db, transaction_id: int) -> CaseDetail:
    row = await _one(db, "SELECT * FROM decisions WHERE transaction_id = %s", transaction_id)
    if row is None:
        raise UnknownPayment(transaction_id)
    labels = [Label(**r) for r in await _all(db, LABELS, transaction_id)]
    freezes = await _all(db, FREEZES, labels[0].label_id) if labels else []
    network = await around(db, row)
    time = f"{row['event_ts'] + CAIRO:%H:%M}"
    reasons = in_words(row.pop("reasons") or [], time)
    features = row.pop("features")
    return CaseDetail(
        **row,
        is_fraud=labels[0].is_fraud if labels else None,
        reasons=[Reason(text=text, weight=weight) for text, weight in reasons],
        facts=key_facts(features, time) if features else [],
        labels=labels,
        freezes=[Freeze(**f) for f in freezes],
        network=network,
    )


def entities(feedback: Feedback, payment: dict[str, Any]) -> list[tuple[str, str]]:
    """The accounts and devices to freeze."""
    found = []
    for side in dict.fromkeys(feedback.freeze):
        if side == "payee" and payment["payee_type"] != "ACCOUNT":
            raise CannotFreeze("a merchant or agent cannot be frozen from a case")
        if side == "device" and payment["device_id"] is None:
            raise CannotFreeze("this payment has no known device")
        kind = "device" if side == "device" else "account"
        column = {"payer": "payer_account_id", "payee": "payee_id", "device": "device_id"}[side]
        found.append((kind, payment[column]))
    return sorted(set(found))


async def record(db: Db, feedback: Feedback) -> Label:
    """Save a verdict and its freezes together. Sending the same one twice changes nothing."""
    async with db.transaction():
        # The row lock makes analysts who answer the same case wait for each other.
        payment = await _one(
            db,
            "SELECT * FROM decisions WHERE transaction_id = %s FOR UPDATE",
            feedback.transaction_id,
        )
        if payment is None:
            raise UnknownPayment(feedback.transaction_id)
        wanted = entities(feedback, payment)
        rows = await _all(db, LABELS, feedback.transaction_id)
        if rows and await _is_repeat(db, rows[0], feedback, wanted):
            return Label(**rows[0])
        if (rows[0]["label_id"] if rows else None) != feedback.replaces:
            raise AlreadyDecided(Label(**rows[0]) if rows else None)
        now = await newest_payment(db)
        assert now is not None  # this payment is stored
        row = await _one(
            db, INSERT, feedback.transaction_id, feedback.replaces, feedback.is_fraud,
            feedback.typology, feedback.analyst, feedback.note, now,
        )  # fmt: skip
        assert row is not None
        await db.execute(RELEASE.encode(), (feedback.transaction_id,))
        for kind, entity in wanted:
            await db.execute(FREEZE.encode(), (row["label_id"], kind, entity))
        return Label(**row)


async def _is_repeat(
    db: Db, newest: dict[str, Any], feedback: Feedback, wanted: list[tuple[str, str]]
) -> bool:
    fields = ("replaces", "is_fraud", "typology", "analyst", "note")
    if any(newest[name] != getattr(feedback, name) for name in fields):
        return False
    frozen = await _all(db, FREEZES, newest["label_id"])
    return sorted((f["kind"], f["entity_id"]) for f in frozen) == wanted
