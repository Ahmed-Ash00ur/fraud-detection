"""The IEEE-CIS card payments, with features that only look at strictly earlier payments.

The dataset gives neither card numbers nor the time a fraud was reported. A card is approximated by
its six card fields, its billing region and the day its history starts (payment day minus D1).
A fraud counts as reported `REPORT_DELAY` after the payment, which is our assumption.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

DAY = 86_400
MONTH = 30 * DAY
REPORT_DELAY = 7 * DAY
UNIT = 1000
SPAN = 1 << 32  # larger than any time in seconds in the data

CARD = [f"card{i}" for i in range(1, 7)]
DEVICE = ["DeviceInfo", "id_30", "id_31", "id_33"]
TEXT = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", "DeviceType",
        *(f"M{i}" for i in range(1, 10)),
        *(f"id_{i}" for i in (12, 15, 16, 23, 27, 28, 29, 30, 31, 34, 35, 36, 37, 38))]  # fmt: skip
NUMBERS = ["TransactionAmt", "card1", "card2", "card3", "card5", "addr1", "addr2", "dist1", "dist2",
           *(f"C{i}" for i in range(1, 15)), *(f"D{i}" for i in range(1, 16)),
           *(f"id_{i:02}" for i in range(1, 12)),
           *(f"id_{i}" for i in (13, 14, 17, 18, 19, 20, 21, 22, 24, 25, 26, 32))]  # fmt: skip
UNDOCUMENTED = [f"V{i}" for i in range(1, 340)]


@dataclass
class Payments:
    ts: Ints  # seconds, in time order
    day: Ints  # 1 to 182
    y: Ints
    amount: Floats
    units: Ints  # the amount in thousandths, for exact totals
    fields: pl.DataFrame  # TEXT as codes, then NUMBERS
    vesta: NDArray[np.float32]  # the V columns
    card: Ints
    device: Ints  # -1 when unknown
    address: Ints
    email: Ints


def load(directory: Path) -> Payments:
    options = {"infer_schema_length": None}
    tx = pl.read_csv(directory / "train_transaction.csv", **options)  # type: ignore[arg-type]
    identity = pl.read_csv(directory / "train_identity.csv", **options)  # type: ignore[arg-type]
    frame = tx.join(identity, on="TransactionID", how="left", maintain_order="left")
    if not frame["TransactionDT"].is_sorted():
        raise ValueError("payments must be in time order")
    return prepare(frame)


def codes(frame: pl.DataFrame, columns: list[str], required: str) -> Ints:
    """Number the distinct combinations; -1 where `required` is missing."""
    known = frame[required].is_not_null().to_numpy()
    number = frame.select(pl.struct(columns).rank("dense")).to_series().to_numpy()
    return np.where(known, number.astype(np.int64), -1)


def prepare(frame: pl.DataFrame) -> Payments:
    frame = frame.with_columns(day=pl.col("TransactionDT") // DAY)
    frame = frame.with_columns(start=pl.col("day") - pl.col("D1"))
    amount = frame["TransactionAmt"].to_numpy().astype(np.float64)
    text = [pl.col(c).rank("dense").cast(pl.Float32) for c in TEXT]
    return Payments(
        ts=frame["TransactionDT"].to_numpy().astype(np.int64),
        day=frame["day"].to_numpy().astype(np.int64),
        y=frame["isFraud"].to_numpy().astype(np.int64),
        amount=amount,
        units=np.round(amount * UNIT).astype(np.int64),
        fields=frame.select(*text, *(pl.col(c).cast(pl.Float32) for c in NUMBERS)),
        vesta=frame.select(pl.col(UNDOCUMENTED).cast(pl.Float32)).to_numpy(),
        card=codes(frame, [*CARD, "addr1", "start"], "card1"),
        device=codes(frame, DEVICE, "DeviceInfo"),
        address=codes(frame, ["addr1", "addr2"], "addr1"),
        email=codes(frame, ["P_emaildomain"], "P_emaildomain"),
    )


class History:
    """Events of many owners, for fast totals over a time window before a given moment.

    Values are whole numbers, so that totals are exact and later events cannot shift even the last
    digit of an earlier total.
    """

    def __init__(self, owner: Ints, ts: Ints, value: Ints) -> None:
        keep = owner >= 0
        order = np.lexsort((ts[keep], owner[keep]))
        self.key = owner[keep][order] * SPAN + ts[keep][order]
        self.value = value[keep][order]
        self.sum = np.append(0, np.cumsum(self.value))

    def _before(self, owner: Ints, t: Ints) -> Ints:
        return np.searchsorted(self.key, owner * SPAN + np.maximum(t, 0), side="left")

    def totals(self, owner: Ints, t: Ints, window: int = SPAN) -> tuple[Floats, Floats]:
        """Count and sum of the owner's events in [t - window, t); NaN without an owner."""
        high, low = self._before(owner, t), self._before(owner, t - window)
        count, total = high - low, self.sum[high] - self.sum[low]
        return np.where(owner >= 0, count, np.nan), np.where(owner >= 0, total, np.nan)

    def last(self, owner: Ints, t: Ints, k: int = 1) -> tuple[Ints, Floats]:
        """Time and value of the owner's k-th latest event before t; -1 and NaN when none."""
        at = self._before(owner, t) - k
        valid = (owner >= 0) & (at >= self._before(owner, np.zeros_like(t)))
        at = np.where(valid, at, 0)
        if not len(self.key):
            return np.full(len(t), -1), np.full(len(t), np.nan)
        return np.where(valid, self.key[at] % SPAN, -1), np.where(valid, self.value[at], np.nan)


def pairs(a: Ints, b: Ints) -> Ints:
    """One number per distinct (a, b); -1 when either is missing."""
    known = (a >= 0) & (b >= 0)
    return np.where(known, a * (int(b.max(initial=0)) + 1) + b, -1)


def first_time(owner: Ints) -> NDArray[np.bool_]:
    """The first row of every owner. Rows are in time order."""
    first = np.zeros(len(owner), dtype=bool)
    first[np.unique(owner, return_index=True)[1]] = True
    return first & (owner >= 0)


def share(part: Floats, whole: Floats) -> Floats:
    return part / np.maximum(whole, 1)


def card_history(p: Payments) -> dict[str, Floats]:
    seen = History(p.card, p.ts, p.units)
    squares = History(p.card, p.ts, p.units**2)
    out: dict[str, Floats] = {
        "hour": (p.ts // 3600 % 24).astype(np.float64),
        "weekday": (p.day % 7).astype(np.float64),
        "cents": np.round(p.amount % 1, 3),
    }
    for name, window in (("1h", 3600), ("1d", DAY), ("7d", 7 * DAY), ("30d", MONTH)):
        count, total = seen.totals(p.card, p.ts, window)
        out[f"card_count_{name}"], out[f"card_sum_{name}"] = count, total / UNIT
    count, total = seen.totals(p.card, p.ts)
    mean = np.where(count > 0, share(total, count) / UNIT, np.nan)
    variance = share(squares.totals(p.card, p.ts)[1], count) / UNIT**2 - mean**2
    spread = np.sqrt(np.maximum(variance, 0))
    when, before = seen.last(p.card, p.ts)
    return {
        **out,
        "card_count": count,
        "card_mean_amount": mean,
        "amount_vs_card_mean": p.amount / mean,
        "amount_z_for_card": (p.amount - mean) / (spread + 1),
        "seconds_since_last": np.where(when >= 0, p.ts - when, np.nan),
        "amount_vs_last": p.units / before,
    }


def report_history(p: Payments) -> dict[str, Floats]:
    """Earlier frauds on the same card, device, e-mail domain and address, once reported."""
    out = {}
    matured = p.ts + REPORT_DELAY
    for name in ("card", "device", "email", "address"):
        owner: Ints = getattr(p, name)
        count, reports = History(owner, matured, p.y).totals(owner, p.ts)
        out[f"{name}_reports"], out[f"{name}_report_rate"] = reports, share(reports, count)
    return out


def link_features(p: Payments) -> dict[str, Floats]:
    """The graph of cards joined by shared devices and addresses."""
    out: dict[str, Floats] = {}
    matured = p.ts + REPORT_DELAY
    for name in ("device", "address"):
        hub: Ints = getattr(p, name)
        link = pairs(hub, p.card)
        new = first_time(link)
        ones = np.ones(int(new.sum()), dtype=np.int64)
        cards = History(hub[new], p.ts[new], ones)  # cards joining each hub
        hubs = History(p.card[new], p.ts[new], ones)  # hubs used by each card
        out[f"{name}_cards"], _ = cards.totals(hub, p.ts)
        out[f"{name}_new_cards_7d"], _ = cards.totals(hub, p.ts, 7 * DAY)
        out[f"{name}_new_cards_1d"], _ = cards.totals(hub, p.ts, DAY)
        out[f"card_{name}s"], _ = hubs.totals(p.card, p.ts)
        out[f"card_new_to_{name}"] = np.where(hub >= 0, new, np.nan)

        # Fraud on *other* cards at this hub: a card's own past is already in the report features.
        amounts = History(hub, p.ts, p.units)
        count, total = amounts.totals(hub, p.ts, MONTH)
        out[f"{name}_count_30d"] = count
        out[f"amount_vs_{name}_mean"] = p.units / np.where(count > 0, share(total, count), np.nan)
        for label, window in (("", SPAN), ("_30d", MONTH)):
            all_seen, all_bad = History(hub, matured, p.y).totals(hub, p.ts, window)
            own_seen, own_bad = History(link, matured, p.y).totals(link, p.ts, window)
            out[f"{name}_other_card_reports{label}"] = all_bad - own_bad
            out[f"{name}_other_card_rate{label}"] = share(all_bad - own_bad, all_seen - own_seen)

        # Two steps: hubs this card used before, and the frauds reported there on any card.
        position = np.flatnonzero(new)
        visited = History(p.card[new], p.ts[new], position)
        everywhere = History(hub, matured, p.y)
        worst = np.full(len(p.ts), np.nan)
        for k in range(1, 6):
            row = visited.last(p.card, p.ts, k)[1]
            has = ~np.isnan(row)
            place = np.where(has, hub[np.where(has, row, 0).astype(np.int64)], -1)
            seen, bad = everywhere.totals(place, p.ts)
            worst = np.fmax(worst, share(bad, seen))
        out[f"card_worst_past_{name}_rate"] = worst
    return out
