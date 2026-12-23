"""Feature matrices with labels as they were known on a given day."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import msgspec
import numpy as np
import polars as pl
from numpy.typing import NDArray

from fraud_detection.features.processor import FEATURES

DAY_MS = 86_400_000
MATURITY_DAYS = 7  # PLAN.md §0.4: most reports of a fraud arrive within a week


class Window(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    first_day: int
    last_day: int
    labels_as_of_day: int


@dataclass(frozen=True)
class Slice:
    x: NDArray[np.float32]
    y: NDArray[np.int8]
    ids: NDArray[np.int64]


def day_start_ms(start_ms: int, day: int) -> int:
    return start_ms + (day - 1) * DAY_MS


def load_start_ms(raw: Path) -> int:
    return int(json.loads((raw / "manifest.json").read_text())["start_ms"])


def day_filter(start_ms: int, first_day: int, last_day: int) -> pl.Expr:
    ts = pl.col("event_ts_ms")
    return (ts >= day_start_ms(start_ms, first_day)) & (ts < day_start_ms(start_ms, last_day + 1))


def known_fraud_ids(labels: pl.DataFrame, as_of_ms: int) -> pl.Series:
    """Transactions reported as fraud strictly before `as_of_ms`."""
    return labels.filter(pl.col("is_fraud") & (pl.col("reported_at_ms") < as_of_ms))[
        "transaction_id"
    ]


def build_slice(
    features: pl.DataFrame,
    labels: pl.DataFrame,
    start_ms: int,
    window: Window,
    columns: tuple[str, ...] = FEATURES,
) -> Slice:
    """Everything not reported by the cut-off is a negative, as it would be in production."""
    if window.labels_as_of_day < window.last_day:
        raise ValueError("labels must not be read before the window closes")
    part = features.filter(day_filter(start_ms, window.first_day, window.last_day))
    known = known_fraud_ids(labels, day_start_ms(start_ms, window.labels_as_of_day + 1))
    ids = part["transaction_id"]
    return Slice(
        x=part.select(columns).to_numpy(),
        y=ids.is_in(known.implode()).to_numpy().astype(np.int8),
        ids=ids.to_numpy(),
    )
