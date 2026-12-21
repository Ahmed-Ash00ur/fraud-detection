"""Check the simulated data against the realism criteria of PLAN.md §0.13.

The criteria ask one question: does honest behaviour overlap with fraud as much as it should? They
never look at a model's score. `python -m fraud_detection.simulator.realism` exits with 1 if any
criterion fails.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from fraud_detection.common.schemas import (
    CARD_ECOM,
    P2P_INSTANT,
    SCENARIOS,
    WALLET_CASH_IN,
    WALLET_CASH_OUT,
)
from fraud_detection.features.processor import FEATURES
from fraud_detection.models.dataset import DAY_MS, day_filter, load_start_ms

FIRST_DAY, LAST_DAY = 15, 74  # after the warm-up, before the drift
LEGIT_SAMPLE = 200_000
MULE = pl.col("fraud_scenario") == "MULE_HOP"
LEGIT = ~pl.col("is_fraud_truth")


class Check(NamedTuple):
    name: str
    value: float
    low: float
    high: float
    detail: str

    @property
    def ok(self) -> bool:
        return self.low <= self.value <= self.high


def _count(frame: pl.DataFrame, condition: pl.Expr) -> int:
    return int(frame.select(condition.sum()).item())


def _ratio(name: str, legit: int, fraud: int, at_least: float) -> Check:
    return Check(
        name, legit / max(fraud, 1), at_least, np.inf, f"{legit:,} honest, {fraud:,} fraud"
    )


def _strongest_feature(frame: pl.DataFrame, scenario: str) -> Check:
    """The best AUC any single feature reaches against honest payments on the same channels."""
    fraud = frame.filter(pl.col("fraud_scenario") == scenario)
    legit = frame.filter(LEGIT & pl.col("channel").is_in(fraud["channel"].unique().implode()))
    legit = legit.sample(min(LEGIT_SAMPLE, len(legit)), seed=0)
    y = np.repeat([1, 0], [len(fraud), len(legit)])
    best, which = 0.5, "none"
    for name in FEATURES:
        if name in ("channel_id", "auth_method_id"):
            continue
        x = np.nan_to_num(np.concatenate([fraud[name].to_numpy(), legit[name].to_numpy()]), nan=-1)
        auc = float(roc_auc_score(y, x))
        if max(auc, 1 - auc) > best:
            best, which = max(auc, 1 - auc), name
    return Check(f"strongest single feature, {scenario}", best, 0.5, 0.95, which)


def measure(raw: Path, processed: Path) -> list[Check]:
    start = load_start_ms(raw)
    tx = pl.read_parquet(raw / "transactions.parquet")
    truth = pl.read_parquet(raw / "ground_truth_eval.parquet")
    features = pl.read_parquet(
        processed / "features.parquet", columns=["transaction_id", *FEATURES]
    )
    everything = tx.join(truth, on="transaction_id", maintain_order="left")
    everything = everything.with_columns(((pl.col("event_ts_ms") - start) // DAY_MS).alias("day"))
    frame = everything.filter(day_filter(start, FIRST_DAY, LAST_DAY)).join(
        features, on="transaction_id"
    )
    sent = frame.filter(pl.col("channel").is_in([P2P_INSTANT, WALLET_CASH_OUT]))

    busy = (
        sent.group_by("payer_account_id", "day")
        .agg(
            MULE.any().alias("mule"),
            pl.len(),
            pl.col("amount").sum(),
            pl.col("is_first_time_payee_for_payer").sum().alias("new_payees"),
        )
        .filter((pl.col("amount") >= 20_000) & (pl.col("len") >= 2) & (pl.col("new_payees") >= 1))
    )
    fan_in = (
        frame.filter(pl.col("payee_type") == "ACCOUNT")
        .group_by("payee_id", "day")
        .agg(
            pl.col("is_fraud_truth").any().alias("mule"),
            pl.col("payer_account_id").n_unique().alias("senders"),
            pl.col("amount").sum(),
        )
        .filter((pl.col("senders") >= 3) & (pl.col("amount") >= 5_000))
    )
    passing = (pl.col("payer_inflow_last_30m_sum") >= 500) & pl.col(
        "pass_through_ratio_30m"
    ).is_between(0.7, 1.05)
    young = (pl.col("payer_account_age_days") < 90) & (pl.col("amount") >= 1_000)
    burst = (
        (pl.col("channel") == CARD_ECOM)
        & (pl.col("payer_txn_count_5m") >= 2)
        & (pl.col("payer_device_tenure_hours") < 1)
    )
    testing = pl.col("fraud_scenario") == "CARD_TESTING"

    senders = (
        sent.group_by("payer_account_id")
        .agg(MULE.any().alias("mule"), pl.col("amount").sum())
        .filter(pl.col("mule") | (pl.col("amount") >= 5_000))
        .join(
            pl.read_parquet(raw / "accounts.parquet"),
            left_on="payer_account_id",
            right_on="account_id",
        )
    )

    def attribute(column: str) -> float:
        auc = float(roc_auc_score(senders["mule"].to_numpy(), senders[column].to_numpy()))
        return max(auc, 1 - auc)

    spending = everything.filter(LEGIT & (pl.col("channel") != WALLET_CASH_IN))
    first, last = (
        float(spending.filter(pl.col("day") // 30 == m)["payer_balance_before"].median())  # type: ignore[arg-type]
        for m in (0, 2)
    )
    opened = pl.read_parquet(raw / "accounts.parquet", columns=["account_id", "created_at_ms"])
    unopened = sum(
        _count(
            tx.join(opened, left_on=side, right_on="account_id"),
            pl.col("event_ts_ms") <= pl.col("created_at_ms"),
        )
        for side in ("payer_account_id", "payee_id")
    )
    fraud_share = 100 * _count(truth, pl.col("is_fraud_truth")) / len(truth)
    is_mule = pl.col("mule")
    return [
        _ratio("busy sender days", _count(busy, ~is_mule), _count(busy, is_mule), 10),
        _ratio(
            "money passed on within 30 min",
            _count(sent, passing & LEGIT),
            _count(sent, passing & MULE),
            5,
        ),
        _ratio("days with 3+ senders", _count(fan_in, ~is_mule), _count(fan_in, is_mule), 10),
        _ratio(
            "large payments from young accounts",
            _count(sent, young & LEGIT),
            _count(sent, young & MULE),
            5,
        ),
        _ratio(
            "purchase bursts on a new device",
            _count(frame, burst & LEGIT),
            _count(frame, burst & testing),
            2,
        ),
        Check("account age separates mules (AUC)", attribute("created_at_ms"), 0.5, 0.70, ""),
        Check("KYC tier separates mules (AUC)", attribute("kyc_tier"), 0.5, 0.70, ""),
        *(_strongest_feature(frame, s) for s in SCENARIOS),
        Check("payments, millions", len(tx) / 1e6, 1.5, 2.5, ""),
        Check("fraud share of payments, %", fraud_share, 0.3, 1.0, ""),
        Check("balance growth, month 3 / month 1", last / first, 0.67, 1.5, f"{first:.0f} EGP"),
        Check(
            "payments from or to unopened accounts",
            unopened,
            0,
            0,
            "",
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    checks = measure(args.raw, args.processed)
    for c in checks:
        limit = f">= {c.low:g}" if c.high == np.inf else f"{c.low:g} to {c.high:g}"
        print(f"{'ok  ' if c.ok else 'FAIL'} {c.name:44} {c.value:9.3f}  ({limit})  {c.detail}")
    sys.exit(0 if all(c.ok for c in checks) else 1)


if __name__ == "__main__":
    main()
