"""Model 0: a hand-written points system of the kind banks run before they adopt ML.

Points come from domain knowledge and are never fitted to the simulated data.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import polars.selectors as cs
from numpy.typing import NDArray

from fraud_detection.common.schemas import CARD_ECOM, CHANNELS, WALLET_CASH_OUT

_c = pl.col
_AMOUNT = _c("amount")
_CASH_OUT = _c("channel_id") == CHANNELS.index(WALLET_CASH_OUT)
_ECOM = _c("channel_id") == CHANNELS.index(CARD_ECOM)
_NEW_DEVICE = _c("is_new_device_for_payer") == 1
_FIRST_PAYEE = _c("is_first_time_payee_for_payer") == 1

RULES: tuple[tuple[str, int, pl.Expr], ...] = (
    ("new device sends a large first payment", 40, _NEW_DEVICE & _FIRST_PAYEE & (_AMOUNT > 2000)),
    ("failed logins on a new device", 35, _NEW_DEVICE & (_c("failed_auth_count_15m") >= 2)),
    ("many failed logins", 25, _c("failed_auth_count_15m") >= 3),
    ("burst of small online payments", 35,
     _ECOM & (_c("is_micro_amount") == 1) & (_c("payer_txn_count_5m") >= 3)),
    ("very fast payments", 20, _c("payer_txn_count_5m") >= 5),
    ("large transfer drains the balance to a new payee", 30,
     _FIRST_PAYEE & (_AMOUNT > 5000) & (_c("balance_drain_ratio") > 0.5)),
    ("money leaves within 30 minutes of arriving", 35,
     (_c("payer_inflow_last_30m_sum") > 1000) & _c("pass_through_ratio_30m").is_between(0.3, 1.1)),
    ("impossible travel", 25, _c("travel_speed_kmh") > 900),
    ("emulator", 30, _c("is_emulator") == 1),
    ("device used by several accounts", 25, _c("device_distinct_accounts_24h") >= 3),
    ("young payee collects from many senders", 30,
     (_c("payee_distinct_senders_24h") >= 4) & (_c("payee_account_age_days") < 60)),
    ("young account withdraws a large sum", 25,
     _CASH_OUT & (_c("payer_account_age_days") < 45) & (_AMOUNT > 2000)),
)  # fmt: skip


def rule_scores(features: pl.DataFrame) -> NDArray[np.float64]:
    """Total points, with the amount as a tie-breaker worth less than one point."""
    points = pl.sum_horizontal(
        pl.when(condition).then(weight).otherwise(0) for _, weight, condition in RULES
    )
    tie_break = (_AMOUNT + 1).log() / 20
    # Polars orders NaN above every number, so unknown values must be null to not trigger rules.
    known = features.with_columns(cs.float().fill_nan(None))
    return known.select((points + tie_break).alias("score"))["score"].to_numpy()
