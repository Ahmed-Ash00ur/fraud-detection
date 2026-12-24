"""Model features in words. Each sentence states a fact; how much it weighs is shown beside it."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

from fraud_detection.features.processor import AUTH_ID, CHANNEL_ID, FEATURES

CHANNEL_NAMES = {
    "P2P_INSTANT": "instant transfer",
    "WALLET_CASH_IN": "cash deposit",
    "WALLET_CASH_OUT": "cash withdrawal",
    "CARD_ECOM": "online card payment",
    "CARD_POS": "card payment in a shop",
}
AUTH_NAMES = {
    "BIOMETRIC": "confirmed with a fingerprint or face",
    "PIN": "confirmed with a PIN",
    "OTP_SMS": "confirmed with a code sent by SMS",
    "CARD_CVV": "confirmed with only the card's security code",
    "NONE": "not confirmed by the payer in any way",
}
CHANNEL_BY_ID = {i: CHANNEL_NAMES[name] for name, i in CHANNEL_ID.items()}
AUTH_BY_ID = {i: AUTH_NAMES[name] for name, i in AUTH_ID.items()}
RISK_TIERS = {
    1.0: "an ordinary kind of purchase",
    2.0: "goods that are easy to resell",
    3.0: "cash or a transfer to a person",
}
ID_CHECKS = {1.0: "only a basic ID check", 2.0: "a full ID check", 3.0: "a verified salary"}
NEW_PAYEE = "The payer has never paid this payee before"
NEW_DEVICE = "The payer has no earlier payment from this device"
TIME_OF_DAY = "It was made at {time}"

# A few facts worth seeing in every case, whether or not they raised the score.
KEY_FACTS = (
    "payer_amt_vs_30d_ewma_ratio",
    "balance_drain_ratio",
    "payee_relationship_age_days",
    "payer_device_tenure_hours",
    "payer_account_age_days",
    "payee_account_age_days",
)


def egp(amount: float) -> str:
    return f"EGP {amount:,.0f}"


def count(n: float, thing: str) -> str:
    return f"{n:,.0f} {thing}{'' if n == 1 else 's'}"


def duration(seconds: float) -> str:
    for size, name in ((86_400, "day"), (3600, "hour"), (60, "minute")):
        if seconds >= size:
            return count(math.floor(seconds / size), name)
    return count(math.floor(seconds), "second")


def _unusual(z: float) -> str:
    if abs(z) < 2:
        return "The amount is within the payer's normal range"
    return f"The amount is unusually {'large' if z > 0 else 'small'} for this payer"


def _travel(kmh: float) -> str:
    if kmh == 0:
        return "The payer's previous payment was made nearby"
    return f"Getting here from the payer's previous payment takes {kmh:,.0f} km/h"


PHRASES: dict[str, Callable[[float], str]] = {
    "amount_log1p": lambda v: f"The amount is {egp(math.expm1(v))}",
    "channel_id": lambda v: f"The kind of payment: {CHANNEL_BY_ID[v]}",
    "mcc_risk_tier": lambda v: f"The money goes to {RISK_TIERS[v]}",
    "auth_method_id": lambda v: f"The payment was {AUTH_BY_ID[v]}",
    "balance_drain_ratio": lambda v: f"It takes {min(v, 1):.0%} of the payer's balance",
    "is_round_amount": lambda v: f"The amount is {'' if v else 'not '}a round number",
    "is_micro_amount": lambda v: f"The amount is {'below' if v else 'not below'} EGP 30",
    "hour_sin": lambda _: TIME_OF_DAY,
    "hour_cos": lambda _: TIME_OF_DAY,
    "is_weekend": lambda v: f"It was made {'at the weekend' if v else 'on a working day'}",
    "payer_txn_count_1m": lambda v: f"The payer made {count(v, 'payment')} in the minute before",
    "payer_txn_count_5m": lambda v: f"The payer made {count(v, 'payment')} in the 5 minutes before",
    "payer_txn_count_1h": lambda v: f"The payer made {count(v, 'payment')} in the hour before",
    "payer_txn_count_24h": lambda v: f"The payer made {count(v, 'payment')} in the 24 hours before",
    "payer_amt_sum_5m": lambda v: f"The payer sent {egp(v)} in the 5 minutes before",
    "payer_amt_sum_1h": lambda v: f"The payer sent {egp(v)} in the hour before",
    "payer_amt_sum_24h": lambda v: f"The payer sent {egp(v)} in the 24 hours before",
    "payer_amt_vs_30d_ewma_ratio": lambda v: f"The amount is {v:,.1f} times the payer's average",
    "payer_amt_zscore_30d": _unusual,
    "payer_time_since_last_txn_sec": lambda v: (
        f"The payer's previous payment was {duration(v)} earlier"
    ),
    "payer_inflow_last_30m_sum": lambda v: f"The payer received {egp(v)} in the 30 minutes before",
    "pass_through_ratio_30m": lambda v: (
        f"It equals {v:.0%} of what the payer received in the 30 minutes before"
        if v
        else "The payer received nothing in the 30 minutes before"
    ),
    "payer_account_age_days": lambda v: f"The payer's account is {duration(v * 86_400)} old",
    "payer_kyc_tier": lambda v: f"The payer's account has {ID_CHECKS[v]}",
    "is_new_device_for_payer": lambda v: (
        NEW_DEVICE if v else "The payer has used this device before"
    ),
    "payer_device_tenure_hours": lambda v: (
        f"The payer first used this device {duration(v * 3600)} earlier"
    ),
    "device_distinct_accounts_24h": lambda v: (
        f"{count(v, 'account')} used this device in the 24 hours before"
    ),
    "ip_subnet_distinct_accounts_24h": lambda v: (
        f"{count(v, 'account')} used this network address range in the 24 hours before"
    ),
    "session_age_sec": lambda v: f"The app had been open for {duration(v)}",
    "failed_auth_count_15m": lambda v: f"{count(v, 'failed login')} in the 15 minutes before",
    "geo_distance_from_home_km": lambda v: f"It was made {v:,.0f} km from the payer's home",
    "travel_speed_kmh": _travel,
    "is_emulator": lambda v: (
        "The device is a simulated phone" if v else "The device is not a known simulated phone"
    ),
    "is_first_time_payee_for_payer": lambda v: (
        NEW_PAYEE if v else "The payer has paid this payee before"
    ),
    "payee_relationship_age_days": lambda v: (
        f"The payer first paid this payee {duration(v * 86_400)} earlier"
    ),
    "payee_inflow_txn_count_1h": lambda v: (
        f"The payee received {count(v, 'payment')} in the hour before"
    ),
    "payee_inflow_txn_count_24h": lambda v: (
        f"The payee received {count(v, 'payment')} in the 24 hours before"
    ),
    "payee_distinct_senders_1h": lambda v: (
        f"{count(v, 'account')} paid this payee in the hour before"
    ),
    "payee_distinct_senders_24h": lambda v: (
        f"{count(v, 'account')} paid this payee in the 24 hours before"
    ),
    "payee_inflow_amt_sum_24h": lambda v: f"The payee received {egp(v)} in the 24 hours before",
    "payee_account_age_days": lambda v: f"The payee's account is {duration(v * 86_400)} old",
    "payee_cashout_ratio_24h": lambda v: (
        f"The payee withdrew {v:.0%} of what it received in the 24 hours before"
    ),
}

UNKNOWN = {
    "payer_amt_vs_30d_ewma_ratio": "The payer has no earlier spending to compare with",
    "payer_amt_zscore_30d": "The payer has no earlier spending to compare with",
    "payer_time_since_last_txn_sec": "The payer has no earlier payment",
    "travel_speed_kmh": "The payer has no earlier payment",
    "is_new_device_for_payer": NEW_DEVICE,
    "payer_device_tenure_hours": NEW_DEVICE,
    "payee_relationship_age_days": NEW_PAYEE,
    "device_distinct_accounts_24h": "The device is not known",
    "ip_subnet_distinct_accounts_24h": "The network address is not known",
    "payer_account_age_days": "There is no profile of the payer",
    "payer_kyc_tier": "There is no profile of the payer",
    "geo_distance_from_home_km": "There is no profile of the payer",
    "payee_account_age_days": "There is no profile of the payee",
}
assert PHRASES.keys() == set(FEATURES)


def describe(feature: str, value: float | None, time: str) -> str:
    """`time` is the local time of the payment; the model sees it as two numbers."""
    if value is None:
        return UNKNOWN[feature]
    return PHRASES[feature](value).format(time=time)


def in_words(reasons: Sequence[Mapping[str, object]], time: str) -> list[tuple[str, float]]:
    """Sentences with their weight, heaviest first. Features that say the same are added up."""
    weights: dict[str, float] = {}
    for reason in reasons:
        value = reason["value"]
        assert value is None or isinstance(value, int | float)
        text = describe(str(reason["feature"]), value, time)
        weights[text] = weights.get(text, 0.0) + float(str(reason["log_odds"]))
    return sorted(weights.items(), key=lambda item: -item[1])


def key_facts(features: Mapping[str, float | None], time: str) -> list[str]:
    return [describe(name, features[name], time) for name in KEY_FACTS]
