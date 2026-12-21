"""The single definition of every online feature (PLAN.md §5, groups A-D)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from fraud_detection.common.schemas import AUTH_METHODS, CHANNELS, PartyInfo, PaymentEvent
from fraud_detection.features.state_backend import DAY, HOUR, EntityState, piastres

FEATURES = (
    # A. the payment itself
    "amount_log1p",
    "channel_id",
    "mcc_risk_tier",
    "auth_method_id",
    "balance_drain_ratio",
    "is_round_amount",
    "is_micro_amount",
    "hour_sin",
    "hour_cos",
    "is_weekend",
    # B. payer velocity and baseline
    "payer_txn_count_1m",
    "payer_txn_count_5m",
    "payer_txn_count_1h",
    "payer_txn_count_24h",
    "payer_amt_sum_5m",
    "payer_amt_sum_1h",
    "payer_amt_sum_24h",
    "payer_amt_vs_30d_ewma_ratio",
    "payer_amt_zscore_30d",
    "payer_time_since_last_txn_sec",
    "payer_inflow_last_30m_sum",
    "pass_through_ratio_30m",
    "payer_account_age_days",
    "payer_kyc_tier",
    # C. device, session and location
    "is_new_device_for_payer",
    "payer_device_tenure_hours",
    "device_distinct_accounts_24h",
    "ip_subnet_distinct_accounts_24h",
    "session_age_sec",
    "failed_auth_count_15m",
    "geo_distance_from_home_km",
    "travel_speed_kmh",
    "is_emulator",
    # D. payee
    "is_first_time_payee_for_payer",
    "payee_relationship_age_days",
    "payee_inflow_txn_count_1h",
    "payee_inflow_txn_count_24h",
    "payee_distinct_senders_1h",
    "payee_distinct_senders_24h",
    "payee_inflow_amt_sum_24h",
    "payee_account_age_days",
    "payee_cashout_ratio_24h",
)

NAN = math.nan
MICRO_AMOUNT_EGP = 30.0
MIN_LOG_STD = 0.25
UTC_OFFSET_MS = 2 * HOUR  # Cairo standard time
CHANNEL_ID = {c: float(i) for i, c in enumerate(CHANNELS)}
AUTH_ID = {a: float(i) for i, a in enumerate(AUTH_METHODS)}
# Prior risk by category: cash and transfers 3, resaleable or instantly delivered goods 2.
MCC_RISK = {"6011": 3.0, "4829": 3.0, "5732": 2.0, "5816": 2.0, "4814": 2.0}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 12742.0 * math.asin(math.sqrt(min(a, 1.0)))


@dataclass(frozen=True)
class ReferenceData:
    """Slow-changing facts: account and merchant profiles, and emulator devices."""

    accounts: Mapping[str, PartyInfo]
    merchants: Mapping[str, PartyInfo]
    emulators: frozenset[str]


class FeatureProcessor:
    def __init__(self, reference: ReferenceData) -> None:
        self._accounts = reference.accounts
        self._merchants = reference.merchants
        self._emulators = reference.emulators

    def extract(self, event: PaymentEvent, state: EntityState) -> list[float]:
        """Return the features in the order of `FEATURES`. NaN means unknown."""
        now, amount = event.event_ts_ms, event.amount
        payer = self._accounts.get(event.payer_account_id)
        payee = self._accounts.get(event.payee_id) or self._merchants.get(event.payee_id)

        local = now + UTC_OFFSET_MS
        angle = 2 * math.pi * (local % DAY) / DAY
        weekday = (local // DAY + 3) % 7  # Monday = 0

        ratio = zscore = NAN
        if state.payer_mean_amount is not None:
            ratio = amount / max(state.payer_mean_amount, 1.0)
            std = max(math.sqrt(state.payer_var_log), MIN_LOG_STD)
            zscore = (math.log1p(amount) - state.payer_mean_log) / std

        since_last = speed = NAN
        if state.payer_last_ts is not None:
            since_last = (now - state.payer_last_ts) / 1000
            km = haversine_km(state.payer_last_lat, state.payer_last_lon, event.lat, event.lon)
            # Under 20 km is location noise, not travel.
            speed = km / max(since_last / 3600, 1 / 60) if km > 20 else 0.0

        new_device = tenure = NAN
        if event.device_id is not None and state.payer_known_devices:
            new_device = float(state.device_first_ts is None)
            if state.device_first_ts is not None:
                tenure = (now - state.device_first_ts) / HOUR
        relationship = NAN
        if state.payee_first_ts is not None:
            relationship = (now - state.payee_first_ts) / DAY

        inflow = state.payer_inflow_30m
        return [
            math.log1p(amount),
            CHANNEL_ID[event.channel],
            MCC_RISK.get(event.mcc, 1.0),
            AUTH_ID[event.auth_method],
            amount / max(event.payer_balance_before, 1.0),
            float(piastres(amount) % 5000 == 0),
            float(amount < MICRO_AMOUNT_EGP),
            math.sin(angle),
            math.cos(angle),
            float(weekday in (4, 5)),  # Friday and Saturday
            float(state.payer_count_1m),
            float(state.payer_count_5m),
            float(state.payer_count_1h),
            float(state.payer_count_24h),
            state.payer_amount_5m / 100,
            state.payer_amount_1h / 100,
            state.payer_amount_24h / 100,
            ratio,
            zscore,
            since_last,
            inflow / 100,
            piastres(amount) / inflow if inflow else 0.0,
            (now - payer.created_at_ms) / DAY if payer else NAN,
            float(payer.kyc_tier) if payer else NAN,
            new_device,
            tenure,
            float(state.device_accounts_24h) if event.device_id is not None else NAN,
            float(state.subnet_accounts_24h) if event.ip_subnet_24 is not None else NAN,
            float(event.session_age_sec),
            float(event.failed_auth_count_15m),
            haversine_km(payer.home_lat, payer.home_lon, event.lat, event.lon) if payer else NAN,
            speed,
            float(event.device_id in self._emulators),
            float(state.payee_first_ts is None),
            relationship,
            float(state.payee_in_count_1h),
            float(state.payee_in_count_24h),
            float(state.payee_senders_1h),
            float(state.payee_senders_24h),
            state.payee_in_amount_24h / 100,
            (now - payee.created_at_ms) / DAY if payee else NAN,
            state.payee_cashout_24h / max(state.payee_in_amount_24h, 1),
        ]
