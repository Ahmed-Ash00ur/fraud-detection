"""Schema of configs/simulator.yaml."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import msgspec

DAY_MS = 86_400_000
HOUR_MS = 3_600_000
MIN_MS = 60_000


class PopulationConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    accounts: int
    second_account_share: float
    merchants: int
    cash_agents: int
    opened_in_window_share: float
    income_median: float
    income_sigma: float


class LegitConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    mean_txns_per_day: float
    rate_sigma: float
    device_upgrade_per_month: float
    shared_device_share: float
    trip_share: float
    stranger_p2p_share: float
    big_stranger_share: float
    large_transfers_per_month: float
    forward_share: float
    other_browser_share: float
    fresh_browser_share: float
    repeat_purchase_share: float
    kiosk_share: float
    seller_share: float
    new_seller_share: float
    seller_turnover: float
    orders_per_day: float
    order_median: float
    fulfil_share: float
    restocks_per_month: float
    gamer_share: float
    cafe_share: float
    savings_groups: int
    rent_share: float


class FraudConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    ato_per_day: float
    app_scam_per_day: float
    card_testing_per_day: float
    rings: int
    ring_days_min: int
    ring_days_max: int
    collectors_min: int
    collectors_max: int
    collector_max_uses: int
    movers_min: int
    movers_max: int
    opened_mule_share: float
    opened_mule_age_days: float


class DelayConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    report_prob: float
    median_days: float
    sigma: float


class LabelsConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    ato: DelayConfig
    app_scam: DelayConfig
    card_testing: DelayConfig
    mule_hop: DelayConfig


class SimulatorConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    seed: int
    start_date: str
    utc_offset_hours: int
    days: int
    drift_day: int
    population: PopulationConfig
    legit: LegitConfig
    fraud: FraudConfig
    labels: LabelsConfig

    @property
    def start_ms(self) -> int:
        """UTC epoch ms of local midnight on day 1."""
        local = datetime.fromisoformat(self.start_date).replace(tzinfo=UTC)
        return int((local - timedelta(hours=self.utc_offset_hours)).timestamp() * 1000)

    @property
    def horizon_ms(self) -> int:
        return self.days * DAY_MS

    @property
    def drift_ms(self) -> int:
        """Offset from the start at which fraud tactics change (start of `drift_day`)."""
        return (self.drift_day - 1) * DAY_MS
