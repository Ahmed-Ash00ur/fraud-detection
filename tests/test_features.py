"""Features checked against values worked out by hand."""

import math

import msgspec
import pytest

from fraud_detection.common.schemas import PartyInfo, PaymentEvent
from fraud_detection.features.processor import FEATURES, FeatureProcessor, ReferenceData
from fraud_detection.features.state_backend import DAY, HOUR, MINUTE, InMemoryBackend

T0 = 1_762_300_800_000  # 2025-11-05 00:00 UTC, a Wednesday (02:00 in Cairo)

BASE = PaymentEvent(
    transaction_id=1,
    event_ts_ms=T0,
    channel="P2P_INSTANT",
    payer_account_id="A1",
    payee_id="A2",
    payee_type="ACCOUNT",
    amount=100.0,
    payer_balance_before=400.0,
    device_id="D1",
    ip_subnet_24="100.64.0.0/24",
    lat=30.0,
    lon=31.0,
    mcc="4829",
    auth_method="PIN",
    session_age_sec=60,
    failed_auth_count_15m=0,
)


class Bank:
    def __init__(self) -> None:
        accounts = {
            "A1": PartyInfo(T0 - 100 * DAY, kyc_tier=3, home_lat=30.0, home_lon=31.0),
            "A2": PartyInfo(T0 - 10 * DAY, kyc_tier=1),
            "A3": PartyInfo(T0 - 20 * DAY, kyc_tier=2),
        }
        self.processor = FeatureProcessor(ReferenceData(accounts, {}, frozenset({"EMU"})))
        self.backend = InMemoryBackend()

    def send(self, at: int = 0, **changes: object) -> dict[str, float]:
        event = msgspec.structs.replace(BASE, event_ts_ms=T0 + at, **changes)
        values = self.processor.extract(event, self.backend.read(event))
        self.backend.update(event)
        assert len(values) == len(FEATURES)
        return dict(zip(FEATURES, values, strict=True))


def test_first_payment_has_no_history() -> None:
    f = Bank().send()
    assert f["amount_log1p"] == pytest.approx(math.log(101))
    assert f["balance_drain_ratio"] == 0.25
    assert f["payer_txn_count_24h"] == 0
    assert f["is_first_time_payee_for_payer"] == 1
    assert f["payer_account_age_days"] == 100
    assert f["payee_account_age_days"] == 10
    assert f["geo_distance_from_home_km"] == 0
    assert f["is_weekend"] == 0
    assert math.isnan(f["payer_amt_zscore_30d"])
    assert math.isnan(f["is_new_device_for_payer"])  # no device was ever seen: unknown, not new


def test_the_payment_itself_is_not_counted() -> None:
    bank = Bank()
    bank.send()
    f = bank.send(at=30_000, amount=50.0)
    assert f["payer_txn_count_1m"] == 1
    assert f["payer_amt_sum_5m"] == 100
    assert f["payer_amt_vs_30d_ewma_ratio"] == pytest.approx(0.5)
    assert f["payer_time_since_last_txn_sec"] == 30


def test_window_includes_its_start_and_excludes_now() -> None:
    bank = Bank()
    bank.send()
    assert bank.send(at=MINUTE)["payer_txn_count_1m"] == 1
    assert bank.send(at=2 * MINUTE + 1)["payer_txn_count_1m"] == 0
    same_moment = bank.send(at=2 * MINUTE + 1)
    assert same_moment["payer_txn_count_24h"] == 2
    assert same_moment["payee_distinct_senders_24h"] == 0


def test_day_window_forgets_old_payments() -> None:
    bank = Bank()
    bank.send(amount=100.0)
    bank.send(at=HOUR, amount=30.0)
    f = bank.send(at=DAY + 1)
    assert f["payer_txn_count_24h"] == 1
    assert f["payer_amt_sum_24h"] == 30
    assert f["payee_inflow_amt_sum_24h"] == 30


def test_pass_through_of_received_money() -> None:
    bank = Bank()
    bank.send(amount=1000.0)
    f = bank.send(
        at=10 * MINUTE, payer_account_id="A2", payee_id="A3", amount=900.0, device_id="D2"
    )
    assert f["payer_inflow_last_30m_sum"] == 1000
    assert f["pass_through_ratio_30m"] == pytest.approx(0.9)


def test_collector_and_cash_out() -> None:
    bank = Bank()
    bank.send(amount=300.0)
    bank.send(at=1000, payer_account_id="A3", amount=100.0, device_id="D3")
    bank.send(
        at=2000,
        payer_account_id="A2",
        payee_id="M9",
        payee_type="CASH_OUT_AGENT",
        channel="WALLET_CASH_OUT",
        amount=200.0,
        device_id="D2",
    )
    f = bank.send(at=3000)
    assert f["payee_inflow_txn_count_1h"] == 2
    assert f["payee_distinct_senders_1h"] == 2
    assert f["payee_cashout_ratio_24h"] == pytest.approx(0.5)


def test_device_and_travel() -> None:
    bank = Bank()
    bank.send()
    f = bank.send(at=HOUR, device_id="EMU", lat=24.09, lon=32.9)
    assert f["is_new_device_for_payer"] == 1
    assert f["is_emulator"] == 1
    assert f["travel_speed_kmh"] == pytest.approx(f["geo_distance_from_home_km"], rel=1e-6)
    assert 650 < f["travel_speed_kmh"] < 720  # Cairo area to Aswan in one hour
    again = bank.send(at=3 * HOUR, device_id="EMU", payer_account_id="A3")
    assert again["device_distinct_accounts_24h"] == 1


def test_top_up_is_not_spending() -> None:
    bank = Bank()
    bank.send(channel="WALLET_CASH_IN", payee_id="M9", payee_type="CASH_OUT_AGENT", amount=5000.0)
    f = bank.send(at=1000)
    assert f["payer_txn_count_24h"] == 0
    assert math.isnan(f["payer_amt_vs_30d_ewma_ratio"])
