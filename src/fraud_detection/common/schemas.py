"""Payment event and reference-data types shared by the simulator, features and serving."""

from __future__ import annotations

import msgspec

P2P_INSTANT = "P2P_INSTANT"
WALLET_CASH_IN = "WALLET_CASH_IN"
WALLET_CASH_OUT = "WALLET_CASH_OUT"
CARD_ECOM = "CARD_ECOM"
CARD_POS = "CARD_POS"

# Order defines the integer codes used in model features. Append only.
CHANNELS = (P2P_INSTANT, WALLET_CASH_IN, WALLET_CASH_OUT, CARD_ECOM, CARD_POS)
AUTH_METHODS = ("BIOMETRIC", "PIN", "OTP_SMS", "CARD_CVV", "NONE")
PAYEE_TYPES = ("ACCOUNT", "MERCHANT", "CASH_OUT_AGENT")

SCENARIOS = ("ATO", "APP_SCAM", "CARD_TESTING", "MULE_HOP")


class PaymentEvent(msgspec.Struct, frozen=True):
    """One payment attempt. Holds nothing that is unknown at decision time."""

    transaction_id: int
    event_ts_ms: int  # UTC epoch milliseconds
    channel: str
    payer_account_id: str
    payee_id: str
    payee_type: str
    amount: float
    payer_balance_before: float
    device_id: str | None
    ip_subnet_24: str | None
    lat: float
    lon: float
    mcc: str
    auth_method: str
    session_age_sec: int
    failed_auth_count_15m: int


class PartyInfo(msgspec.Struct, frozen=True):
    """Static reference data for an account or a merchant."""

    created_at_ms: int
    kyc_tier: int = 0
    home_lat: float = 0.0
    home_lon: float = 0.0
