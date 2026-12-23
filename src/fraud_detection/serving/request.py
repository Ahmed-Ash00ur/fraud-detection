"""Checks on a payment that arrives from outside, over HTTP or from the payments topic."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from fraud_detection.common.schemas import PaymentEvent


class ScoreRequest(BaseModel):
    """Mirrors `PaymentEvent`. Anything else must be refused before it touches the state."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    transaction_id: int = Field(ge=0, lt=2**63)
    event_ts_ms: int = Field(gt=0, lt=2**53)
    channel: Literal["P2P_INSTANT", "WALLET_CASH_IN", "WALLET_CASH_OUT", "CARD_ECOM", "CARD_POS"]
    payer_account_id: str = Field(min_length=1, max_length=36)
    payee_id: str = Field(min_length=1, max_length=36)
    payee_type: Literal["ACCOUNT", "MERCHANT", "CASH_OUT_AGENT"]
    amount: float = Field(gt=0, le=10_000_000)
    payer_balance_before: float = Field(ge=0, le=1e12)
    device_id: str | None = Field(default=None, min_length=1, max_length=36)
    ip_subnet_24: str | None = Field(default=None, min_length=1, max_length=43)
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    mcc: str = Field(pattern=r"^\d{4}$")
    auth_method: Literal["BIOMETRIC", "PIN", "OTP_SMS", "CARD_CVV", "NONE"]
    session_age_sec: int = Field(ge=0, lt=2**31)
    failed_auth_count_15m: int = Field(ge=0, lt=2**31)

    def payment(self) -> PaymentEvent:
        return PaymentEvent(**self.model_dump())
