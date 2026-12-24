"""Entity state behind the features.

A backend answers one question: what was known strictly before this event? `read` never changes
state and `update` records the event afterwards. Money is summed in integer piastres, and distinct
counts are exact, so the Redis version (`redis_state.lua`) reproduces the same numbers.
"""

from __future__ import annotations

import math
from collections import OrderedDict, deque
from typing import Protocol

import msgspec

from fraud_detection.common.schemas import WALLET_CASH_IN, WALLET_CASH_OUT, PaymentEvent

MINUTE = 60_000
HOUR = 60 * MINUTE
DAY = 24 * HOUR
EWMA_TAU_MS = 30 * DAY


class EntityState(msgspec.Struct):
    """Raw aggregates over [event_ts - window, event_ts). Amounts are piastres."""

    payer_count_1m: int = 0
    payer_count_5m: int = 0
    payer_count_1h: int = 0
    payer_count_24h: int = 0
    payer_amount_5m: int = 0
    payer_amount_1h: int = 0
    payer_amount_24h: int = 0
    payer_mean_amount: float | None = None
    payer_mean_log: float = 0.0
    payer_var_log: float = 0.0
    payer_last_ts: int | None = None
    payer_last_lat: float = 0.0
    payer_last_lon: float = 0.0
    payer_inflow_30m: int = 0
    payer_known_devices: int = 0
    device_first_ts: int | None = None
    device_accounts_24h: int = 0
    subnet_accounts_24h: int = 0
    payee_first_ts: int | None = None
    payee_in_count_1h: int = 0
    payee_in_count_24h: int = 0
    payee_in_amount_24h: int = 0
    payee_senders_1h: int = 0
    payee_senders_24h: int = 0
    payee_cashout_24h: int = 0
    # Not features, only for the decision: the current price of an analyst's time, and which side of
    # the payment an analyst has frozen (payer, payee or device).
    review_price: float | None = None
    frozen: str | None = None


class StateBackend(Protocol):
    def read(self, event: PaymentEvent) -> EntityState: ...

    def update(self, event: PaymentEvent) -> None: ...


def piastres(amount: float) -> int:
    return round(amount * 100)


def set_baseline(
    state: EntityState, weight: float, total: float, log_sum: float, log_sq: float
) -> None:
    """Usual payment size from decayed sums. Unknown until the account has spent something."""
    if weight > 0:
        mean_log = log_sum / weight
        state.payer_mean_amount = total / weight
        state.payer_mean_log = mean_log
        state.payer_var_log = max(log_sq / weight - mean_log * mean_log, 0.0)


class _Log:
    """Time-ordered (timestamp, amount) pairs for the last 24 hours."""

    __slots__ = ("items", "total")

    def __init__(self) -> None:
        self.items: deque[tuple[int, int]] = deque()
        self.total = 0

    def add(self, ts: int, amount: int) -> None:
        self.items.append((ts, amount))
        self.total += amount
        self._prune(ts)

    def _prune(self, now: int) -> None:
        items, limit = self.items, now - DAY
        while items and items[0][0] < limit:
            self.total -= items.popleft()[1]

    def day(self, now: int) -> tuple[int, int]:
        """Count and sum over the last 24 hours."""
        items, limit = self.items, now - DAY
        count, total = len(items), self.total
        for ts, amount in items:
            if ts >= limit:
                break
            count -= 1
            total -= amount
        for ts, amount in reversed(items):
            if ts < now:
                break
            count -= 1
            total -= amount
        return count, total

    def recent(self, now: int, window: int) -> tuple[int, int]:
        """Count and sum over a short window, scanning from the newest entry."""
        limit = now - window
        count = total = 0
        for ts, amount in reversed(self.items):
            if ts < limit:
                break
            if ts < now:
                count += 1
                total += amount
        return count, total


class _Distinct:
    """Members ordered by when they were last seen."""

    __slots__ = ("seen",)

    def __init__(self) -> None:
        self.seen: OrderedDict[str, int] = OrderedDict()

    def add(self, ts: int, member: str) -> None:
        seen = self.seen
        seen[member] = ts
        seen.move_to_end(member)
        limit = ts - DAY
        while next(iter(seen.values())) < limit:
            seen.popitem(last=False)

    def count(self, now: int, window: int) -> int:
        limit, n = now - window, 0
        for ts in reversed(self.seen.values()):
            if ts < limit:
                break
            n += ts < now
        return n


class _Account:
    """State kept per payer account."""

    __slots__ = (
        "cashouts", "devices", "last_lat", "last_lon", "last_ts", "log_sq", "log_sum", "payees",
        "sent", "total", "weight", "weight_ts",
    )  # fmt: skip

    def __init__(self) -> None:
        self.sent = _Log()
        self.cashouts = _Log()
        self.devices: dict[str, int] = {}
        self.payees: dict[str, int] = {}
        self.last_ts: int | None = None
        self.last_lat = self.last_lon = 0.0
        self.weight = self.total = self.log_sum = self.log_sq = 0.0
        self.weight_ts = 0


class InMemoryBackend:
    """Single-process backend for offline replay and tests."""

    def __init__(self) -> None:
        self._accounts: dict[str, _Account] = {}
        self._inflow: dict[str, _Log] = {}
        self._senders: dict[str, _Distinct] = {}
        self._device_accounts: dict[str, _Distinct] = {}
        self._subnet_accounts: dict[str, _Distinct] = {}

    def read(self, event: PaymentEvent) -> EntityState:
        now = event.event_ts_ms
        state = EntityState()

        payer = self._accounts.get(event.payer_account_id)
        if payer is not None:
            sent = payer.sent
            if sent.items:
                state.payer_count_24h, state.payer_amount_24h = sent.day(now)
                state.payer_count_1h, state.payer_amount_1h = sent.recent(now, HOUR)
                if state.payer_count_1h:
                    state.payer_count_5m, state.payer_amount_5m = sent.recent(now, 5 * MINUTE)
                    state.payer_count_1m = sent.recent(now, MINUTE)[0]
            set_baseline(state, payer.weight, payer.total, payer.log_sum, payer.log_sq)
            state.payer_last_ts = payer.last_ts
            state.payer_last_lat = payer.last_lat
            state.payer_last_lon = payer.last_lon
            state.payer_known_devices = len(payer.devices)
            if event.device_id is not None:
                state.device_first_ts = payer.devices.get(event.device_id)
            state.payee_first_ts = payer.payees.get(event.payee_id)

        received = self._inflow.get(event.payer_account_id)
        if received is not None:
            state.payer_inflow_30m = received.recent(now, 30 * MINUTE)[1]
        if event.device_id is not None:
            users = self._device_accounts.get(event.device_id)
            if users is not None:
                state.device_accounts_24h = users.count(now, DAY)
        if event.ip_subnet_24 is not None:
            users = self._subnet_accounts.get(event.ip_subnet_24)
            if users is not None:
                state.subnet_accounts_24h = users.count(now, DAY)

        inflow = self._inflow.get(event.payee_id)
        if inflow is not None:
            state.payee_in_count_24h, state.payee_in_amount_24h = inflow.day(now)
            state.payee_in_count_1h = inflow.recent(now, HOUR)[0]
            senders = self._senders[event.payee_id]
            state.payee_senders_24h = senders.count(now, DAY)
            state.payee_senders_1h = senders.count(now, HOUR)
        payee = self._accounts.get(event.payee_id)
        if payee is not None:
            state.payee_cashout_24h = payee.cashouts.day(now)[1]
        return state

    def update(self, event: PaymentEvent) -> None:
        now, amount = event.event_ts_ms, piastres(event.amount)
        payer = self._accounts.get(event.payer_account_id)
        if payer is None:
            payer = self._accounts[event.payer_account_id] = _Account()

        if event.channel != WALLET_CASH_IN:  # a top-up is not spending
            payer.sent.add(now, amount)
            decay = math.exp((payer.weight_ts - now) / EWMA_TAU_MS) if payer.weight else 0.0
            log = math.log1p(event.amount)
            payer.weight = payer.weight * decay + 1.0
            payer.total = payer.total * decay + event.amount
            payer.log_sum = payer.log_sum * decay + log
            payer.log_sq = payer.log_sq * decay + log * log
            payer.weight_ts = now
            if event.payee_id not in self._inflow:
                self._inflow[event.payee_id] = _Log()
                self._senders[event.payee_id] = _Distinct()
            self._inflow[event.payee_id].add(now, amount)
            self._senders[event.payee_id].add(now, event.payer_account_id)
        if event.channel == WALLET_CASH_OUT:
            payer.cashouts.add(now, amount)

        payer.last_ts = now
        payer.last_lat, payer.last_lon = event.lat, event.lon
        payer.payees.setdefault(event.payee_id, now)
        if event.device_id is not None:
            payer.devices.setdefault(event.device_id, now)
            self._device_accounts.setdefault(event.device_id, _Distinct()).add(
                now, event.payer_account_id
            )
        if event.ip_subnet_24 is not None:
            self._subnet_accounts.setdefault(event.ip_subnet_24, _Distinct()).add(
                now, event.payer_account_id
            )
