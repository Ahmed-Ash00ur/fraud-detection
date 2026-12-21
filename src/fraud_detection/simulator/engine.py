"""Chronological settlement: applies balances and lets fraudsters react to what happened."""

from __future__ import annotations

import heapq
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from fraud_detection.simulator.config import SimulatorConfig
from fraud_detection.simulator.entities import FloatArray, IntArray, Population
from fraud_detection.simulator.legit import (
    CASH_CAP,
    CASH_IN,
    CASH_OUT,
    P2P,
    P2P_CAP,
    SALARY,
    Intents,
)

MIN_AMOUNT = 5.0


class FraudRow(NamedTuple):
    t: int
    channel: int
    payer: int
    payee: int
    amount: float
    balance_before: float
    device: int
    subnet: int
    lat: float
    lon: float
    auth: int
    session: int
    failed: int
    scenario: int
    incident: int
    ring: int
    hop: int
    reported: int  # offset ms, or -1 when never reported


class Engine:
    """Merges the static legitimate stream with a heap of scheduled fraud actions."""

    def __init__(
        self, cfg: SimulatorConfig, pop: Population, intents: Intents, rng: np.random.Generator
    ) -> None:
        self.cfg = cfg
        self.pop = pop
        self.intents = intents
        self.balance: list[float] = np.round(
            pop.income * rng.uniform(0.2, 1.5, pop.n_accounts), 2
        ).tolist()
        self.frozen = [False] * pop.n_accounts
        self.fraud: list[FraudRow] = []
        self._heap: list[tuple[int, int, Callable[[int], None]]] = []
        self._seq = 0

    def schedule(self, t: int, action: Callable[[int], None]) -> None:
        if t < self.cfg.horizon_ms:
            self._seq += 1
            heapq.heappush(self._heap, (int(t), self._seq, action))

    def freeze(self, account: int) -> None:
        self.frozen[account] = True

    def pay_fraud(self, row: FraudRow) -> bool:
        """Settle a fraudulent payment. False if the balance or a freeze stops it."""
        accounts = self.pop.n_accounts
        balance = self.balance[row.payer]
        if row.amount < MIN_AMOUNT or row.amount > balance or self.frozen[row.payer]:
            return False
        if row.payee < accounts:
            if self.frozen[row.payee]:
                return False
            self.balance[row.payee] += row.amount
        self.balance[row.payer] = balance - row.amount
        self.fraud.append(row._replace(balance_before=round(balance, 2)))
        return True

    def run(self) -> tuple[IntArray, FloatArray, FloatArray]:
        """Process everything in time order.

        Returns the indices of settled legitimate intents with their amounts and prior balances.
        """
        it = self.intents
        balance, frozen, heap = self.balance, self.frozen, self._heap
        accounts = self.pop.n_accounts
        income: list[float] = self.pop.income.tolist()
        kept: list[int] = []
        amounts: list[float] = []
        before: list[float] = []
        rows = zip(
            it.t.tolist(),
            it.channel.tolist(),
            it.payer.tolist(),
            it.payee.tolist(),
            it.amount.tolist(),
            strict=True,
        )
        for i, (t, channel, payer, payee, amount) in enumerate(rows):
            while heap and heap[0][0] <= t:
                due, _, action = heapq.heappop(heap)
                action(due)
            available = balance[payer]
            if channel == SALARY:
                # Savings above one month's income leave for a deposit account we do not model.
                balance[payer] = min(available, income[payer]) + amount
                continue
            if frozen[payer]:
                continue
            if channel == CASH_IN:
                if available > income[payer]:
                    continue  # no need to top up
                balance[payer] = available + amount
            else:
                if amount < 0:
                    cap = CASH_CAP if channel == CASH_OUT else P2P_CAP
                    amount = min(round(-amount * available / 50) * 50.0, cap)
                if amount < MIN_AMOUNT or amount > available:
                    continue
                if channel == P2P:
                    if frozen[payee]:
                        continue
                    balance[payee] += amount
                balance[payer] = available - amount
            kept.append(i)
            amounts.append(round(amount, 2))
            before.append(round(available, 2))
        while heap:
            due, _, action = heapq.heappop(heap)
            action(due)
        assert min(balance[:accounts]) > -0.01
        return (
            np.array(kept, dtype=np.int64),
            np.array(amounts, dtype=np.float64),
            np.array(before, dtype=np.float64),
        )
