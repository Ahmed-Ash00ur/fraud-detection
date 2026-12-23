"""What the scoring service needs from its state: one step that reads, then records."""

from __future__ import annotations

from typing import Protocol

from fraud_detection.common.schemas import PaymentEvent
from fraud_detection.features.state_backend import EntityState, InMemoryBackend


class StateUnavailable(Exception):
    """The history cannot be read now. Scoring without it would make every customer look new."""


class TransactionConflict(Exception):
    """The transaction id was already used for a different payment."""


class StateStore(Protocol):
    async def observe(self, event: PaymentEvent) -> EntityState:
        """Return what was known before the payment, and record it."""
        ...

    async def is_ready(self) -> bool: ...


class LocalStore:
    """State inside one process, for tests. It does not recognise repeated requests."""

    def __init__(self) -> None:
        self._backend = InMemoryBackend()

    async def observe(self, event: PaymentEvent) -> EntityState:
        state = self._backend.read(event)
        self._backend.update(event)
        return state

    async def is_ready(self) -> bool:
        return True
