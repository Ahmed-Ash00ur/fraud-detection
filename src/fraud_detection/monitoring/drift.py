"""Signals that the payments, the scores or the results of the live model have changed."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Days = NDArray[np.int64]
BINS = 10
FLOOR = 1e-4  # an empty bin counts as this share, so that PSI stays finite


class Reference:
    """The distribution of one number on the reference days. PSI compares other days with it."""

    def __init__(self, values: NDArray[np.floating]) -> None:
        known = values[~np.isnan(values)]
        inner = np.quantile(known, np.linspace(0, 1, BINS + 1)[1:-1]) if len(known) else []
        self._edges = np.unique(inner)
        self._shares = self._count(values)

    def _count(self, values: NDArray[np.floating]) -> NDArray[np.float64]:
        missing = np.isnan(values)
        place = np.searchsorted(self._edges, values[~missing], side="left")
        counts = np.bincount(place, minlength=len(self._edges) + 1).astype(np.float64)
        shares = np.append(counts, missing.sum()) / max(len(values), 1)
        return np.maximum(shares, FLOOR)

    def psi(self, values: NDArray[np.floating]) -> float:
        """Population stability index: 0 for the same distribution, above 0.2 for a clear change."""
        now = self._count(values)
        return float(np.sum((now - self._shares) * np.log(now / self._shares)))


def top_share(scores: NDArray[np.float64], share: float = 0.01) -> NDArray[np.float64]:
    """The highest scores: fraud is too rare to move the distribution of all of them."""
    k = max(int(len(scores) * share), 1)
    return np.partition(scores, len(scores) - k)[len(scores) - k :]


def caught_share(
    caught: NDArray[np.bool_], day: Days, reported_day: Days, evening: int, window: int
) -> float:
    """Share of the frauds of the last `window` days, as far as reported, that were stopped.

    All arrays describe reported frauds.
    """
    seen = (day > evening - window) & (day <= evening) & (reported_day <= evening)
    return float(caught[seen].mean()) if seen.any() else float("nan")


def usual_share(
    caught: NDArray[np.bool_],
    day: Days,
    reported_day: Days,
    days: tuple[int, int],
    evening: int,
    window: int,
) -> float:
    """What `caught_share` usually is, measured on the reference `days`.

    Frauds that are reported fast are easier to stop than the rest. So the reference counts each
    fraud once for every age, up to `window` days, at which it was already reported. Nothing
    reported after `evening` is used.
    """
    ages = np.minimum(window - 1, evening - day) - (reported_day - day) + 1
    weight = np.where((day >= days[0]) & (day <= days[1]), np.maximum(ages, 0), 0)
    return float((weight * caught).sum() / weight.sum()) if weight.any() else float("nan")
