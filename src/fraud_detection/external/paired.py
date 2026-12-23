"""Compare models on one dataset by resampling whole time periods and training runs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from fraud_detection.models.evaluate import _ap_sorted, _sort_for_ap

Floats = NDArray[np.float64]


def recall_at(period: NDArray[np.int64], y: NDArray[np.bool_], score: Floats, k: int) -> Floats:
    """Frauds among the `k` highest scores of each period, one entry per payment."""
    order = np.lexsort((-score, period))
    start = np.flatnonzero(np.diff(period[order], prepend=-1))
    rank = np.arange(len(order)) - np.repeat(start, np.diff(np.append(start, len(order))))
    caught = np.zeros(len(y))
    caught[order[rank < k]] = 1
    return caught * y


class Comparison:
    """Metrics of several models on the same payments, each scored by several training runs."""

    def __init__(
        self,
        period: NDArray[np.int64],
        y: NDArray[np.bool_],
        scores: Mapping[str, Sequence[Floats]],
        k: int,
        draws: int = 1000,
    ) -> None:
        _, self._period = np.unique(period, return_inverse=True)
        n = int(self._period.max()) + 1
        rng = np.random.default_rng(0)
        picks = rng.integers(0, n, (draws, n))
        weights = [np.ones(n), *(np.bincount(p, minlength=n).astype(np.float64) for p in picks)]
        # A draw of periods without any fraud has no defined recall or precision.
        frauds = np.bincount(self._period, weights=y, minlength=n)
        weights = [w for w in weights if w @ frauds > 0]
        most = max(len(runs) for runs in scores.values())
        luck = rng.integers(0, most, (draws + 1, most))
        self.values: dict[str, dict[str, Floats]] = {}
        self.spread: dict[str, dict[str, float]] = {}
        for name, runs in scores.items():
            pr, recall = [], []
            for score in runs:
                order = _sort_for_ap(y, score)
                pr.append([_ap_sorted(*order, w[self._period]) for w in weights])
                caught = np.bincount(
                    self._period, weights=recall_at(self._period, y, score, k), minlength=n
                )
                recall.append([(w @ caught) / (w @ frauds) for w in weights])
            # Column 0 is the data itself, the others are resampled. Every draw also resamples the
            # training runs, with the same picks for all models, so luck in training counts too.
            self.values[name] = {}
            self.spread[name] = {}
            for metric, table in (("PR-AUC", np.array(pr)), (f"Recall at {k}", np.array(recall))):
                runs_used = luck[: len(weights)] % len(table)
                drawn = table[runs_used, np.arange(len(weights))[:, None]].mean(1)
                self.values[name][metric] = np.append(table[:, 0].mean(), drawn[1:])
                self.spread[name][metric] = float(table[:, 0].std())

    def value(self, model: str, metric: str) -> tuple[float, float, float]:
        return self._interval(self.values[model][metric])

    def difference(self, model: str, base: str, metric: str) -> tuple[float, float, float]:
        return self._interval(self.values[model][metric] - self.values[base][metric])

    @staticmethod
    def _interval(v: Floats) -> tuple[float, float, float]:
        low, high = np.percentile(v[1:], [2.5, 97.5])
        return float(v[0]), float(low), float(high)
