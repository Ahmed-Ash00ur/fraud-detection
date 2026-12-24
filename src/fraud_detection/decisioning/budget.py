"""The price of an analyst's time, set so that the daily review budget lasts the day.

Reviewing the best 100 payments of a day needs to know the whole day. A live system cannot, so it
reviews every payment whose review is worth more than a price, and moves the price during the day.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

LOOKBACK_DAYS = 7
STEP_MS = 60_000  # how often the backtest recomputes the price


def review_price(
    values: NDArray[np.float64],
    time_of_day: NDArray[np.int64],
    now: int,
    remaining: int,
    days: int = LOOKBACK_DAYS,
) -> float:
    """The price at which the past `days` days, from this time of day on, would have used
    `remaining` reviews a day.

    `values` and `time_of_day` (ms) describe the past payments that were worth a review at all.
    A payment is reviewed when its value is strictly above the price.
    """
    if remaining <= 0:
        return math.inf
    later = values[time_of_day >= now]
    k = remaining * days
    if len(later) <= k:
        return 0.0
    return float(np.partition(later, len(later) - k - 1)[len(later) - k - 1])
