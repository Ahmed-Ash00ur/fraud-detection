"""Expected cost of each action. `budget.py` sets the price of using an analyst."""

from __future__ import annotations

from typing import Literal

import msgspec
import numpy as np
from numpy.typing import NDArray

Action = Literal["APPROVE", "REVIEW", "BLOCK"]


class DecisionPolicy(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    daily_alert_budget: int
    fraud_fixed_cost: float
    fallback_review_price: float
    review_cost: float
    review_friction_fixed: float
    review_friction_rate: float
    analyst_catch_rate: float
    block_friction_fixed: float
    block_friction_rate: float


def expected_costs[T: (float, NDArray[np.float64])](
    policy: DecisionPolicy, p: T, amount: T
) -> dict[Action, T]:
    """Works on one payment or on arrays of them."""
    fraud_loss = amount + policy.fraud_fixed_cost
    return {
        "APPROVE": p * fraud_loss,
        "REVIEW": policy.review_cost
        + (1 - p) * (policy.review_friction_fixed + policy.review_friction_rate * amount)
        + p * (1 - policy.analyst_catch_rate) * fraud_loss,
        "BLOCK": (1 - p) * (policy.block_friction_fixed + policy.block_friction_rate * amount),
    }


def review_value(costs: dict[Action, float]) -> float:
    """What a review saves over the better of the other two actions."""
    return min(costs["APPROVE"], costs["BLOCK"]) - costs["REVIEW"]


def decide(
    policy: DecisionPolicy, p: float, amount: float, price: float = 0.0
) -> tuple[Action, float]:
    """The cheapest action and its expected cost, when a review also has to be worth `price`."""
    costs = expected_costs(policy, p, amount)
    action = min(costs, key=lambda a: costs[a] + (price if a == "REVIEW" else 0.0))
    return action, costs[action]
