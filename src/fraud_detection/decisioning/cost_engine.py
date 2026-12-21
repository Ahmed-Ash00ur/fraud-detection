"""Pick the action with the lowest expected cost. Budget control is added in Phase 4."""

from __future__ import annotations

from typing import Literal

import msgspec

Action = Literal["APPROVE", "REVIEW", "BLOCK"]


class DecisionPolicy(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    daily_alert_budget: int
    fraud_fixed_cost: float
    review_cost: float
    review_friction_fixed: float
    review_friction_rate: float
    analyst_catch_rate: float
    block_friction_fixed: float
    block_friction_rate: float


def expected_costs(policy: DecisionPolicy, p: float, amount: float) -> dict[Action, float]:
    fraud_loss = amount + policy.fraud_fixed_cost
    return {
        "APPROVE": p * fraud_loss,
        "REVIEW": policy.review_cost
        + (1 - p) * (policy.review_friction_fixed + policy.review_friction_rate * amount)
        + p * (1 - policy.analyst_catch_rate) * fraud_loss,
        "BLOCK": (1 - p) * (policy.block_friction_fixed + policy.block_friction_rate * amount),
    }


def decide(policy: DecisionPolicy, p: float, amount: float) -> tuple[Action, float]:
    costs = expected_costs(policy, p, amount)
    action = min(costs, key=lambda a: costs[a])
    return action, costs[action]
