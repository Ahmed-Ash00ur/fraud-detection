"""The probability table, the correction in hindsight and the two ways to count money."""

from __future__ import annotations

import msgspec
import numpy as np
import pytest
from conftest import ROOT

from fraud_detection.common.config import load_yaml
from fraud_detection.decisioning.cost_engine import DecisionPolicy
from fraud_detection.models.measures import Quality, World, corrected, pooled, quality, saved_alone
from fraud_detection.models.policies import Actions, Payments

POLICY = load_yaml(ROOT / "configs/decision_policy.yaml", DecisionPolicy)


def payments(probability: np.ndarray, day: np.ndarray) -> Payments:
    n = len(day)
    return Payments(
        ids=np.arange(n),
        day=day,
        time_of_day=np.zeros(n, dtype=np.int64),
        amount=np.full(n, 1000.0),
        score=probability,
        probability=probability,
    )


def of(probability: np.ndarray, fraud: np.ndarray) -> tuple[Quality, float]:
    q = quality(probability, fraud, fraud)
    return q, pooled({"1": World({"p": q}, {}, None)}, "p").skill  # type: ignore[arg-type]


def test_skill_is_one_for_the_truth_and_zero_for_the_base_rate() -> None:
    fraud = np.arange(1000) < 20
    q, skill = of(fraud.astype(float), fraud)
    assert skill == 1
    assert (q.bins[0].payments, q.bins[-1].payments, q.bins[-1].frauds) == (980, 20, 20)
    assert of(np.full(1000, 0.02), fraud)[1] == pytest.approx(0)


def test_correction_gives_each_period_its_own_true_share() -> None:
    rng = np.random.default_rng(0)
    day = np.sort(rng.integers(-7, 31, 40_000))
    p = payments(np.full(len(day), 0.1), day)
    fraud = rng.random(len(day)) < np.where(day < 15, 0.2, 0.6)
    fixed = corrected(p, fraud).probability
    early, late = (day >= 0) & (day < 15), day >= 15
    assert fixed[early] == pytest.approx(fraud[early].mean())
    assert fixed[late] == pytest.approx(fraud[late].mean())
    assert fixed[day < 0] == pytest.approx(fraud[early].mean())


def test_money_of_payments_counted_alone() -> None:
    p = payments(np.zeros(5), np.array([-1, 0, 0, 0, 0]))
    fraud = np.array([True, True, True, False, False])
    review = np.array([False, False, True, False, False])
    block = np.array([True, True, False, True, False])  # the first is before the test
    loss, policy = 1000 + POLICY.fraud_fixed_cost, msgspec.structs.asdict(POLICY)
    wrong = policy["block_friction_fixed"] + 1000 * policy["block_friction_rate"]
    expected = loss + POLICY.analyst_catch_rate * loss - POLICY.review_cost - wrong
    assert saved_alone(p, Actions(review, block), fraud, POLICY) == pytest.approx(expected)
