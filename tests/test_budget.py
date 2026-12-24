"""The review budget uses only the past, and stolen money is counted once."""

from __future__ import annotations

import math

import msgspec
import numpy as np
import polars as pl
import pytest
from conftest import ROOT

from fraud_detection.common.config import load_yaml
from fraud_detection.decisioning.budget import review_price
from fraud_detection.decisioning.cost_engine import DecisionPolicy, decide, expected_costs
from fraud_detection.models.evaluate import money_flow
from fraud_detection.models.policies import (
    CHOSEN,
    VARIANTS,
    Actions,
    Outcome,
    Payments,
    Variant,
    choose,
    outcome,
    verdict,
)

POLICY = load_yaml(ROOT / "configs/decision_policy.yaml", DecisionPolicy)
DAY = 86_400_000


def random_days(seed: int = 0, per_day: int = 3000, days: int = 12) -> Payments:
    rng = np.random.default_rng(seed)
    n = per_day * days
    since = np.sort(rng.integers(0, days * DAY, n)) - 7 * DAY
    score = rng.beta(0.05, 1.0, n)
    return Payments(
        ids=rng.permutation(n),
        day=since // DAY,
        time_of_day=since % DAY,
        amount=rng.lognormal(6, 1.5, n),
        score=score,
        probability=score,
    )


def test_price_uses_exactly_the_remaining_budget() -> None:
    rng = np.random.default_rng(1)
    values, times = rng.random(5000), rng.integers(0, DAY, 5000)
    price = review_price(values, times, DAY // 2, remaining=100)
    assert ((values > price) & (times >= DAY // 2)).sum() == 700
    assert review_price(values, times, 0, remaining=0) == math.inf
    assert review_price(values[:50], times[:50], 0, remaining=100) == 0.0


def test_price_moves_a_payment_out_of_review() -> None:
    costs = expected_costs(POLICY, 0.05, 3000.0)
    value = min(costs["APPROVE"], costs["BLOCK"]) - costs["REVIEW"]
    assert value > 0
    assert decide(POLICY, 0.05, 3000.0, price=value - 0.01)[0] == "REVIEW"
    assert decide(POLICY, 0.05, 3000.0, price=value + 0.01)[0] != "REVIEW"
    assert decide(POLICY, 0.99, 3000.0, price=math.inf)[0] == "BLOCK"


@pytest.mark.parametrize("variant", VARIANTS[:3])
def test_live_choices_ignore_the_future(variant: Variant) -> None:
    p = random_days()
    n = int(np.searchsorted(p.day * DAY + p.time_of_day, 3 * DAY + DAY // 2))
    changed = p.score.copy()
    changed[n:] = np.random.default_rng(9).beta(0.5, 1.0, len(changed) - n)
    other = msgspec.structs.replace(p, score=changed, probability=changed)
    a, b = choose(p, POLICY, variant), choose(other, POLICY, variant)
    np.testing.assert_array_equal(a.review[:n], b.review[:n])
    np.testing.assert_array_equal(a.block[:n], b.block[:n])
    assert not np.array_equal(a.review[n:], b.review[n:])


@pytest.mark.parametrize("variant", VARIANTS)
def test_reviews_stay_near_the_budget(variant: Variant) -> None:
    p = random_days()
    review = choose(p, POLICY, variant).review
    per_day = np.bincount(p.day[p.day >= 0], weights=review[p.day >= 0])
    assert not review[p.day < 0].any()
    assert per_day.max() <= 103  # the price is only recomputed once a minute
    assert per_day.min() >= 80


def theft(*rows: tuple[str, str, str, float]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "transaction_id": range(len(rows)),
            "incident_id": [1] * len(rows),
            "fraud_scenario": [r[0] for r in rows],
            "payer_account_id": [r[1] for r in rows],
            "payee_id": [r[2] for r in rows],
            "amount": [r[3] for r in rows],
        }
    )


CHAIN = theft(
    ("APP_SCAM", "victim", "m1", 1000.0),
    ("MULE_HOP", "m1", "m2", 600.0),
    ("MULE_HOP", "m1", "m3", 400.0),
    ("MULE_HOP", "m2", "agent", 600.0),
)


@pytest.mark.parametrize(
    ("stopped", "once", "victims"),
    [
        ([1, 1, 1, 1], [1000, 0, 0, 0], 1000),  # nothing left to steal after the first
        ([0, 1, 1, 1], [0, 600, 400, 0], 0),
        ([0, 0, 0, 1], [0, 0, 0, 600], 0),
        ([0.5, 1, 0, 0], [500, 500, 0, 0], 500),  # the first transfer takes all that is left
        ([0, 0, 0, 0], [0, 0, 0, 0], 0),
    ],
)
def test_each_stolen_pound_is_saved_once(
    stopped: list[float], once: list[float], victims: float
) -> None:
    saved, only_victims = money_flow(CHAIN, np.array(stopped, dtype=np.float64))
    assert saved.tolist() == once
    assert only_victims.sum() == victims


def test_outcome_by_hand() -> None:
    """Payment 9 is honest. The analyst reviews a mule transfer and the honest payment."""
    p = Payments(
        ids=np.array([0, 1, 2, 3, 9]),
        day=np.zeros(5, dtype=np.int64),
        time_of_day=np.arange(5),
        amount=np.array([1000.0, 600.0, 400.0, 600.0, 2000.0]),
        score=np.zeros(5),
        probability=np.zeros(5),
    )
    review = np.array([False, True, False, False, True])
    result = outcome(p, Actions(review, np.zeros(5, dtype=bool)), CHAIN, POLICY)
    honest = POLICY.review_friction_fixed + POLICY.review_friction_rate * 2000
    costs = 2 * POLICY.review_cost + honest
    assert result.net == pytest.approx(POLICY.analyst_catch_rate * 600 - costs)
    assert result.net_victims_only == pytest.approx(-costs)
    assert (result.reviews, result.precision) == (2, 0.5)
    blocked = outcome(p, Actions(~review & False, np.array([1, 0, 0, 0, 1], bool)), CHAIN, POLICY)
    honest = POLICY.block_friction_fixed + POLICY.block_friction_rate * 2000
    assert blocked.net == pytest.approx(1000 + POLICY.fraud_fixed_cost - honest)
    assert blocked.honest_blocks == 1


@pytest.mark.parametrize(
    ("graph", "victims", "serve"),
    [
        ([110, 111, 109], [100, 100, 100], True),
        ([103, 104, 102], [100, 100, 100], False),  # a sure gain, but under 5%
        ([90, 150, 100], [100, 100, 100], False),  # a large mean gain that is not certain
        ([110, 111, 109], [90, 90, 90], False),  # only the counting that favours graphs gains
    ],
)
def test_decision_rule(graph: list[float], victims: list[float], serve: bool) -> None:
    def result(net: float, victims_only: float) -> dict[str, Outcome]:
        return {CHOSEN: Outcome(net, victims_only, 0, 0, 0, 0, 0, net, net)}

    worlds = {
        str(i): {"M1 Tabular": result(100, 100), "M2 + graph features": result(g, v)}
        for i, (g, v) in enumerate(zip(graph, victims, strict=True))
    }
    assert verdict(worlds)[0] is serve
