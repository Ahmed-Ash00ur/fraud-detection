import numpy as np
import polars as pl
import pytest
from conftest import ROOT
from sklearn.metrics import average_precision_score

from fraud_detection.common.config import load_yaml
from fraud_detection.decisioning.cost_engine import DecisionPolicy, decide, expected_costs
from fraud_detection.features.processor import FEATURES
from fraud_detection.models.evaluate import TestSet as EvalSet
from fraud_detection.models.evaluate import average_precision, daily_alerts, money_saved
from fraud_detection.models.rules_baseline import rule_scores
from fraud_detection.models.train_lgbm import Calibrator

POLICY = load_yaml(ROOT / "configs/decision_policy.yaml", DecisionPolicy)


def test_daily_alerts_takes_the_top_scores_of_each_day() -> None:
    day = np.array([0, 0, 0, 1, 1, 1])
    score = np.array([0.1, 0.9, 0.5, 0.2, 0.3, 0.1])
    assert daily_alerts(day, score, 2).tolist() == [False, True, True, True, True, False]


def test_average_precision_matches_sklearn_with_ties_and_weights() -> None:
    rng = np.random.default_rng(0)
    y = rng.random(5000) < 0.05
    score = np.round(rng.random(5000) + y * 0.3, 2)
    weight = rng.integers(0, 4, 5000).astype(np.float64)
    assert average_precision(y, score) == pytest.approx(average_precision_score(y, score))
    assert average_precision(y, score, weight) == pytest.approx(
        average_precision_score(y, score, sample_weight=weight)
    )


def test_money_saved_does_not_count_mule_hops() -> None:
    ts = EvalSet(
        day=np.array([0, 0, 0]),
        y=np.array([True, True, False]),
        amount=np.array([1000.0, 1000.0, 1000.0]),
        scenario=np.array([0, 3, -1]),  # ATO, MULE_HOP, legitimate
        incident=np.array([1, 1, -1]),
    )
    everything = np.ones(3, dtype=bool)
    expected = 0.92 * 1100 - 3 * 40 - (10 + 0.002 * 1000)
    assert money_saved(ts, everything, POLICY).tolist() == pytest.approx([expected])


def test_unknown_values_do_not_trigger_rules() -> None:
    unknown = {name: [float("nan")] for name in FEATURES}
    frame = pl.DataFrame({**unknown, "amount": [100.0]}, schema_overrides=None)
    assert rule_scores(frame)[0] < 1


def test_decisions_follow_risk_and_amount() -> None:
    assert decide(POLICY, 0.0005, 200.0)[0] == "APPROVE"
    assert decide(POLICY, 0.15, 5000.0)[0] == "REVIEW"
    assert decide(POLICY, 0.99, 5000.0)[0] == "BLOCK"
    assert decide(POLICY, 0.05, 100.0)[0] == "APPROVE"  # too small to be worth an analyst
    action, cost = decide(POLICY, 0.3, 2000.0)
    assert cost == min(expected_costs(POLICY, 0.3, 2000.0).values())
    assert action in ("REVIEW", "BLOCK")


def test_calibrator_is_monotonic_and_bounded() -> None:
    rng = np.random.default_rng(1)
    score = rng.random(4000)
    y = (rng.random(4000) < score**3).astype(np.int8)
    p = Calibrator.fit(score, y)(np.linspace(-1, 2, 200))
    assert (np.diff(p) >= 0).all()
    assert p.min() >= 0 and p.max() <= 1
