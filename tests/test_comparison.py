"""The pieces that turn models into a fair comparison and into a deployable file."""

import itertools
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest
from scipy import stats

from fraud_detection.models.compare import paired
from fraud_detection.models.export_onnx import MAX_DIFFERENCE, convert, largest_difference
from fraud_detection.models.feature_sets import FEATURE_SETS, load_features


def test_onnx_matches_lightgbm_with_gaps_and_categories() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20_000, 6)).astype(np.float32)
    x[:, 0] = rng.integers(0, 5, len(x))
    x[:, 1] = np.round(x[:, 1], 1)  # many values sit exactly on a split
    x[rng.random(x.shape) < 0.1] = np.nan
    risk = np.nan_to_num(x[:, 1]) + np.isin(x[:, 0], (1, 3)) + np.isnan(x[:, 2])
    y = risk + rng.normal(size=len(x)) > 2
    data = lgb.Dataset(x, y, categorical_feature=[0])
    booster = lgb.train({"objective": "binary", "verbosity": -1, "num_threads": 2}, data, 80)
    assert largest_difference(booster, convert(booster), x) <= MAX_DIFFERENCE


def test_paired_interval_matches_a_paired_t_test() -> None:
    a, b = [0.61, 0.70, 0.66, 0.59, 0.72], [0.60, 0.64, 0.65, 0.55, 0.69]
    mean, low, high = paired(a, b)
    expected = stats.ttest_rel(a, b).confidence_interval(0.95)
    assert mean == pytest.approx(np.mean(a) - np.mean(b))
    assert (low, high) == pytest.approx((expected.low, expected.high))


def test_each_model_adds_columns_to_the_previous_one() -> None:
    sets = list(FEATURE_SETS.values())
    for smaller, larger in itertools.pairwise(sets):
        assert larger[: len(smaller)] == smaller
        assert len(set(larger)) == len(larger)


def test_features_from_different_payments_are_refused(tmp_path: Path) -> None:
    pl.DataFrame({"transaction_id": ["a", "b"]}).write_parquet(tmp_path / "features.parquet")
    graph = pl.DataFrame({"transaction_id": ["b", "a"], "payer_reports_30d": [0.0, 1.0]})
    graph.write_parquet(tmp_path / "graph.parquet")
    with pytest.raises(ValueError, match="other payments"):
        load_features(tmp_path, "graph")
