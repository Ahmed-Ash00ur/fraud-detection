"""Nothing from the future, and no ground truth, may reach features or training labels."""

from pathlib import Path

import msgspec
import numpy as np
import polars as pl
import pytest
from conftest import ROOT, World

import fraud_detection
from fraud_detection.common.config import load_yaml
from fraud_detection.features.offline_replay import chunk_bounds, events_from, replay, replay_file
from fraud_detection.features.state_backend import InMemoryBackend
from fraud_detection.models.dataset import Window, build_slice, known_fraud_ids
from fraud_detection.models.evaluate import WINDOWS
from fraud_detection.models.train_lgbm import ModelConfig

PACKAGE = Path(fraud_detection.__file__).parent


def test_changing_the_future_does_not_change_past_features(world: World) -> None:
    tx = world.tables["transactions"]
    cut = len(tx) // 2
    future = tx[cut:].with_columns(
        pl.col("amount") * 7,
        pl.col("payer_account_id").reverse(),
        pl.col("payee_id").shuffle(seed=1),
        pl.col("device_id").shuffle(seed=2),
    )
    changed = pl.concat([tx[:cut], future])
    features = replay(events_from(changed), world.processor, InMemoryBackend(), len(changed))
    np.testing.assert_array_equal(features[:cut], world.features[:cut])
    assert not np.array_equal(features[cut:], world.features[cut:], equal_nan=True)


def test_parallel_replay_equals_serial_replay(world: World) -> None:
    np.testing.assert_array_equal(replay_file(world.raw, workers=3), world.features)
    bounds = chunk_bounds(1000, 4)
    assert bounds[0] == 0 and bounds[-1] == 1000 and bounds == sorted(bounds)


def test_ground_truth_is_only_read_by_the_evaluator() -> None:
    allowed = {"models/evaluate.py", "simulator/realism.py", "simulator/runner.py"}
    secrets = ("ground_truth", "is_fraud_truth", "fraud_scenario")
    readers = {
        path.relative_to(PACKAGE).as_posix()
        for path in PACKAGE.rglob("*.py")
        if any(word in path.read_text(encoding="utf-8") for word in secrets)
    }
    assert readers == allowed


def test_labels_are_invisible_until_reported(world: World) -> None:
    labels = world.tables["fraud_labels"]
    row = labels.row(len(labels) // 2, named=True)
    known_before = known_fraud_ids(labels, row["reported_at_ms"])
    known_after = known_fraud_ids(labels, row["reported_at_ms"] + 1)
    assert row["transaction_id"] not in known_before
    assert row["transaction_id"] in known_after


def test_training_slice_uses_labels_as_of_the_cutoff(world: World) -> None:
    from fraud_detection.features.processor import FEATURES

    tx, labels = world.tables["transactions"], world.tables["fraud_labels"]
    frame = pl.concat(
        [
            tx.select("transaction_id", "event_ts_ms"),
            pl.DataFrame({n: world.features[:, i] for i, n in enumerate(FEATURES)}),
        ],
        how="horizontal",
    )
    start = world.cfg.start_ms
    early = build_slice(frame, labels, start, Window(5, 15, 15))
    late = build_slice(frame, labels, start, Window(5, 15, 39))
    np.testing.assert_array_equal(early.ids, late.ids)
    assert 0 < early.y.sum() < late.y.sum()
    assert (late.y >= early.y).all()
    with pytest.raises(ValueError):
        build_slice(frame, labels, start, Window(5, 15, 14))


def test_training_and_calibration_labels_get_seven_days_to_mature() -> None:
    cfg = load_yaml(ROOT / "configs/model.yaml", ModelConfig)
    assert (cfg.train.last_day, cfg.train.labels_as_of_day) == (42, 49)
    assert (cfg.calibrate.last_day, cfg.calibrate.labels_as_of_day) == (52, 59)
    assert cfg.early_stop.labels_as_of_day - cfg.early_stop.last_day >= 7
    last_label = max(w.labels_as_of_day for w in (cfg.train, cfg.early_stop, cfg.calibrate))
    assert last_label < min(first for first, _ in WINDOWS.values())
    with pytest.raises(ValueError, match="mature"):
        msgspec.structs.replace(cfg, train=Window(15, 43, 49))
