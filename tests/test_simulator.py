from pathlib import Path

import polars as pl
from conftest import World, small_config

from fraud_detection.common.schemas import SCENARIOS
from fraud_detection.simulator.config import DAY_MS
from fraud_detection.simulator.runner import file_sha256, simulate


def test_same_seed_gives_identical_files(world: World, tmp_path: Path) -> None:
    for name, frame in simulate(world.cfg).items():
        path = tmp_path / f"{name}.parquet"
        frame.write_parquet(path)
        assert file_sha256(path) == file_sha256(world.raw / path.name), name


def test_other_seed_gives_other_data(world: World) -> None:
    other = simulate(small_config(seed=8))
    assert not other["transactions"].equals(world.tables["transactions"])


def test_events_are_ordered_and_inside_the_horizon(world: World) -> None:
    ts = world.tables["transactions"]["event_ts_ms"]
    assert ts.is_sorted()
    first, last = ts[0], ts[-1]
    assert first >= world.cfg.start_ms
    assert last < world.cfg.start_ms + world.cfg.horizon_ms


def test_nobody_spends_money_they_do_not_have(world: World) -> None:
    spending = world.tables["transactions"].filter(pl.col("channel") != "WALLET_CASH_IN")
    assert (spending["amount"] > 0).all()
    assert (spending["amount"] <= spending["payer_balance_before"] + 0.01).all()


def test_every_scenario_occurs(world: World) -> None:
    found = world.tables["ground_truth_eval"]["fraud_scenario"].drop_nulls().unique()
    assert set(found) == set(SCENARIOS)


def test_labels_are_delayed_subset_of_the_truth(world: World) -> None:
    labels = world.tables["fraud_labels"]
    truth = world.tables["ground_truth_eval"].filter("is_fraud_truth")
    assert (labels["reported_at_ms"] > labels["event_ts_ms"]).all()
    assert labels["transaction_id"].is_unique().all()
    assert labels["transaction_id"].is_in(truth["transaction_id"].implode()).all()
    assert 0.3 < len(labels) / len(truth) < 0.95  # some fraud is never reported


def test_mule_accounts_only_forward_stolen_money_they_received(world: World) -> None:
    tx = world.tables["transactions"].join(world.tables["ground_truth_eval"], on="transaction_id")
    fraud = tx.filter("is_fraud_truth")
    received = (
        fraud.filter(pl.col("payee_type") == "ACCOUNT")
        .group_by("payee_id")
        .agg(pl.col("amount").sum().alias("in"))
    )
    sent = (
        fraud.filter(pl.col("fraud_scenario") == "MULE_HOP")
        .group_by("payer_account_id")
        .agg(pl.col("amount").sum().alias("out"))
    )
    both = sent.join(received, left_on="payer_account_id", right_on="payee_id", how="left")
    assert both["in"].null_count() == 0
    assert (both["out"] <= both["in"] + 0.01).all()


def test_card_testing_slows_down_after_the_drift_day(world: World) -> None:
    tx = world.tables["transactions"].join(world.tables["ground_truth_eval"], on="transaction_id")
    tests = tx.filter((pl.col("fraud_scenario") == "CARD_TESTING") & (pl.col("amount") < 150))
    gaps = tests.with_columns(
        (pl.col("event_ts_ms").diff().over("incident_id") / 1000).alias("gap"),
        (pl.col("event_ts_ms") >= world.cfg.start_ms + world.cfg.drift_ms + DAY_MS).alias("late"),
        (pl.col("event_ts_ms") < world.cfg.start_ms + world.cfg.drift_ms).alias("early"),
    )
    before = gaps.filter("early")["gap"].drop_nulls().median()
    after = gaps.filter("late")["gap"].drop_nulls().median()
    assert isinstance(before, float) and isinstance(after, float)
    assert before < 60 < 300 < after


def test_nobody_pays_an_account_before_it_is_opened(world: World) -> None:
    opened = world.tables["accounts"].select("account_id", "created_at_ms")
    for side in ("payer_account_id", "payee_id"):
        both = world.tables["transactions"].join(opened, left_on=side, right_on="account_id")
        assert len(both) > 0
        assert (both["event_ts_ms"] > both["created_at_ms"]).all()
