"""Drift signals, retraining with what was known, the contest, and switching the live model."""

from __future__ import annotations

import asyncio
import shutil
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import msgspec
import numpy as np
import polars as pl
import psycopg
import pytest
from conftest import ROOT, SMALL_MODEL, World
from fastapi.testclient import TestClient

from fraud_detection.common.config import load_yaml
from fraud_detection.common.settings import Settings
from fraud_detection.decisioning.budget import review_price
from fraud_detection.decisioning.cost_engine import DecisionPolicy
from fraud_detection.features.offline_replay import events_from
from fraud_detection.features.processor import FEATURES
from fraud_detection.features.state_store import LocalStore
from fraud_detection.models import contest
from fraud_detection.models.contest import Arena, reference_days, train_until
from fraud_detection.models.dataset import DAY_MS
from fraud_detection.models.export_onnx import convert
from fraud_detection.models.registry import Registry
from fraud_detection.models.retrain import (
    NEVER,
    History,
    Recipe,
    RetrainConfig,
    Tally,
    arrived_by,
    challenger_wins,
    examples,
    judge,
)
from fraud_detection.models.train_lgbm import Model
from fraud_detection.monitoring.drift import Reference, caught_share, top_share, usual_share
from fraud_detection.serving.app import create_app
from fraud_detection.serving.scorer import Decision, Scorer
from fraud_detection.stream import sink
from fraud_detection.stream.budget_controller import current_price
from fraud_detection.stream.retrainer import Retrainer, resume, roll_back
from fraud_detection.stream.schema import SCHEMA

POLICY = load_yaml(ROOT / "configs/decision_policy.yaml", DecisionPolicy)
CONFIG = load_yaml(ROOT / "configs/retrain.yaml", RetrainConfig)
ALWAYS = msgspec.structs.replace(CONFIG, drop=-9.0, threads=2)  # every evening is an alarm
RECIPES = ("matured", "buffer", "early frauds", "delay-corrected")


@pytest.fixture(scope="module")
def history(world: World) -> History:
    tx, start = world.tables["transactions"], world.cfg.start_ms
    labels = world.tables["fraud_labels"]
    known = tx.select("transaction_id").join(
        labels, on="transaction_id", how="left", maintain_order="left"
    )
    return History(
        ids=tx["transaction_id"].to_numpy(),
        x=world.features,
        amount=tx["amount"].to_numpy(),
        at=(tx["event_ts_ms"] - start).to_numpy(),
        reported_at=(known["reported_at_ms"] - start).fill_null(NEVER).to_numpy(),
        is_hop=(known["fraud_typology"] == "MULE_HOP").fill_null(False).to_numpy(),
    )


# --- signals ------------------------------------------------------------------------------
def test_psi_sees_a_shift_and_missing_values() -> None:
    rng = np.random.default_rng(0)
    usual = rng.normal(0, 1, 20_000)
    reference = Reference(usual)
    assert reference.psi(rng.normal(0, 1, 20_000)) < 0.01
    assert reference.psi(rng.normal(1, 1, 20_000)) > 0.5
    assert reference.psi(np.where(rng.random(20_000) < 0.3, np.nan, usual)) > 0.5
    assert np.isfinite(Reference(np.zeros(10)).psi(np.ones(10)))
    assert sorted(top_share(np.arange(1000.0))) == list(range(990, 1000))


def test_stopped_share_compares_equal_delays() -> None:
    """Reported at once and stopped, or reported a day later and missed: usually half."""
    day = np.repeat(np.arange(1, 21), 2)
    reported = day + np.tile([0, 1], 20)
    caught = np.tile([True, False], 20)
    # On an evening the misses of that day are still unknown: 2 stopped of 3 known.
    assert caught_share(caught, day, reported, 20, 2) == pytest.approx(2 / 3)
    assert usual_share(caught, day, reported, (5, 11), 20, 2) == pytest.approx(2 / 3)
    # The reference must not use news that came after the evening.
    assert usual_share(caught, day, reported, (5, 11), 11, 1) == 1.0
    assert np.isnan(caught_share(caught, day, reported, 0, 2))


# --- learning from what was known ---------------------------------------------------------
@pytest.mark.parametrize("labels", RECIPES)
def test_examples_ignore_everything_after_the_evening(history: History, labels: str) -> None:
    evening, recipe = 30, msgspec.convert({"labels": labels}, Recipe)
    later = history.reported_at >= evening * DAY_MS
    blind = replace(history, reported_at=np.where(later, NEVER, history.reported_at))
    seen, expected = examples(history, evening, recipe), examples(blind, evening, recipe)
    assert (history.is_hop & later).any()
    for field in ("rows", "y", "weight", "calibrate"):
        np.testing.assert_array_equal(getattr(seen, field), getattr(expected, field))
    assert history.day[seen.rows].max() <= evening
    assert not (seen.y[seen.rows] == 1)[later[seen.rows]].any()


def test_recipes_treat_recent_payments_as_described(history: History) -> None:
    evening, day = 30, history.day
    known, recent = history.known(evening), (day > evening - 7) & (day <= evening)
    young = (evening * DAY_MS - history.at <= 2 * DAY_MS) & (day <= evening)
    found = {r: examples(history, evening, msgspec.convert({"labels": r}, Recipe)) for r in RECIPES}
    assert not (found["matured"].rows & recent).any()
    np.testing.assert_array_equal(found["early frauds"].rows & recent, known & recent)
    np.testing.assert_array_equal(found["buffer"].rows & young, known & young)
    assert found["delay-corrected"].rows[recent].all()
    # A fraud reported within days stands for others whose report is still on its way.
    weight, share = found["delay-corrected"].weight, arrived_by(history, evening)
    assert weight[known & young].min() > 1 and (weight[~known] == 1).all()
    np.testing.assert_allclose(weight[known], 1 / share[known])


def test_contest_counts_reported_money_once() -> None:
    at = np.arange(6) * 1000 + 9 * DAY_MS  # day 10
    at[5] = 8 * DAY_MS  # the day before the contest
    history = History(
        ids=np.arange(6),
        x=np.zeros((6, len(FEATURES)), dtype=np.float32),
        amount=np.full(6, 1000.0),
        at=at,
        # reported thefts, a mule transfer, one reported too late, an honest one, one too early
        reported_at=np.array([0, 0, 0, 11, 0, 0]) * DAY_MS + at,
        is_hop=np.array([False, False, True, False, False, False]),
    )
    history.reported_at[4] = NEVER
    review = np.array([True, False, False, False, True, False])
    block = np.array([False, True, True, True, False, True])
    result = judge(history, 10, 10, review, block, POLICY)
    theft = 1000 + POLICY.fraud_fixed_cost
    review_friction = POLICY.review_friction_fixed + 1000 * POLICY.review_friction_rate
    block_friction = POLICY.block_friction_fixed + 1000 * POLICY.block_friction_rate
    expected = POLICY.analyst_catch_rate * theft + theft - 2 * POLICY.review_cost
    assert result.net == pytest.approx(expected - review_friction - block_friction)
    assert result.blocks == 3


def test_challenger_must_save_more_without_blocking_far_more() -> None:
    assert challenger_wins(Tally(100, 10), Tally(101, 20))
    assert not challenger_wins(Tally(100, 10), Tally(100, 10))
    assert not challenger_wins(Tally(100, 10), Tally(500, 21))


# --- the registry and the switch ----------------------------------------------------------
@pytest.fixture
def registry(model_dir: Path, tmp_path: Path) -> Registry:
    return Registry(Path(shutil.copytree(model_dir, tmp_path / "registry")))


def smaller(model: Model) -> Model:
    text = model.booster.model_to_string(num_iteration=5)
    return Model(lgb.Booster(model_str=text), model.calibrator)


def test_registry_keeps_every_model_and_refuses_damaged_ones(registry: Registry) -> None:
    first = registry.live_version()
    model = smaller(registry.model(first))
    second = registry.add(model, convert(model.booster), {})
    assert registry.live_version() == first  # stored is not live
    assert registry.add(model, convert(model.booster), {}) == second
    registry.activate(second)
    assert Registry(registry.directory).live_version() == second
    registry.activate(first)
    assert registry.live_version() == first
    (registry.folder(second) / "model.onnx").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="changed"):
        registry.activate(second)
    with pytest.raises(FileNotFoundError):
        registry.activate("unknown")
    assert registry.live_version() == first


def test_model_switches_between_requests(world: World, registry: Registry) -> None:
    """No restart, no failed request, and every answer names the model that gave it."""
    settings = Settings(
        raw_dir=world.raw,
        model_dir=registry.directory,
        policy=ROOT / "configs/decision_policy.yaml",
        model_every_s=0.01,
    )
    first = registry.live_version()
    old = registry.model(first)
    new = smaller(old)
    second = registry.add(new, convert(new.booster), {})
    offline = {first: old.score(world.features[:3000]), second: new.score(world.features[:3000])}
    versions = []
    with TestClient(create_app(Scorer.load(settings), LocalStore(), follow=settings)) as api:
        for i, row in enumerate(world.tables["transactions"].head(3000).iter_rows(named=True)):
            if i == 50:
                (registry.directory / "live.json").write_text('{"version": "unknown"}')
            if i == 100:
                assert api.get("/ready").json()["model_version"] == first
                registry.activate(second)
            answer = api.post("/v1/score", json=row)
            assert answer.status_code == 200
            version = answer.json()["model_version"]
            assert answer.json()["raw_score"] == pytest.approx(offline[version][i], abs=1e-5)
            versions.append(version)
            if version == second and len(versions) > 200:
                break
    assert versions == sorted(versions, key=[first, second].index)
    assert set(versions) == {first, second}


# --- the live retrainer -------------------------------------------------------------------
LIVE_DAY, EVENING = 37, 39


@pytest.fixture
def decided(
    world: World, live: Settings, registry: Registry, history: History, tmp_path: Path
) -> Settings:
    """A system that went live on day 37 and has decided everything until noon on day 40."""
    tx = world.tables["transactions"]
    values = pl.DataFrame({n: world.features[:, i] for i, n in enumerate(FEATURES)})
    keys = tx.select("transaction_id", "event_ts_ms", "amount")
    pl.concat([keys, values], how="horizontal").write_parquet(tmp_path / "features.parquet")
    settings = msgspec.structs.replace(live, model_dir=registry.directory, processed_dir=tmp_path)
    arena = Arena(history, reference_days(SMALL_MODEL)[0], POLICY)
    first = arena.enter(registry.model(registry.live_version()), SMALL_MODEL.calibrate.last_day)
    review = arena.everywhere(first.actions.review)
    block = arena.everywhere(first.actions.block)
    score = np.zeros(len(history.ids))
    score[arena.scored] = first.score
    minutes = history.at // 60_000 - (LIVE_DAY - 1) * 1440
    rows = np.flatnonzero((minutes >= 0) & (minutes < 3 * 1440 + 720))
    payments = list(events_from(tx[rows]))
    decisions = [
        Decision(
            payment=p,
            decision="REVIEW" if review[i] else "BLOCK" if block[i] else "APPROVE",
            fraud_probability=0.0,
            raw_score=float(score[i]),
            expected_cost_egp=0.0,
            review_value_egp=0.0,
            review_price_egp=0.0,
            model_version=registry.live_version(),
            scored_at_ms=p.event_ts_ms,
            frozen=None,
            features=[None if v != v else v for v in world.features[i].tolist()],
        )
        for i, p in zip(rows, payments, strict=True)
    ]
    with psycopg.connect(live.database_url, autocommit=True) as db, db.cursor() as cursor:
        cursor.execute(SCHEMA.encode())
        cursor.executemany(sink.INSERT, sink.rows_for(decisions, sink.Explainer(registry)))
        cursor.executemany(
            b"INSERT INTO fraud_reports VALUES (%s, %s, %s, %s)",
            [
                (i, what, source, datetime.fromtimestamp(ms / 1000, UTC))
                for i, what, source, ms in world.tables["fraud_labels"]
                .select("transaction_id", "fraud_typology", "label_source", "reported_at_ms")
                .iter_rows()
            ],
        )
    return settings


def last_entry(db: psycopg.Connection) -> tuple[object, ...] | None:
    return db.execute(
        b"SELECT action, model_version, learned_until FROM model_log ORDER BY entry_id DESC LIMIT 1"
    ).fetchone()


def test_live_contest_equals_the_backtest(
    decided: Settings, registry: Registry, history: History, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = registry.live_version()
    monkeypatch.setattr(contest, "challenger_wins", lambda *_: False)
    with psycopg.connect(decided.database_url, autocommit=True) as db:
        retrainer = Retrainer(decided, ALWAYS, SMALL_MODEL, db)
        # One payment with a wrong clock does not close the days until then.
        newest = b"(SELECT max(transaction_id) FROM decisions)"
        move = b"UPDATE decisions SET event_ts = event_ts + %s * interval '1 day' WHERE "
        db.execute(move + b"transaction_id = " + newest, (30,))
        assert retrainer.finished_days() == [37, 38, 39]
        db.execute(move + b"transaction_id = " + newest, (-30,))
        found = retrainer.look_at(EVENING)
        assert retrainer.finished_days() == []
        # The Champion stays, and nothing else has changed.
        assert last_entry(db) == ("kept", first, SMALL_MODEL.calibrate.last_day)
        assert registry.live_version() == first
        row = db.execute(b"SELECT share_stopped, usual_share, alarm FROM evenings").fetchone()

    arena = Arena(history, reference_days(SMALL_MODEL)[0], POLICY)
    champion = arena.enter(registry.model(first), SMALL_MODEL.calibrate.last_day)
    until = EVENING - ALWAYS.held_back
    model = train_until(history, until, ALWAYS, SMALL_MODEL, retrainer.trees, 2)
    assert found == arena.compete(champion, arena.enter(model, until), EVENING)
    stopped = arena.everywhere(champion.actions.review | champion.actions.block)
    shares = arena.stopped_shares(stopped, reference_days(SMALL_MODEL), EVENING, ALWAYS.window)
    assert row == (*shares, True)


def test_a_winner_goes_live_and_can_be_put_back(
    decided: Settings,
    registry: Registry,
    history: History,
    world: World,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = registry.live_version()
    monkeypatch.setattr(contest, "challenger_wins", lambda *_: True)
    with psycopg.connect(decided.database_url, autocommit=True) as db:
        retrainer = Retrainer(decided, ALWAYS, SMALL_MODEL, db)
        retrainer.look_at(EVENING)
        second = registry.live_version()
        assert second != first
        assert last_entry(db) == ("promoted", second, EVENING)

        # The review price follows the new model from its first payment on.
        db.execute(b"UPDATE decisions SET model_version = %s WHERE event_ts = "
                   b"(SELECT max(event_ts) FROM decisions)", (second,))  # fmt: skip

        async def price() -> float | None:
            async with await psycopg.AsyncConnection.connect(decided.database_url) as other:
                return await current_price(other, POLICY)

        arena = Arena(history, reference_days(SMALL_MODEL)[0], POLICY)
        winner = arena.enter(registry.model(second), EVENING)
        value, at = arena.review_values(winner), history.at[arena.scored]
        week = (value > 0) & (at >= (EVENING - 7) * DAY_MS) & (at < EVENING * DAY_MS)
        now = db.execute(b"SELECT max(event_ts) FROM decisions").fetchone()
        assert now is not None
        time_of_day = int(now[0].timestamp() * 1000) - world.cfg.start_ms - EVENING * DAY_MS
        used = db.execute(
            b"SELECT count(*) FROM decisions WHERE decision = 'REVIEW' AND event_ts >= "
            b"to_timestamp(%s / 1000.0)", (world.cfg.start_ms + EVENING * DAY_MS,)
        ).fetchone()  # fmt: skip
        assert used is not None
        expected = review_price(
            value[week], at[week] % DAY_MS, time_of_day, POLICY.daily_alert_budget - used[0]
        )
        assert asyncio.run(price()) == pytest.approx(expected)

        # After a crash between the log and the switch, the log wins.
        registry.activate(first)
        Retrainer(decided, ALWAYS, SMALL_MODEL, db)
        assert registry.live_version() == second

        assert roll_back(decided, SMALL_MODEL, db) == first
        assert registry.live_version() == first
        assert last_entry(db) == ("rolled back", first, SMALL_MODEL.calibrate.last_day)
        assert Scorer.load(decided).version == first

        # What a person decided is not undone by the next alarm.
        retrainer = Retrainer(decided, ALWAYS, SMALL_MODEL, db)
        assert retrainer.look_at(EVENING) is None
        assert registry.live_version() == first
        resume(db)
        retrainer.cfg = msgspec.structs.replace(ALWAYS, retry=0)
        assert retrainer.look_at(EVENING) is not None
        assert registry.live_version() == second
