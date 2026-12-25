"""Look at every finished day. On an alarm, train a Challenger and let it try to win.

`python -m fraud_detection.stream.retrainer`            keep watching
`python -m fraud_detection.stream.retrainer rollback`   put the previous model back and pause
`python -m fraud_detection.stream.retrainer resume`     let the contests decide again

The rules are those of the backtest (PLAN.md §0.29 and §0.30). PostgreSQL holds what was decided
and why; the registry only names the live model and is corrected from the log after a crash.
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import psycopg
from numpy.typing import NDArray
from prometheus_client import Gauge

from fraud_detection.common.config import load_yaml
from fraud_detection.common.settings import Settings
from fraud_detection.decisioning.cost_engine import DecisionPolicy
from fraud_detection.features.processor import FEATURES
from fraud_detection.models.contest import Arena, Contender, Contest, reference_days, train_until
from fraud_detection.models.dataset import DAY_MS, day_filter, day_start_ms, load_start_ms
from fraud_detection.models.export_onnx import MAX_DIFFERENCE, convert, largest_difference
from fraud_detection.models.feature_sets import load_features
from fraud_detection.models.registry import Registry
from fraud_detection.models.retrain import FIRST_DAY, NEVER, History, RetrainConfig
from fraud_detection.models.train_lgbm import Model, ModelConfig
from fraud_detection.monitoring.drift import Reference
from fraud_detection.monitoring.metrics import LAST_ROUND, serve_metrics
from fraud_detection.stream.schema import SCHEMA

log = logging.getLogger(__name__)
SETTLE_MS = 5 * 60_000  # wait this long after midnight, on the clock of the payments
# A day is over when this many payments were made after it. One payment with a wrong clock must not
# close days that are still to come.
WITNESSES = 20
FIRST = b"""
SELECT (extract(epoch FROM min(event_ts)) * 1000)::bigint
FROM decisions WHERE feature_values IS NOT NULL"""
CLOCK = b"""
SELECT (extract(epoch FROM event_ts) * 1000)::bigint
FROM decisions WHERE feature_values IS NOT NULL
ORDER BY event_ts DESC OFFSET %s LIMIT 1"""
DECIDED = b"""
SELECT transaction_id, (extract(epoch FROM event_ts) * 1000)::bigint, amount::float8,
       decision <> 'APPROVE', feature_values
FROM decisions
WHERE feature_values IS NOT NULL
  AND event_ts >= to_timestamp(%s / 1000.0) AND event_ts < to_timestamp(%s / 1000.0)
ORDER BY event_ts, transaction_id"""
# What customers report and what analysts confirm. The earliest news of a payment counts.
REPORTED = b"""
SELECT DISTINCT ON (transaction_id) transaction_id,
       (extract(epoch FROM reported_at) * 1000)::bigint, typology = 'MULE_HOP'
FROM (SELECT transaction_id, reported_at, typology FROM fraud_reports
      UNION ALL
      SELECT transaction_id, reported_at, typology FROM current_labels WHERE is_fraud) known
ORDER BY transaction_id, reported_at"""
ALARM = Gauge("fraud_tactics_alarm", "1 while fewer reported frauds are stopped than usual.")
LAST_ENTRY = b"""
SELECT model_version, learned_until FROM model_log
WHERE action <> 'kept' ORDER BY entry_id DESC LIMIT 1"""


@dataclass(frozen=True)
class Day:
    """The payments of one day, with what was done about them."""

    ids: NDArray[np.int64]
    at: NDArray[np.int64]
    amount: NDArray[np.float64]
    stopped: NDArray[np.bool_]
    x: NDArray[np.float32]


class Retrainer:
    def __init__(
        self,
        settings: Settings,
        cfg: RetrainConfig,
        base: ModelConfig,
        db: psycopg.Connection,
    ) -> None:
        self.cfg, self.base, self.db = cfg, base, db
        self.registry = Registry(settings.model_dir)
        self.policy = load_yaml(settings.policy, DecisionPolicy)
        self.start = load_start_ms(settings.raw_dir)
        self.reference = reference_days(base)
        metadata = json.loads((settings.model_dir / "metadata.json").read_text())
        self.trees = int(metadata["trees"])
        # Before this system went live, the features come from the offline replay.
        before = load_features(settings.processed_dir, "tabular")
        self._before = before.filter(day_filter(self.start, FIRST_DAY, 10_000))
        self._days: list[Day] = []  # since then, exactly what the live model saw
        db.execute(SCHEMA.encode())
        self._reconcile()
        last = db.execute(b"SELECT alarm FROM evenings ORDER BY day DESC LIMIT 1").fetchone()
        ALARM.set(last is not None and last[0])

    def _reconcile(self) -> None:
        entry = self.db.execute(LAST_ENTRY).fetchone()
        if entry is not None and entry[0] != self.registry.live_version():
            log.warning("the log says model %s is live; activating it", entry[0])
            self.registry.activate(entry[0])

    # --- what is known --------------------------------------------------------------------
    def finished_days(self) -> list[int]:
        """Days that are over and were not looked at yet."""
        clock = self.db.execute(CLOCK, (WITNESSES - 1,)).fetchone()
        if clock is None:
            return []
        first = self._live_since()
        today = (clock[0] - self.start - SETTLE_MS) // DAY_MS + 1
        done = self.db.execute(b"SELECT max(day) FROM evenings").fetchone()
        seen = done[0] if done is not None and done[0] is not None else first // DAY_MS
        return list(range(seen + 1, today))

    def _live_since(self) -> int:
        """When the first payment was decided here, in ms since day 1."""
        row = self.db.execute(FIRST).fetchone()
        assert row is not None and row[0] is not None, "nothing was decided yet"
        return int(row[0]) - self.start

    def _read_until(self, evening: int, live_from: int) -> None:
        first = live_from // DAY_MS + 1
        for day in range(first + len(self._days), evening + 1):
            bounds = (day_start_ms(self.start, day), day_start_ms(self.start, day + 1))
            rows = self.db.execute(DECIDED, bounds, binary=True).fetchall()
            self._days.append(
                Day(
                    ids=np.array([r[0] for r in rows], dtype=np.int64),
                    at=np.array([r[1] for r in rows], dtype=np.int64) - self.start,
                    amount=np.array([r[2] for r in rows], dtype=np.float64),
                    stopped=np.array([r[3] for r in rows], dtype=bool),
                    x=np.array([r[4] for r in rows], dtype=np.float32).reshape(-1, len(FEATURES)),
                )
            )

    def arena(self, evening: int) -> tuple[Arena, NDArray[np.bool_], NDArray[np.bool_]]:
        """Everything up to that evening, what was stopped, and which payments this system saw."""
        live_from = self._live_since()
        self._read_until(evening, live_from)
        before = self._before.filter(pl.col("event_ts_ms") < self.start + live_from)
        n = len(before)
        ids = np.concatenate([before["transaction_id"].to_numpy(), *(d.ids for d in self._days)])
        reports = self.db.execute(REPORTED).fetchall()
        schema = {"id": pl.Int64, "at": pl.Int64, "hop": pl.Boolean}
        frame = pl.DataFrame({"id": ids}).join(
            pl.DataFrame(reports, schema=schema, orient="row"),
            on="id",
            how="left",
            maintain_order="left",
        )
        history = History(
            ids=ids,
            x=np.concatenate([before.select(FEATURES).to_numpy(), *(d.x for d in self._days)]),
            amount=np.concatenate(
                [before["amount"].to_numpy().astype(np.float64), *(d.amount for d in self._days)]
            ),
            at=np.concatenate(
                [before["event_ts_ms"].to_numpy() - self.start, *(d.at for d in self._days)]
            ),
            reported_at=(frame["at"] - self.start).fill_null(NEVER).to_numpy(),
            is_hop=frame["hop"].fill_null(False).to_numpy(),
        )
        live = np.arange(len(ids)) >= n
        stopped = np.concatenate([np.zeros(n, dtype=bool), *(d.stopped for d in self._days)])
        return Arena(history, self.reference[0], self.policy), stopped, live

    # --- one evening ----------------------------------------------------------------------
    def look_at(self, evening: int) -> Contest | None:
        """Check the day. Returns the contest if there was one."""
        arena, stopped, live = self.arena(evening)
        version, learned_until = self.champion()
        # Days before this system was live count as decided by the first model.
        first = arena.enter(self._first_model(), self.base.calibrate.last_day)
        replayed = arena.everywhere(first.actions.review | first.actions.block)
        stopped = np.where(live, stopped, replayed)
        now, usual = arena.stopped_shares(stopped, self.reference, evening, self.cfg.window)
        alarm = now < (1 - self.cfg.drop) * usual
        reference = (arena.day[arena.scored] >= self.reference[0]) & (
            arena.day[arena.scored] <= self.reference[1]
        )
        psi = Reference(first.score[reference]).psi(first.score[arena.day[arena.scored] == evening])
        contest = None
        if alarm:
            text = "day %d: %.0f%% of the frauds reported lately were stopped, usually %.0f%%"
            log.warning(text, evening, 100 * now, 100 * usual)
        if alarm and self._due(evening, learned_until):
            champion = arena.enter(self.registry.model(version), learned_until)
            contest = self._contest(arena, champion, version, evening)
        self.db.execute(
            b"INSERT INTO evenings (day, ended_at, share_stopped, usual_share, alarm_below, alarm, "
            b"score_psi) VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT (day) DO NOTHING",
            (
                evening, datetime.fromtimestamp(day_start_ms(self.start, evening + 1) / 1000, UTC),
                _known(now), _known(usual), _known((1 - self.cfg.drop) * usual), bool(alarm),
                _known(psi),
            ),
        )  # fmt: skip
        ALARM.set(alarm)
        return contest

    def champion(self) -> tuple[str, int]:
        entry = self.db.execute(LAST_ENTRY).fetchone()
        if entry is None:
            return self.registry.live_version(), self.base.calibrate.last_day
        return entry[0], entry[1]

    def _first_model(self) -> Model:
        return Model.load(self.registry.directory)

    def _due(self, evening: int, learned_until: int) -> bool:
        newest = self.db.execute(
            b"SELECT action FROM model_log ORDER BY entry_id DESC LIMIT 1"
        ).fetchone()
        if newest is not None and newest[0] == "rolled back":
            log.warning("a person put this model back; no contest until `retrainer resume`")
            return False
        last = self.db.execute(b"SELECT max(day) FROM model_log").fetchone()
        rested = last is None or last[0] is None or evening - int(last[0]) >= self.cfg.retry
        # A champion must not be judged on days it learned from, nor against its own equal.
        return rested and evening - learned_until > self.cfg.held_back

    def _contest(self, arena: Arena, champion: Contender, version: str, evening: int) -> Contest:
        started = time.perf_counter()
        known_until = evening - self.cfg.held_back
        challenger = arena.enter(self._train(arena.history, known_until), known_until)
        contest = arena.compete(champion, challenger, evening)
        learned_until = champion.learned_until
        if contest.challenger_wins:
            version, learned_until = self._prepare(arena, evening), evening
        entry: tuple[Any, ...] = (
            evening, "promoted" if contest.challenger_wins else "kept", version, learned_until,
            contest.champion.net, contest.challenger.net, contest.champion.blocks,
            contest.challenger.blocks,
        )  # fmt: skip
        self.db.execute(
            b"INSERT INTO model_log (day, action, model_version, learned_until, champion_net, "
            b"challenger_net, champion_blocks, challenger_blocks) "
            b"VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
            entry,
        )
        if contest.challenger_wins:
            self.registry.activate(version)
        log.warning(
            "day %d: %s, model %s. On the last %d days the Champion saved %.0f EGP and the "
            "Challenger %.0f (%.0f s)", evening, entry[1], version, self.cfg.held_back,
            contest.champion.net, contest.challenger.net, time.perf_counter() - started,
        )  # fmt: skip
        return contest

    def _train(self, history: History, until: int) -> Model:
        return train_until(history, until, self.cfg, self.base, self.trees, self.cfg.threads)

    def _prepare(self, arena: Arena, evening: int) -> str:
        """The winning recipe, trained with all days, stored but not yet in service."""
        history = arena.history
        model = self._train(history, evening)
        onnx = convert(model.booster)
        difference = largest_difference(model.booster, onnx, history.x[arena.scored])
        if difference > MAX_DIFFERENCE:
            raise RuntimeError(f"ONNX differs from LightGBM by {difference:.1e}")
        known = history.known(evening)
        metadata = {
            "trees": self.trees,
            "learned_until_day": evening,
            "known_frauds": int(known.sum()),
        }
        version = self.registry.add(model, onnx, metadata)
        contender = arena.enter(model, evening)
        value = arena.review_values(contender)
        ids, at = history.ids[arena.scored], history.at[arena.scored]
        recent = (value > 0) & (at >= (evening - 7) * DAY_MS)
        rows = [
            (version, int(i), datetime.fromtimestamp((self.start + int(t)) / 1000, UTC), float(v))
            for i, t, v in zip(ids[recent], at[recent], value[recent], strict=True)
        ]
        with self.db.transaction(), self.db.cursor() as cursor:
            cursor.executemany(
                b"INSERT INTO rescored (model_version, transaction_id, event_ts, review_value_egp) "
                b"VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
                rows,
            )
            # The price does not learn from payments that a freeze decided.
            cursor.execute(
                b"DELETE FROM rescored r USING decisions d WHERE r.model_version = %s "
                b"AND d.transaction_id = r.transaction_id AND d.frozen IS NOT NULL",
                (version,),
            )
        return version


def _known(value: float) -> float | None:
    return None if np.isnan(value) else float(value)


def roll_back(settings: Settings, base: ModelConfig, db: psycopg.Connection) -> str:
    """Put the model before the current one back into service."""
    db.execute(SCHEMA.encode())
    registry = Registry(settings.model_dir)
    entries = db.execute(
        b"SELECT model_version, learned_until FROM model_log WHERE action <> 'kept' "
        b"ORDER BY entry_id DESC"
    ).fetchall()
    first = (Registry(settings.model_dir).first_version(), base.calibrate.last_day)
    live = registry.live_version()
    earlier = [e for e in [*entries, first] if e[0] != live]
    if not earlier:
        raise SystemExit("there is no earlier model")
    version, learned_until = earlier[0]
    db.execute(
        b"INSERT INTO model_log (action, model_version, learned_until) "
        b"VALUES ('rolled back', %s, %s)",
        (version, learned_until),
    )
    registry.activate(version)
    return str(version)


def resume(db: psycopg.Connection) -> None:
    """End the pause that a rollback started. The model in service stays."""
    entry = db.execute(LAST_ENTRY).fetchone()
    if entry is None:
        raise SystemExit("nothing was rolled back")
    db.execute(
        b"INSERT INTO model_log (action, model_version, learned_until) VALUES ('resumed', %s, %s)",
        entry,
    )


def run(settings: Settings, cfg: RetrainConfig, base: ModelConfig, stop: threading.Event) -> None:
    with psycopg.connect(settings.database_url, autocommit=True) as db:
        retrainer = Retrainer(settings, cfg, base, db)
        while not stop.wait(settings.retrain_every_s):
            LAST_ROUND.labels("retrainer").set_to_current_time()
            for evening in retrainer.finished_days():
                if stop.is_set():
                    return
                retrainer.look_at(evening)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", nargs="?", default="watch", choices=["watch", "rollback", "resume"]
    )
    parser.add_argument("--config", type=Path, default=Path("configs/retrain.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model.yaml"))
    args = parser.parse_args()
    settings = Settings.from_env()
    base = load_yaml(args.model_config, ModelConfig)
    if args.command != "watch":
        with psycopg.connect(settings.database_url, autocommit=True) as db:
            if args.command == "resume":
                resume(db)
                print("contests decide again")
            else:
                print(f"model {roll_back(settings, base, db)} is live and stays until `resume`")
        return
    serve_metrics(settings)
    stop = threading.Event()
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: stop.set())
    run(settings, load_yaml(args.config, RetrainConfig), base, stop)


if __name__ == "__main__":
    main()
