"""Replay the evenings of a world: is there an alarm, is there a better model, does it go live?

`python -m fraud_detection.models.retrain_backtest --seeds 21 22 23 --out reports`

Decisions use only what was reported by each evening. Only the final result reads the full truth.
The rules are in PLAN.md §0.29 and §0.30.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import msgspec
import numpy as np
import polars as pl

from fraud_detection.common.config import load_yaml
from fraud_detection.decisioning.cost_engine import DecisionPolicy
from fraud_detection.features.processor import FEATURES
from fraud_detection.models.compare import paired
from fraud_detection.models.contest import Arena, Contender, Contest, reference_days, train_until
from fraud_detection.models.dataset import day_filter, load_start_ms
from fraud_detection.models.evaluate import daily_alerts, load_frauds
from fraud_detection.models.feature_sets import load_features
from fraud_detection.models.policies import DRIFT_DAY, MIN_GAIN, Actions, Bools, Floats, daily
from fraud_detection.models.retrain import FIRST_DAY, NEVER, History, RetrainConfig
from fraud_detection.models.train_lgbm import Model, ModelConfig

LIVE_FROM, LAST_DAY = 60, 90
LATE_DAY = 83
SCHEDULE = 7
STATIC, ALARM, WEEKLY = "First model for ever", "Retrained on alarm", "Retrained every 7 days"
MAX_EARLY_LOSS = 0.01


class World:
    def __init__(
        self, root: Path, policy: DecisionPolicy, base: ModelConfig, cfg: RetrainConfig
    ) -> None:
        raw, registry = root / "raw", root / "registry" / "tabular"
        start = load_start_ms(raw)
        labels = pl.read_parquet(raw / "fraud_labels.parquet").select(
            "transaction_id",
            "reported_at_ms",
            (pl.col("fraud_typology") == "MULE_HOP").alias("hop"),
        )
        frame = (
            load_features(root / "processed", "tabular")
            .filter(day_filter(start, FIRST_DAY, LAST_DAY))
            .join(labels, on="transaction_id", how="left", maintain_order="left")
        )
        history = History(
            ids=frame["transaction_id"].to_numpy(),
            x=frame.select(FEATURES).to_numpy(),
            amount=frame["amount"].to_numpy().astype(np.float64),
            at=(frame["event_ts_ms"] - start).to_numpy(),
            reported_at=(frame["reported_at_ms"] - start).fill_null(NEVER).to_numpy(),
            is_hop=frame["hop"].fill_null(False).to_numpy(),
        )
        self.root, self.base, self.cfg = root, base, cfg
        self.reference = reference_days(base)
        self.arena = Arena(history, self.reference[0], policy)
        self.trees = int(json.loads((registry / "metadata.json").read_text())["trees"])
        self.first = self.arena.enter(Model.load(registry), base.calibrate.last_day)

    def trained(self, day: int) -> Contender:
        """Kept on disk, because both ways of retraining often need the same model."""
        recipe = self.cfg.recipe
        name = f"{recipe.labels}-x{recipe.recent_weight:g}-day-{day}".replace(" ", "-")
        path = self.root / "retrained" / name
        if not (path / "calibrator.json").exists():
            train_until(
                self.arena.history, day, self.cfg, self.base, self.trees, self.cfg.threads
            ).save(path)
        return self.arena.enter(Model.load(path), day)


@dataclass
class Run:
    live: list[tuple[int, Contender]]  # first day of service, model
    alarms: list[int] = field(default_factory=list)
    contests: list[Contest] = field(default_factory=list)

    def in_service(self, arena: Arena) -> tuple[Actions, Floats]:
        """What was really done: each day by the model in service, and its scores."""
        day = arena.day[arena.scored]
        _, first = self.live[0]
        review, block = first.actions.review.copy(), first.actions.block.copy()
        score = first.score.copy()
        for since, model in self.live[1:]:
            later = day >= since
            review[later] = model.actions.review[later]
            block[later] = model.actions.block[later]
            score[later] = model.score[later]
        return Actions(review, block), score


def replay(world: World, schedule: int | None = None) -> Run:
    """Retrain on alarm, or with a `schedule` every so many days whatever the alarm says."""
    cfg, arena = world.cfg, world.arena
    run = Run([(LIVE_FROM, world.first)])
    last_contest = LIVE_FROM - cfg.retry
    for evening in range(LIVE_FROM, LAST_DAY):
        actions, _ = run.in_service(arena)
        stopped = arena.everywhere(actions.review | actions.block)
        now, usual = arena.stopped_shares(stopped, world.reference, evening, cfg.window)
        alarm = now < (1 - cfg.drop) * usual
        if alarm:
            run.alarms.append(evening)
        champion = run.live[-1][1]
        if schedule is None:
            due = alarm and evening - last_contest >= cfg.retry
        else:
            due = (evening - LIVE_FROM + 1) % schedule == 0
        # A champion must not be judged on days it learned from, nor against its own equal.
        if not due or evening - champion.learned_until <= cfg.held_back:
            continue
        last_contest = evening
        contest = arena.compete(champion, world.trained(evening - cfg.held_back), evening)
        run.contests.append(contest)
        if contest.challenger_wins:
            run.live.append((evening + 1, world.trained(evening)))
    return run


class Result(msgspec.Struct, frozen=True):
    """One arm in one world. The numbers of days 60-90 come one per day."""

    net: list[float]
    victims_only: list[float]
    reviews: list[float]
    blocks: list[float]
    honest_blocks: list[float]
    frauds: list[float]
    frauds_in_top_100: list[float]
    alarms: list[int]
    contests: list[Contest]


def judge_run(world: World, run: Run, frauds: pl.DataFrame) -> Result:
    """The full truth is used here and nowhere before."""
    arena = world.arena
    actions, score = run.in_service(arena)
    payments = arena.payments(score, score)
    d = daily(payments, actions, frauds, arena.policy)
    fraud = np.isin(payments.ids, frauds["transaction_id"].to_numpy())
    tested = payments.day >= 0
    top = np.zeros(len(fraud), dtype=bool)
    budget = arena.policy.daily_alert_budget
    top[tested] = daily_alerts(payments.day[tested], score[tested], budget)

    def days(values: Any) -> list[float]:
        return [float(v) for v in values[LIVE_FROM - arena.first_day :]]

    def count(rows: Bools) -> list[float]:
        return days(np.bincount(payments.day[rows & tested], minlength=len(d.net)))

    return Result(
        net=days(d.net),
        victims_only=days(d.victims),
        reviews=days(d.reviews),
        blocks=days(d.blocks),
        honest_blocks=days(d.honest_blocks),
        frauds=count(fraud),
        frauds_in_top_100=count(fraud & top),
        alarms=run.alarms,
        contests=run.contests,
    )


type Arms = dict[str, Result]


def play(root: Path, cfg: RetrainConfig) -> Arms:
    world = World(
        root,
        load_yaml("configs/decision_policy.yaml", DecisionPolicy),
        load_yaml("configs/model.yaml", ModelConfig),
        cfg,
    )
    runs = {
        STATIC: Run([(LIVE_FROM, world.first)]),
        ALARM: replay(world),
        WEEKLY: replay(world, SCHEDULE),
    }
    frauds = load_frauds(root / "raw")
    return {arm: judge_run(world, run, frauds) for arm, run in runs.items()}


# --- report -------------------------------------------------------------------------------
def mean(values: list[float], first: int, last: int) -> float:
    return float(np.mean(values[first - LIVE_FROM : last - LIVE_FROM + 1]))


def recall(r: Result, first: int, last: int) -> float:
    return mean(r.frauds_in_top_100, first, last) / mean(r.frauds, first, last)


MEASURES: dict[str, Callable[[Result], float]] = {
    "Net, days 75-90": lambda r: mean(r.net, DRIFT_DAY, LAST_DAY),
    "Net, days 83-90": lambda r: mean(r.net, LATE_DAY, LAST_DAY),
    "Net, days 60-74": lambda r: mean(r.net, LIVE_FROM, DRIFT_DAY - 1),
    "Net, victims only, days 75-90": lambda r: mean(r.victims_only, DRIFT_DAY, LAST_DAY),
    "Honest payments blocked, days 75-90": lambda r: mean(r.honest_blocks, DRIFT_DAY, LAST_DAY),
    "Reviews, days 75-90": lambda r: mean(r.reviews, DRIFT_DAY, LAST_DAY),
    "Recall at 100, days 75-90 (%)": lambda r: 100 * recall(r, DRIFT_DAY, LAST_DAY),
    "Recall at 100, days 83-90 (%)": lambda r: 100 * recall(r, LATE_DAY, LAST_DAY),
}
PRIMARY, EARLY, VICTIMS = (list(MEASURES)[i] for i in (0, 2, 3))


def difference(
    results: dict[str, Arms], a: str, b: str, measure: str
) -> tuple[float, float, float]:
    of = MEASURES[measure]
    return paired([of(w[a]) for w in results.values()], [of(w[b]) for w in results.values()])


def average(results: dict[str, Arms], arm: str, measure: str) -> float:
    return float(np.mean([MEASURES[measure](w[arm]) for w in results.values()]))


def verdict(results: dict[str, Arms]) -> tuple[bool, str]:
    """The rule of PLAN.md §0.29."""
    gain, low, _ = difference(results, ALARM, STATIC, PRIMARY)
    share = gain / average(results, STATIC, PRIMARY)
    early = difference(results, ALARM, STATIC, EARLY)[0] / average(results, STATIC, EARLY)
    victims = difference(results, ALARM, STATIC, VICTIMS)[0]
    checks = {
        f"the interval of the primary gain is above zero (it starts at {low:+,.0f} EGP)": low > 0,
        f"the gain is at least {MIN_GAIN:.0%} of what the first model saves ({share:+.1%})": share
        >= MIN_GAIN,
        f"days 60-74 lose no more than {MAX_EARLY_LOSS:.0%} ({early:+.2%})": early
        >= -MAX_EARLY_LOSS,
        f"victims' money alone does not fall ({victims:+,.0f} EGP)": victims >= 0,
    }
    lines = [
        f"{i}. {text}: {'yes' if ok else 'no'}" for i, (text, ok) in enumerate(checks.items(), 1)
    ]
    return all(checks.values()), "\n".join(lines)


def render(results: dict[str, Arms], cfg: RetrainConfig) -> str:
    arms = [STATIC, ALARM, WEEKLY]
    lines = [
        "# Phase 5: retraining after the tactic change",
        "",
        "Generated by `make retraining`; do not edit by hand. Simulator v1, seeds "
        f"{', '.join(results)}. The rules and the settings were fixed beforehand in PLAN.md §0.29 "
        "and §0.30, and these worlds were scored once. The data is synthetic, the costs are "
        "assumptions, and there is only one kind of drift, on day 75.",
        "",
        "Averages per day over the worlds; net is EGP saved after costs.",
        "",
        "| | " + " | ".join(arms) + " |",
        "| :--- |" + " ---: |" * len(arms),
    ]
    for m in MEASURES:
        style = ".1f" if "%" in m or "Honest" in m else ",.0f"
        lines.append(
            f"| {m} | " + " | ".join(f"{average(results, a, m):{style}}" for a in arms) + " |"
        )
    pairs = [(ALARM, STATIC), (WEEKLY, STATIC), (ALARM, WEEKLY)]
    lines += [
        "",
        "Paired difference over the worlds, with a 95% t-interval:",
        "",
        "| | " + " | ".join(f"{a} minus {b[0].lower() + b[1:]}" for a, b in pairs) + " |",
        "| :--- |" + " ---: |" * len(pairs),
    ]
    for m in MEASURES:
        style = "+.1f" if "%" in m or "Honest" in m else "+,.0f"
        cells = []
        for a, b in pairs:
            middle, low, high = difference(results, a, b, m)
            cells.append(f"{middle:{style}} [{low:{style}}, {high:{style}}]")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    keep, checks = verdict(results)
    lines += ["", "## Does retraining stay switched on?", "", checks, ""]
    lines += [f"**{'Yes' if keep else 'No, the alarm only informs people'}.**", ""]
    lines += [
        "## Each world, retraining on alarm",
        "",
        "| Seed | False alarms, days 60-74 | First alarm | Contests | Won by the Challenger | "
        "Net, days 75-90: first model | retrained |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for seed, world in results.items():
        r = world[ALARM]
        real = [e for e in r.alarms if e >= DRIFT_DAY]
        lines.append(
            f"| {seed} | {len(r.alarms) - len(real)} | {f'day {real[0]}' if real else 'none'} | "
            f"{len(r.contests)} | {sum(c.challenger_wins for c in r.contests)} | "
            f"{MEASURES[PRIMARY](world[STATIC]):,.0f} | {MEASURES[PRIMARY](r):,.0f} |"
        )
    lines += [
        "",
        f"An alarm means that fewer than {1 - cfg.drop:.0%} of the usual share of reported frauds "
        f"was stopped over the last {cfg.window} days. It is read in the evening; a new model "
        "serves from the next day.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--root", type=Path, default=Path("data/seeds"))
    parser.add_argument("--config", type=Path, default=Path("configs/retrain.yaml"))
    parser.add_argument("--workers", type=int, default=5, help="worlds at the same time, 1 GB each")
    parser.add_argument("--threads", type=int, default=3, help="of each; the result is the same")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    cfg = msgspec.structs.replace(load_yaml(args.config, RetrainConfig), threads=args.threads)
    # Polars runs threads, so workers must start fresh instead of forking.
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        jobs = {s: pool.submit(play, args.root / str(s), cfg) for s in args.seeds}
        results = {str(s): job.result() for s, job in jobs.items()}
    text = render(results, cfg)
    print(text)
    if args.out:
        (args.out / "phase5_retraining.md").write_text(text, encoding="utf-8")
        raw = msgspec.json.format(msgspec.json.encode(results), indent=1)
        (args.out / "phase5_retraining.json").write_bytes(raw + b"\n")


if __name__ == "__main__":
    main()
