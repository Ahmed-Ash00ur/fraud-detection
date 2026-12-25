"""Are the probabilities right, and what does each review budget save (PLAN.md §0.34)?

`python -m fraud_detection.models.measures --out reports`

This describes the system that is served. Nothing is chosen with it.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import msgspec
import numpy as np
import polars as pl

from fraud_detection.common.config import load_yaml
from fraud_detection.decisioning.budget import LOOKBACK_DAYS
from fraud_detection.decisioning.cost_engine import DecisionPolicy, expected_costs
from fraud_detection.features.processor import FEATURES
from fraud_detection.models.compare import paired
from fraud_detection.models.contest import POLICY
from fraud_detection.models.dataset import (
    DAY_MS,
    day_filter,
    day_start_ms,
    known_fraud_ids,
    load_start_ms,
)
from fraud_detection.models.evaluate import load_frauds
from fraud_detection.models.feature_sets import load_features
from fraud_detection.models.policies import (
    CONFIRMATION,
    DRIFT_DAY,
    Actions,
    Bools,
    Floats,
    Payments,
    choose,
    daily,
)
from fraud_detection.models.train_lgbm import Calibrator, Model
from fraud_detection.monitoring.drift import Reference

EDGES = (0.001, 0.005, 0.02, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80)
BUDGETS = (0, 25, 50, 100, 250, 500, 1000)
USUAL = (53, 59)
FOREVER = 2**62
PERIODS = {"Days 60-74": (60, DRIFT_DAY - 1), "Days 75-90, tactics changed": (DRIFT_DAY, 90)}


class Bin(msgspec.Struct, frozen=True):
    payments: int
    predicted: float  # sum of the probabilities
    frauds: int
    reported: int  # frauds that somebody reported, sooner or later


class Quality(msgspec.Struct, frozen=True):
    """One world, one period."""

    bins: list[Bin]
    brier: float
    brier_reported: float


class Budget(msgspec.Struct, frozen=True):
    """Averages per day."""

    net: float  # each stolen pound counted once
    alone: float  # each payment counted on its own, which is what the policy minimises
    reviews: float
    honest_blocks: float


class World(msgspec.Struct, frozen=True):
    quality: dict[str, Quality]
    budgets: dict[int, Budget]
    hindsight: Budget  # the usual budget, with probabilities corrected by the truth


class Measures(msgspec.Struct, frozen=True):
    worlds: dict[str, World]
    psi: dict[str, list[float]]  # by world, days 60 to 90


def quality(probability: Floats, fraud: Bools, reported: Bools) -> Quality:
    place = np.searchsorted(EDGES, probability, side="right")
    n = len(EDGES) + 1
    columns = [
        np.bincount(place, weights=w, minlength=n)
        for w in (np.ones(len(place)), probability, fraud, reported)
    ]
    return Quality(
        bins=[Bin(int(a), float(b), int(c), int(d)) for a, b, c, d in zip(*columns, strict=True)],
        brier=float(np.mean((probability - fraud) ** 2)),
        brier_reported=float(np.mean((probability - reported) ** 2)),
    )


def corrected(p: Payments, fraud: Bools) -> Payments:
    """The same payments with the probabilities that the truth would have given their scores.

    The seven days of history before the test take the curve of the first period.
    """
    probability = np.empty(len(p.score))
    split = DRIFT_DAY - CONFIRMATION[0]
    for period, test in (
        (p.day < split, (p.day >= 0) & (p.day < split)),
        (p.day >= split, p.day >= split),
    ):
        curve = Calibrator.fit(p.score[test], fraud[test].astype(np.int8))
        probability[period] = curve(p.score[period])
    return msgspec.structs.replace(p, probability=probability)


def saved_alone(p: Payments, actions: Actions, fraud: Bools, policy: DecisionPolicy) -> float:
    """EGP saved when stolen money counts again each time it moves."""
    tested = p.day >= 0
    costs = expected_costs(policy, fraud[tested].astype(np.float64), p.amount[tested])
    review, block = actions.review[tested], actions.block[tested]
    paid = np.where(review, costs["REVIEW"], np.where(block, costs["BLOCK"], costs["APPROVE"]))
    return float((costs["APPROVE"] - paid).sum())


def measure_world(root: Path, policy: DecisionPolicy) -> World:
    raw, (first, last) = root / "raw", CONFIRMATION
    start = load_start_ms(raw)
    frame = load_features(root / "processed", "tabular").filter(
        day_filter(start, first - LOOKBACK_DAYS, last)
    )
    since = frame["event_ts_ms"].to_numpy() - day_start_ms(start, first)
    model = Model.load(root / "registry/tabular")
    score = model.score(frame.select(FEATURES).to_numpy())
    p = Payments(
        ids=frame["transaction_id"].to_numpy(),
        day=since // DAY_MS,
        time_of_day=since % DAY_MS,
        amount=frame["amount"].to_numpy(),
        score=score,
        probability=model.calibrator(score),
    )
    frauds = load_frauds(raw)
    fraud = np.isin(p.ids, frauds["transaction_id"].to_numpy())
    labels = pl.read_parquet(raw / "fraud_labels.parquet")
    reported = fraud & np.isin(p.ids, known_fraud_ids(labels, FOREVER).to_numpy())

    def saved(payments: Payments, budget: int) -> Budget:
        allowed = msgspec.structs.replace(policy, daily_alert_budget=budget)
        actions = choose(payments, allowed, POLICY)
        d = daily(payments, actions, frauds, allowed)
        return Budget(
            net=float(d.net.mean()),
            alone=saved_alone(payments, actions, fraud, allowed) / len(d.net),
            reviews=float(d.reviews.mean()),
            honest_blocks=float(d.honest_blocks.mean()),
        )

    qualities = {}
    for name, (lo, hi) in PERIODS.items():
        days = (p.day >= lo - first) & (p.day <= hi - first)
        qualities[name] = quality(p.probability[days], fraud[days], reported[days])
    return World(
        quality=qualities,
        budgets={b: saved(p, b) for b in BUDGETS},
        hindsight=saved(corrected(p, fraud), policy.daily_alert_budget),
    )


def score_drift(root: Path) -> list[float]:
    """PSI of the first model's scores on each day of the test."""
    start = load_start_ms(root / "raw")
    frame = load_features(root / "processed", "tabular").filter(
        day_filter(start, USUAL[0], CONFIRMATION[1])
    )
    day = ((frame["event_ts_ms"] - start) // DAY_MS + 1).to_numpy()
    score = Model.load(root / "registry/tabular").score(frame.select(FEATURES).to_numpy())
    usual = Reference(score[day <= USUAL[1]])
    return [usual.psi(score[day == d]) for d in range(CONFIRMATION[0], CONFIRMATION[1] + 1)]


# --- report -------------------------------------------------------------------------------
class Pooled(msgspec.Struct, frozen=True):
    """One period over all worlds."""

    bins: list[Bin]
    skill: float  # 1 is perfect, 0 is no better than always predicting the true share of fraud
    skill_reported: float
    brier: float


def pooled(worlds: dict[str, World], period: str) -> Pooled:
    parts = [w.quality[period] for w in worlds.values()]
    bins = [
        Bin(
            sum(b.payments for b in same),
            sum(b.predicted for b in same),
            sum(b.frauds for b in same),
            sum(b.reported for b in same),
        )
        for same in zip(*(q.bins for q in parts), strict=True)
    ]
    sizes = [sum(b.payments for b in q.bins) for q in parts]
    total = sum(sizes)

    def skill(brier: float, positives: int) -> float:
        share = positives / total
        return 1 - brier / (share * (1 - share))

    brier = sum(q.brier * n for q, n in zip(parts, sizes, strict=True)) / total
    against_reported = sum(q.brier_reported * n for q, n in zip(parts, sizes, strict=True)) / total
    return Pooled(
        bins=bins,
        skill=skill(brier, sum(b.frauds for b in bins)),
        skill_reported=skill(against_reported, sum(b.reported for b in bins)),
        brier=brier,
    )


ROWS = {
    "Net saved, each stolen pound once, EGP": "net",
    "Net saved, each payment on its own, EGP": "alone",
    "Honest payments blocked": "honest_blocks",
}


def span(i: int) -> str:
    low, high = (0.0, *EDGES)[i], (*EDGES, 1.0)[i]
    return f"{low * 100:g}-{high * 100:g}%"


def render(m: Measures, usual_budget: int) -> str:
    worlds = m.worlds
    lines = [
        "# Probabilities and review budget",
        "",
        "Generated by `make measures`; do not edit by hand. Simulator v1, the model that is "
        f"served, seeds {', '.join(worlds)}. What is measured was fixed beforehand in PLAN.md "
        "§0.34. These worlds were used before, so nothing is chosen with these numbers. The data "
        "is synthetic and the costs are assumptions.",
        "",
        "## Are the probabilities right?",
    ]
    for period in PERIODS:
        q = pooled(worlds, period)
        predicted = sum(b.predicted for b in q.bins)
        frauds, reported = (sum(getattr(b, f) for b in q.bins) for f in ("frauds", "reported"))
        lines += [
            "",
            f"### {period}",
            "",
            "| Predicted | Payments | Mean prediction | Really fraud | Fraud and reported |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
        for i, b in enumerate(q.bins):
            if b.payments:
                cells = (b.predicted, b.frauds, b.reported)
                shares = " | ".join(f"{100 * c / b.payments:.2f}%" for c in cells)
                lines.append(f"| {span(i)} | {b.payments:,} | {shares} |")
        lines += [
            "",
            f"All probabilities add up to {predicted:,.0f} frauds. There were {frauds:,} "
            f"({predicted / frauds:.0%}), and {reported:,} of them were ever reported "
            f"({predicted / reported:.0%}). Brier score {q.brier:.5f}; skill against always "
            f"predicting the true share {q.skill:.2f}, and {q.skill_reported:.2f} when only "
            "reported frauds count.",
        ]
    usual = [w.budgets[usual_budget].net for w in worlds.values()]
    arms = [[w.budgets[usual_budget] for w in worlds.values()]]
    arms.append([w.hindsight for w in worlds.values()])
    gain, low, high = paired([w.hindsight.net for w in worlds.values()], usual)
    lines += [
        "",
        "### What that costs",
        "",
        f"With {usual_budget} reviews a day, probabilities corrected in hindsight would change the "
        f"net saving by {gain:+,.0f} EGP a day [{low:+,.0f}, {high:+,.0f}], "
        f"{gain / np.mean(usual):+.1%}. The correction reads the truth of the same days, which no "
        "live system can.",
        "",
        "| Averages per day | As served | Corrected |",
        "| :--- | ---: | ---: |",
        *(
            f"| {title} | "
            + " | ".join(f"{np.mean([getattr(b, f) for b in arm]):,.0f}" for arm in arms)
            + " |"
            for title, f in ROWS.items()
        ),
        "",
        "The policy weighs every payment on its own, so it counts stolen money again each time a "
        "mule moves it on. By that count the corrected probabilities are the better ones. Counted "
        "once, the extra stops of mule transfers save little new money, and the extra honest "
        "payments that are blocked cost more than that. This second count was added after the "
        "first result was seen, to explain it.",
        "",
        "## What does each budget save?",
        "",
        f"Days {CONFIRMATION[0]}-{CONFIRMATION[1]}, averages per day. Automatic blocking stays on "
        "at every budget, and the analysts are assumed to be equally good.",
        "",
        "| Reviews allowed | Used | Net saved, EGP | Minus the usual budget, 95% interval |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for budget in BUDGETS:
        net = [w.budgets[budget].net for w in worlds.values()]
        used = np.mean([w.budgets[budget].reviews for w in worlds.values()])
        middle, low, high = paired(net, usual)
        change = "" if budget == usual_budget else f"{middle:+,.0f} [{low:+,.0f}, {high:+,.0f}]"
        lines.append(f"| {budget:,} | {used:,.0f} | {np.mean(net):,.0f} | {change} |")
    top = max(max(days) for days in m.psi.values())
    lines += [
        "",
        "## Drift of the scores",
        "",
        f"PSI of the first model's scores on days 60-90 against days 53-59, seeds "
        f"{', '.join(m.psi)}: at most {top:.3f} on any day of any world. 0.2 counts as drift. The "
        "days are in the JSON file next to this one.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13, 14, 15])
    parser.add_argument("--drift-seeds", type=int, nargs="+", default=list(range(21, 31)))
    parser.add_argument("--root", type=Path, default=Path("data/seeds"))
    parser.add_argument("--policy", default="configs/decision_policy.yaml")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    policy = load_yaml(args.policy, DecisionPolicy)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        worlds = {s: pool.submit(measure_world, args.root / str(s), policy) for s in args.seeds}
        drift = {s: pool.submit(score_drift, args.root / str(s)) for s in args.drift_seeds}
        m = Measures(
            {str(s): job.result() for s, job in worlds.items()},
            {str(s): job.result() for s, job in drift.items()},
        )
    text = render(m, policy.daily_alert_budget)
    print(text)
    if args.out:
        (args.out / "probabilities_and_budget.md").write_text(text, encoding="utf-8")
        raw = msgspec.json.format(msgspec.json.encode(m), indent=1)
        (args.out / "probabilities_and_budget.json").write_bytes(raw + b"\n")


if __name__ == "__main__":
    main()
