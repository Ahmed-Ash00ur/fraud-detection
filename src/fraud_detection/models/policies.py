"""Which review policy, and which model behind it, saves the most money (PLAN.md §0.24).

`python -m fraud_detection.models.policies --seeds 101 102 --development`
`python -m fraud_detection.models.policies --seeds 11 12 13 14 15 --out reports`
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Literal

import msgspec
import numpy as np
import polars as pl
from numpy.typing import NDArray

from fraud_detection.common.config import load_yaml
from fraud_detection.decisioning.budget import LOOKBACK_DAYS, STEP_MS, review_price
from fraud_detection.decisioning.cost_engine import DecisionPolicy, expected_costs
from fraud_detection.models.compare import paired
from fraud_detection.models.dataset import DAY_MS, day_filter, day_start_ms, load_start_ms
from fraud_detection.models.evaluate import (
    VALIDATION,
    daily_alerts,
    fraud_savings,
    load_frauds,
)
from fraud_detection.models.feature_sets import FEATURE_SETS, TITLES, load_features
from fraud_detection.models.train_lgbm import Model

Floats = NDArray[np.float64]
Bools = NDArray[np.bool_]
Days = NDArray[np.int64]
Rank = Literal["probability", "value"]
CONFIRMATION = (60, 90)
DRIFT_DAY = 75
CHOSEN = "value + block"  # fixed on the development worlds, PLAN.md §0.25
CANDIDATE = "graph"
MIN_GAIN = 0.05


class Variant(msgspec.Struct, frozen=True):
    name: str
    rank: Rank
    block: bool
    live: bool = True  # False looks at the whole day before choosing its reviews


VARIANTS = (
    Variant("probability", "probability", block=False),
    Variant("value", "value", block=False),
    Variant("value + block", "value", block=True),
    Variant("value + block, best 100 in hindsight", "value", block=True, live=False),
)


class Payments(msgspec.Struct, frozen=True):
    """Payments in time order. `day` 0 is the first test day; negative days are only history."""

    ids: NDArray[np.int64]
    day: NDArray[np.int64]
    time_of_day: NDArray[np.int64]
    amount: Floats
    score: Floats
    probability: Floats


class Actions(msgspec.Struct, frozen=True):
    review: Bools
    block: Bools


class Outcome(msgspec.Struct, frozen=True):
    """Averages per day."""

    net: float  # primary: each stolen pound counted once
    net_victims_only: float  # the counting of Phase 2
    reviews: float
    max_reviews: float
    blocks: float
    honest_blocks: float
    precision: float  # share of reviews that were fraud
    net_before_drift: float
    net_after_drift: float


class Daily(msgspec.Struct, frozen=True):
    """One number per day."""

    net: Floats  # each stolen pound counted once
    victims: Floats  # net without credit for stopped mule transfers
    reviews: Floats
    blocks: Floats
    honest_blocks: Floats
    caught_reviews: Floats


type World = dict[str, dict[str, Outcome]]  # by model, then by policy


def choose(p: Payments, policy: DecisionPolicy, variant: Variant) -> Actions:
    """Replay the days and decide each payment with what was known at the start of its minute."""
    costs = expected_costs(policy, p.probability, p.amount)
    otherwise = np.minimum(costs["APPROVE"], costs["BLOCK"]) if variant.block else costs["APPROVE"]
    value = otherwise - costs["REVIEW"]
    worthwhile = value > 0  # reviewing anything else would lose money under every ranking
    signal = value if variant.rank == "value" else p.score
    review = np.zeros(len(value), dtype=bool)
    if variant.live:
        for day in range(int(p.day.max()) + 1):
            past = worthwhile & (p.day >= day - LOOKBACK_DAYS) & (p.day < day)
            values, times = signal[past], p.time_of_day[past]
            today = np.flatnonzero(worthwhile & (p.day == day))
            minute, used = p.time_of_day[today] // STEP_MS, 0
            for m in np.unique(minute):
                rows = today[minute == m]
                remaining = policy.daily_alert_budget - used
                chosen = rows[
                    signal[rows] > review_price(values, times, int(m) * STEP_MS, remaining)
                ]
                review[chosen] = True
                used += len(chosen)
    else:
        rows = np.flatnonzero(worthwhile & (p.day >= 0))
        review[rows] = daily_alerts(p.day[rows], signal[rows], policy.daily_alert_budget)
    block = ~review & (costs["BLOCK"] < costs["APPROVE"]) & (p.day >= 0)
    return Actions(review, block if variant.block else np.zeros_like(block))


def daily(p: Payments, actions: Actions, frauds: pl.DataFrame, policy: DecisionPolicy) -> Daily:
    """The result of every day, judged by the full truth."""
    tested = p.day >= 0
    days = int(p.day.max()) + 1
    share = actions.review * policy.analyst_catch_rate + actions.block * 1.0
    rows = np.searchsorted(p.ids[(order := np.argsort(p.ids))], ids := frauds["transaction_id"])
    rows = np.minimum(rows, len(order) - 1)
    position = order[rows]
    known = p.ids[position] == ids.to_numpy()
    inside = known & (np.where(known, p.day[position], -1) >= 0)
    stopped = np.where(inside, share[position], 0.0)  # earlier payments were not stopped
    once, victims = fraud_savings(frauds, stopped, policy)

    fraud = np.zeros(len(p.ids), dtype=bool)
    fraud[position[known]] = True
    cost = actions.review * policy.review_cost
    honest_review = policy.review_friction_fixed + policy.review_friction_rate * p.amount
    honest_block = policy.block_friction_fixed + policy.block_friction_rate * p.amount
    cost = cost + ~fraud * (actions.review * honest_review + actions.block * honest_block)

    def per_day(values: NDArray[Any]) -> Floats:
        return np.bincount(p.day[tested], weights=values[tested], minlength=days)

    def less_costs(saved: Floats) -> Floats:
        gain = np.bincount(p.day[position[inside]], weights=saved[inside], minlength=days)
        return gain - per_day(cost)

    return Daily(
        net=less_costs(once),
        victims=less_costs(victims),
        reviews=per_day(actions.review),
        blocks=per_day(actions.block),
        honest_blocks=per_day(actions.block & ~fraud),
        caught_reviews=per_day(actions.review & fraud),
    )


def outcome(p: Payments, actions: Actions, frauds: pl.DataFrame, policy: DecisionPolicy) -> Outcome:
    d = daily(p, actions, frauds, policy)
    net, days = d.net, len(d.net)
    split = DRIFT_DAY - CONFIRMATION[0]
    long = days > split
    return Outcome(
        net=float(net.mean()),
        net_victims_only=float(d.victims.mean()),
        reviews=float(d.reviews.mean()),
        max_reviews=float(d.reviews.max()),
        blocks=float(d.blocks.mean()),
        honest_blocks=float(d.honest_blocks.mean()),
        precision=float(d.caught_reviews.sum() / max(d.reviews.sum(), 1.0)),
        net_before_drift=float(net[:split].mean()) if long else float("nan"),
        net_after_drift=float(net[split:].mean()) if long else float("nan"),
    )


def score_world(
    root: Path, window: tuple[int, int], sets: list[str], policy: DecisionPolicy
) -> World:
    """{model: {variant: outcome}} for one world."""
    start, (first, last) = load_start_ms(root / "raw"), window
    frame = load_features(root / "processed", sets[-1]).filter(
        day_filter(start, first - LOOKBACK_DAYS, last)
    )
    since = frame["event_ts_ms"].to_numpy() - day_start_ms(start, first)
    frauds = load_frauds(root / "raw")
    out: World = {}
    for s in sets:
        model = Model.load(root / "registry" / s, FEATURE_SETS[s])
        score = model.score(frame.select(FEATURE_SETS[s]).to_numpy())
        payments = Payments(
            ids=frame["transaction_id"].to_numpy(),
            day=since // DAY_MS,
            time_of_day=since % DAY_MS,
            amount=frame["amount"].to_numpy(),
            score=score,
            probability=model.calibrator(score),
        )
        out[TITLES[s]] = {
            v.name: outcome(payments, choose(payments, policy, v), frauds, policy) for v in VARIANTS
        }
    return out


def table(results: dict[str, World]) -> str:
    """Means over worlds, one row per model and policy."""
    fields = Outcome.__struct_fields__
    lines = ["| Model | Policy | " + " | ".join(f.replace("_", " ") for f in fields) + " |"]
    lines.append("| :--- | :--- |" + " ---: |" * len(fields))
    first = next(iter(results.values()))
    for model, variants in first.items():
        for variant in variants:
            cells = []
            for f in fields:
                mean = np.mean([getattr(w[model][variant], f) for w in results.values()])
                cells.append(f"{mean:.2f}" if f == "precision" else f"{mean:,.0f}")
            lines.append(f"| {model} | {variant} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def difference(
    results: dict[str, World], a: tuple[str, str], b: tuple[str, str], field: str
) -> tuple[float, float, float]:
    """Mean of a - b over worlds with its 95% t-interval; a and b are (model, policy)."""
    return paired(
        [getattr(w[a[0]][a[1]], field) for w in results.values()],
        [getattr(w[b[0]][b[1]], field) for w in results.values()],
    )


def verdict(results: dict[str, World]) -> tuple[bool, str]:
    """The decision rule of PLAN.md §0.24."""
    candidate, tabular = (TITLES[CANDIDATE], CHOSEN), (TITLES["tabular"], CHOSEN)
    mean, low, _ = difference(results, candidate, tabular, "net")
    base = float(np.mean([w[tabular[0]][CHOSEN].net for w in results.values()]))
    second = difference(results, candidate, tabular, "net_victims_only")[0]
    checks = {
        f"the interval of the primary gain is above zero (it starts at {low:+,.0f} EGP)": low > 0,
        f"the mean gain is at least {MIN_GAIN:.0%} of what the tabular model saves "
        f"({mean / base:+.1%})": mean >= MIN_GAIN * base,
        f"the second measure is not lower ({second:+,.0f} EGP)": second >= 0,
    }
    lines = [
        f"{i}. {text}: {'yes' if ok else 'no'}" for i, (text, ok) in enumerate(checks.items(), 1)
    ]
    return all(checks.values()), "\n".join(lines)


def render(results: dict[str, World], policy: DecisionPolicy) -> str:
    """The confirmation report."""
    tabular = TITLES["tabular"]
    steps = [("value", "probability"), (CHOSEN, "value"), (CHOSEN, "probability")]
    pairs = [((tabular, a), (tabular, b)) for a, b in steps]
    pairs += [((TITLES[s], CHOSEN), (tabular, CHOSEN)) for s in FEATURE_SETS if s != "tabular"]
    serve, checks = verdict(results)
    lines = [
        "# Phase 4: alert budget and graph decision",
        "",
        f"Generated by `make policies`; do not edit by hand. Simulator v1, seeds "
        f"{', '.join(results)}, days {CONFIRMATION[0]}-{CONFIRMATION[1]}, target of "
        f"{policy.daily_alert_budget} reviews a day. The protocol and the choices were fixed "
        "beforehand in PLAN.md §0.24 and §0.25, and these worlds were scored once. The data is "
        "synthetic and the costs are assumptions.",
        "",
        "Averages per day over the worlds. Net is EGP saved after costs, with each stolen pound "
        "counted once; the second column gives stopped mule transfers no credit.",
        "",
        table(results),
        "",
        "Paired difference in net EGP a day over the worlds, with a 95% t-interval:",
        "",
        "| Comparison | Net | Net, victims only | Net, days 60-74 | Net, days 75-90 |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for a, b in pairs:
        name = f"{a[0]}: {a[1]} minus {b[1]}" if a[0] == b[0] else f"{a[0]} minus {b[0]}, {a[1]}"
        cells = []
        for field in ("net", "net_victims_only", "net_before_drift", "net_after_drift"):
            mean, low, high = difference(results, a, b, field)
            cells.append(f"{mean:+,.0f} [{low:+,.0f}, {high:+,.0f}]")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", f"## Is {TITLES[CANDIDATE]} served?", "", checks, ""]
    lines += [f"**{'Yes' if serve else 'No, the tabular model stays'}.**", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--root", type=Path, default=Path("data/seeds"))
    parser.add_argument("--sets", nargs="+", default=list(FEATURE_SETS), choices=list(FEATURE_SETS))
    parser.add_argument("--development", action="store_true", help="days 53-59 only")
    parser.add_argument("--policy", default="configs/decision_policy.yaml")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    policy = load_yaml(args.policy, DecisionPolicy)
    window = VALIDATION if args.development else CONFIRMATION
    results = {
        str(s): score_world(args.root / str(s), window, args.sets, policy) for s in args.seeds
    }
    if args.development:
        print(table(results))
        return
    text = render(results, policy)
    print(text)
    if args.out:
        (args.out / "phase4_policy.md").write_text(text, encoding="utf-8")
        raw = msgspec.json.format(msgspec.json.encode(results), indent=2)
        (args.out / "phase4_policy.json").write_bytes(raw + b"\n")


if __name__ == "__main__":
    main()
