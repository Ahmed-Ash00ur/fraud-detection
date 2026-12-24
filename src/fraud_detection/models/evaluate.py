"""Compare models on the test windows against the simulator's full ground truth.

Outside the simulator, only this module may read `ground_truth_eval.parquet`.
`python -m fraud_detection.models.evaluate`
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from fraud_detection.common.config import load_yaml
from fraud_detection.common.schemas import SCENARIOS
from fraud_detection.decisioning.cost_engine import DecisionPolicy
from fraud_detection.features.processor import FEATURES
from fraud_detection.models.dataset import DAY_MS, day_filter, load_start_ms
from fraud_detection.models.feature_sets import load_features
from fraud_detection.models.rules_baseline import rule_scores
from fraud_detection.models.train_lgbm import Model

WINDOWS = {"stationary": (60, 74), "drift": (75, 90)}
VALIDATION = (53, 59)  # for design choices on development seeds; no model is fitted on it
BUDGETS = (50, 100, 250, 500, 1000)
BOOTSTRAPS = 1000
Floats = NDArray[np.float64]


@dataclass(frozen=True)
class TestSet:
    day: NDArray[np.int64]  # 0-based within the window
    y: NDArray[np.bool_]
    amount: Floats
    scenario: NDArray[np.int64]  # index into SCENARIOS, -1 for legitimate
    incident: NDArray[np.int64]

    @property
    def days(self) -> int:
        return int(self.day.max()) + 1


def daily_alerts(day: NDArray[np.int64], score: Floats, budget: int) -> NDArray[np.bool_]:
    """The `budget` highest scores of each day."""
    order = np.lexsort((-score, day))
    sorted_day = day[order]
    first = np.searchsorted(sorted_day, sorted_day, side="left")
    alert = np.zeros(len(day), dtype=bool)
    alert[order] = np.arange(len(day)) - first < budget
    return alert


def average_precision(y: NDArray[np.bool_], score: Floats, weight: Floats | None = None) -> float:
    """Average precision with optional row weights; tied scores count as one threshold."""
    return _ap_sorted(*_sort_for_ap(y, score), weight)


def _sort_for_ap(
    y: NDArray[np.bool_], score: Floats
) -> tuple[NDArray[np.int64], NDArray[np.bool_], NDArray[np.int64]]:
    order = np.argsort(-score, kind="stable")
    ends = np.append(np.flatnonzero(np.diff(score[order])), len(score) - 1)
    return order, y[order], ends


def _ap_sorted(
    order: NDArray[np.int64],
    y: NDArray[np.bool_],
    ends: NDArray[np.int64],
    weight: Floats | None,
) -> float:
    w = np.ones(len(y)) if weight is None else weight[order]
    tp = np.cumsum(w * y)[ends]
    total = np.cumsum(w)[ends]
    recall = tp / tp[-1]
    precision = tp / np.maximum(total, 1e-12)
    return float(np.sum(np.diff(recall, prepend=0.0) * precision))


def money_saved(ts: TestSet, alert: NDArray[np.bool_], policy: DecisionPolicy) -> Floats:
    """Net EGP saved per day if analysts review exactly the alerts.

    Only money leaving a victim counts. Mule hops move the same stolen money again, so adding
    them would count one theft several times.
    """
    victim = ts.y & (ts.scenario != SCENARIOS.index("MULE_HOP"))
    saved = np.where(victim, policy.analyst_catch_rate * (ts.amount + policy.fraud_fixed_cost), 0.0)
    friction = np.where(
        ts.y, 0.0, policy.review_friction_fixed + policy.review_friction_rate * ts.amount
    )
    value = np.where(alert, saved - friction - policy.review_cost, 0.0)
    return np.bincount(ts.day, weights=value, minlength=ts.days)


def money_flow(frauds: pl.DataFrame, stopped: Floats) -> tuple[Floats, Floats]:
    """Stolen EGP saved by each fraudulent payment, counted (once, for victims only).

    `frauds` holds every payment of each theft in time order, and `stopped` the share of each that
    is stopped. A victim's payment puts stolen money into an account. A mule transfer moves on
    what is still there, so what was stopped earlier cannot be saved again.
    """
    once, victims = np.zeros(len(frauds)), np.zeros(len(frauds))
    held: dict[tuple[int, str], float] = {}
    columns = ("incident_id", "fraud_scenario", "payer_account_id", "payee_id", "amount")
    for i, (incident, scenario, payer, payee, amount) in enumerate(frauds.select(columns).rows()):
        if scenario == "MULE_HOP":
            source = (incident, payer)
            moved = min(amount, held.get(source, 0.0))
            held[source] = held.get(source, 0.0) - moved
        else:
            moved = amount
            victims[i] = amount * stopped[i]
        once[i] = moved * stopped[i]
        target = (incident, payee)
        held[target] = held.get(target, 0.0) + moved * (1 - stopped[i])
    return once, victims


def fraud_savings(
    frauds: pl.DataFrame, stopped: Floats, policy: DecisionPolicy
) -> tuple[Floats, Floats]:
    """`money_flow` plus the cost of handling each victim's case."""
    once, victims = money_flow(frauds, stopped)
    is_victim = frauds["fraud_scenario"].to_numpy() != "MULE_HOP"
    handling = np.where(is_victim, policy.fraud_fixed_cost * stopped, 0.0)
    return once + handling, victims + handling


def interval(draws: Floats) -> list[float]:
    return [float(v) for v in np.nanpercentile(draws, [2.5, 97.5])]


def ratio_metric(num: Floats, den: Floats, samples: NDArray[np.int64]) -> dict[str, Any]:
    """A ratio of per-day sums with a 95% interval from resampling whole days."""
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = num[samples].sum(1) / den[samples].sum(1)
    return {"value": float(num.sum() / max(den.sum(), 1e-12)), "ci95": interval(draws)}


def evaluate(
    ts: TestSet,
    score: Floats,
    policy: DecisionPolicy,
    probability: Floats | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    days, budget = ts.days, policy.daily_alert_budget
    samples = np.random.default_rng(seed).integers(0, days, (BOOTSTRAPS, days))
    alert = daily_alerts(ts.day, score, budget)

    def per_day(values: NDArray[Any]) -> Floats:
        return np.bincount(ts.day, weights=values.astype(np.float64), minlength=days)

    presorted = _sort_for_ap(ts.y, score)
    ap_draws = [
        _ap_sorted(*presorted, np.bincount(s, minlength=days)[ts.day].astype(np.float64))
        for s in samples[:200]
    ]
    caught = alert & ts.y
    result: dict[str, Any] = {
        "pr_auc": {"value": _ap_sorted(*presorted, None), "ci95": interval(np.array(ap_draws))},
        "recall": ratio_metric(per_day(caught), per_day(ts.y), samples),
        "value_recall": ratio_metric(
            per_day(caught * ts.amount), per_day(ts.y * ts.amount), samples
        ),
        "precision": ratio_metric(per_day(caught), per_day(alert), samples),
        "incident_recall": {
            "value": len(np.unique(ts.incident[caught])) / len(np.unique(ts.incident[ts.y]))
        },
        "scenario_recall": {
            name: ratio_metric(
                per_day(caught & (ts.scenario == i)), per_day(ts.scenario == i), samples
            )
            for i, name in enumerate(SCENARIOS)
        },
    }
    saved = money_saved(ts, alert, policy)
    result["net_saved_per_day"] = {
        "value": float(saved.mean()),
        "ci95": interval(saved[samples].mean(1)),
    }
    if probability is not None:
        result["predicted_to_actual"] = float(probability.sum() / ts.y.sum())
    result["budget_curve"] = {}
    frauds_per_day = per_day(ts.y)
    for k in BUDGETS:
        at_k = daily_alerts(ts.day, score, k)
        result["budget_curve"][str(k)] = {
            "recall": float((at_k & ts.y).sum() / ts.y.sum()),
            "best_possible_recall": float(np.minimum(frauds_per_day, k).sum() / ts.y.sum()),
            "scenario_recall": {
                name: float((at_k & (ts.scenario == i)).sum() / max((ts.scenario == i).sum(), 1))
                for i, name in enumerate(SCENARIOS)
            },
            "precision": float((at_k & ts.y).sum() / at_k.sum()),
            "net_saved_per_day": float(money_saved(ts, at_k, policy).mean()),
        }
    return result


def load_test_set(frame: pl.DataFrame, start_ms: int, first_day: int) -> TestSet:
    names = {s: i for i, s in enumerate(SCENARIOS)}
    return TestSet(
        day=((frame["event_ts_ms"] - start_ms) // DAY_MS + 1 - first_day).to_numpy(),
        y=frame["is_fraud_truth"].to_numpy(),
        amount=frame["amount"].to_numpy(),
        scenario=frame["fraud_scenario"]
        .replace_strict(names, default=-1, return_dtype=pl.Int64)
        .to_numpy(),
        incident=frame["incident_id"].fill_null(-1).to_numpy(),
    )


def load_frauds(raw: Path) -> pl.DataFrame:
    """Every fraudulent payment in time order, with its accounts."""
    truth = pl.read_parquet(raw / "ground_truth_eval.parquet").filter("is_fraud_truth")
    payments = pl.read_parquet(raw / "transactions.parquet")
    return truth.join(payments, on="transaction_id").sort("event_ts_ms", "transaction_id")


def load_truth_frame(
    raw: Path, processed: Path, feature_set: str, first_day: int, last_day: int
) -> pl.DataFrame:
    """Features joined with the ground truth for a range of days."""
    return (
        load_features(processed, feature_set)
        .filter(day_filter(load_start_ms(raw), first_day, last_day))
        .join(
            pl.read_parquet(raw / "ground_truth_eval.parquet"),
            on="transaction_id",
            maintain_order="left",
        )
    )


def _cell(metric: dict[str, Any], style: str) -> str:
    def show(v: float) -> str:
        return f"{v:.1%}" if style == "pct" else f"{v:.3f}" if style == "num" else f"{v:,.0f}"

    text = show(metric["value"])
    if "ci95" in metric:
        text += f" [{show(metric['ci95'][0])}, {show(metric['ci95'][1])}]"
    return text


def render(results: dict[str, Any], context: dict[str, Any]) -> str:
    models = list(next(iter(results.values())))
    lines = [
        "# Phase 1 baseline report",
        "",
        "Generated by `make evaluate`; do not edit by hand. Data: simulator v1, seed "
        f"{context['seed']}. Brackets are 95% intervals from resampling whole days.",
        "",
        f"Alert budget: {context['budget']} per day. Each day's alerts are the highest scores of "
        "that day, so this measures ranking quality, not a live queue.",
        "",
        "These numbers describe **synthetic data that we designed**. They compare models with each "
        "other and say nothing about performance at a real bank.",
    ]
    rows = [
        ("PR-AUC", "pr_auc", "num"),
        ("Recall (payments)", "recall", "pct"),
        ("Recall (value)", "value_recall", "pct"),
        ("Precision of alerts", "precision", "pct"),
        ("Thefts with at least one alert", "incident_recall", "pct"),
        ("Net saved per day (EGP)", "net_saved_per_day", "egp"),
    ]
    for window, by_model in results.items():
        first, last = WINDOWS[window]
        info = context["windows"][window]
        lines += [
            "",
            f"## Days {first}-{last}: {window}",
            "",
            f"{info['payments']:,} payments, {info['frauds']:,} fraudulent "
            f"({info['frauds'] / info['payments']:.2%}), "
            f"{info['frauds'] / info['days']:.0f} a day.",
            "",
            "| Metric | " + " | ".join(models) + " |",
            "| :--- |" + " ---: |" * len(models),
        ]
        for title, key, style in rows:
            cells = " | ".join(_cell(by_model[m][key], style) for m in models)
            lines.append(f"| {title} | {cells} |")
        for s in SCENARIOS:
            cells = " | ".join(_cell(by_model[m]["scenario_recall"][s], "pct") for m in models)
            lines.append(f"| Recall: {s} (n = {info['by_scenario'][s]:,}) | {cells} |")
        titles = [*(f"{m} recall" for m in models), "Perfect ranking"]
        lines += ["", "| Alerts per day | " + " | ".join(titles) + " |"]
        lines.append("| ---: |" + " ---: |" * len(titles))
        for k in BUDGETS:
            cells = " | ".join(
                f"{by_model[m]['budget_curve'][str(k)]['recall']:.1%}" for m in models
            )
            best = by_model[models[0]]["budget_curve"][str(k)]["best_possible_recall"]
            lines.append(f"| {k} | {cells} | {best:.1%} |")
        lines += ["", f"| {models[-1]}, alerts per day | " + " | ".join(SCENARIOS) + " |"]
        lines.append("| ---: |" + " ---: |" * len(SCENARIOS))
        for k in BUDGETS:
            by_type = by_model[models[-1]]["budget_curve"][str(k)]["scenario_recall"]
            lines.append(f"| {k} | " + " | ".join(f"{by_type[s]:.1%}" for s in SCENARIOS) + " |")
    ratios = {
        w: m["predicted_to_actual"]
        for w, by_model in results.items()
        for m in by_model.values()
        if "predicted_to_actual" in m
    }
    calibration = ", ".join(f"{r:.0%} ({w})" for w, r in ratios.items())
    lines += [
        "",
        "## Reading notes",
        "",
        f"- The calibrated probabilities add up to this share of the true number of frauds: "
        f"{calibration}. The model learns from reported fraud only, so it understates the total.",
        '- "Perfect ranking" is the recall of a model that never errs: with more frauds a day than '
        "alerts, even that model misses some.",
        "- Fraud types compete for the same alerts. A type can have low recall at 100 alerts "
        "because others rank above it; compare with the larger budgets before calling it "
        "undetectable.",
        "- Net saved counts only money leaving victims (ATO, APP_SCAM, CARD_TESTING). Mule hops "
        "move the same money again. Costs come from `configs/decision_policy.yaml` and are "
        "assumptions.",
        "- Models train only on frauds reported by the training cut-off; evaluation uses all "
        "frauds, including those nobody reports.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--registry", type=Path, default=Path("data/registry/tabular"))
    parser.add_argument("--policy", default="configs/decision_policy.yaml")
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args()

    policy = load_yaml(args.policy, DecisionPolicy)
    model = Model.load(args.registry)
    start_ms = load_start_ms(args.raw)
    seed = json.loads((args.raw / "manifest.json").read_text())["seed"]
    first = min(w[0] for w in WINDOWS.values())
    last = max(w[1] for w in WINDOWS.values())
    frame = load_truth_frame(args.raw, args.processed, "tabular", first, last)
    results: dict[str, Any] = {}
    context: dict[str, Any] = {"seed": seed, "budget": policy.daily_alert_budget, "windows": {}}
    for name, (lo, hi) in WINDOWS.items():
        part = frame.filter(day_filter(start_ms, lo, hi))
        ts = load_test_set(part, start_ms, lo)
        scores = {
            "M0 Rules": rule_scores(part),
            "M1 LightGBM": model.score(part.select(FEATURES).to_numpy()),
        }
        probability = {"M1 LightGBM": model.calibrator(scores["M1 LightGBM"])}
        results[name] = {m: evaluate(ts, s, policy, probability.get(m)) for m, s in scores.items()}
        context["windows"][name] = {
            "payments": len(part),
            "frauds": int(ts.y.sum()),
            "days": ts.days,
            "by_scenario": {s: int((ts.scenario == i).sum()) for i, s in enumerate(SCENARIOS)},
        }
    args.out.mkdir(parents=True, exist_ok=True)
    report = render(results, context)
    (args.out / "phase1_baseline.md").write_text(report, encoding="utf-8")
    (args.out / "phase1_baseline.json").write_text(
        json.dumps({"context": context, "results": results}, indent=2) + "\n"
    )
    print(report)


if __name__ == "__main__":
    main()
