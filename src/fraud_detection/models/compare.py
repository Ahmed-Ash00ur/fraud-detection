"""Compare Models 0-3 over several simulated worlds (PLAN.md §0.16).

`python -m fraud_detection.models.compare --seeds 42 1 2 3 4 --out reports`
Expects data/seeds/<seed>/{raw,processed,registry/<feature set>}.
"""

from __future__ import annotations

import argparse
import json
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from fraud_detection.common.config import load_yaml
from fraud_detection.common.schemas import SCENARIOS
from fraud_detection.decisioning.cost_engine import DecisionPolicy
from fraud_detection.models.dataset import day_filter, load_start_ms
from fraud_detection.models.evaluate import (
    VALIDATION,
    WINDOWS,
    evaluate,
    load_test_set,
    load_truth_frame,
)
from fraud_detection.models.feature_sets import FEATURE_SETS, TITLES
from fraud_detection.models.rules_baseline import rule_scores
from fraud_detection.models.train_lgbm import Model

RULES = "M0 Rules"
NET = "Net saved per day"
METRICS = ("Recall at 100", "PR-AUC", *(f"Recall at 100: {s}" for s in SCENARIOS))


def score_seed(
    root: Path, windows: dict[str, tuple[int, int]], sets: list[str], policy: DecisionPolicy
) -> dict[str, dict[str, dict[str, float]]]:
    """{window: {model: {metric: value}}} for one world."""
    start = load_start_ms(root / "raw")
    first, last = min(w[0] for w in windows.values()), max(w[1] for w in windows.values())
    frame = load_truth_frame(root / "raw", root / "processed", sets[-1], first, last)
    models = {s: Model.load(root / "registry" / s, FEATURE_SETS[s]) for s in sets}
    out: dict[str, dict[str, dict[str, float]]] = {}
    for window, (lo, hi) in windows.items():
        part = frame.filter(day_filter(start, lo, hi))
        ts = load_test_set(part, start, lo)
        scores = {RULES: rule_scores(part)}
        for s, model in models.items():
            scores[TITLES[s]] = model.score(part.select(FEATURE_SETS[s]).to_numpy())
        out[window] = {}
        for name, score in scores.items():
            full = evaluate(ts, score, policy)
            out[window][name] = {
                "Recall at 100": full["recall"]["value"],
                "PR-AUC": full["pr_auc"]["value"],
                **{f"Recall at 100: {s}": full["scenario_recall"][s]["value"] for s in SCENARIOS},
                "Perfect ranking at 100": full["budget_curve"]["100"]["best_possible_recall"],
                **{f"Recall at {k}": v["recall"] for k, v in full["budget_curve"].items()},
                NET: full["net_saved_per_day"]["value"],
            }
    return out


def paired(a: list[float], b: list[float]) -> tuple[float, float, float]:
    """Mean of a - b over seeds with its 95% t-interval."""
    diff = np.array(a) - np.array(b)
    mean = float(diff.mean())
    if len(diff) < 2:
        return mean, float("nan"), float("nan")
    half = float(stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff)))
    return mean, mean - half, mean + half


def summarise(results: dict[str, Any], windows: dict[str, tuple[int, int]]) -> str:
    seeds = list(results)
    lines: list[str] = []
    for window, (lo, hi) in windows.items():
        by_seed = {s: results[s][window] for s in seeds}
        models = list(next(iter(by_seed.values())))
        lines += ["", f"## Days {lo}-{hi}: {window}", "", "Mean over seeds.", ""]
        lines += ["| Metric | " + " | ".join(models) + " |", "| :--- |" + " ---: |" * len(models)]
        shown = [*METRICS, "Recall at 50", "Recall at 250", NET]
        for metric in shown:
            means = [np.mean([by_seed[s][m][metric] for s in seeds]) for m in models]
            style = "{:.3f}" if metric == "PR-AUC" else "{:,.0f}" if "saved" in metric else "{:.1%}"
            lines.append(f"| {metric} | " + " | ".join(style.format(v) for v in means) + " |")
        best = np.mean([by_seed[s][models[0]]["Perfect ranking at 100"] for s in seeds])
        lines += ["", f"A perfect ranking would reach {best:.1%} recall at 100 alerts.", ""]
        learned = [m for m in models if m != RULES]
        steps = [(b, a) for a, b in pairwise(learned)]
        if len(learned) > 2:
            steps.append((learned[-1], learned[0]))
        lines += [
            "Paired difference over seeds, with a 95% t-interval (points; PR-AUC times 100):",
            "",
        ]
        lines.append("| Metric | " + " | ".join(f"{b} minus {a}" for b, a in steps) + " |")
        lines.append("| :--- |" + " ---: |" * len(steps))
        for metric in (*METRICS, NET):
            scale, style = (1, "{:+,.0f}") if metric == NET else (100, "{:+.1f}")
            cells = []
            for b, a in steps:
                mean, low, high = paired(
                    [by_seed[s][b][metric] for s in seeds], [by_seed[s][a][metric] for s in seeds]
                )
                values = (style.format(scale * v) for v in (mean, low, high))
                cells.append("{} [{}, {}]".format(*values))
            label = f"{metric}, EGP (added after the run)" if metric == NET else metric
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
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

    windows = {"development": VALIDATION} if args.development else WINDOWS
    policy = load_yaml(args.policy, DecisionPolicy)
    results = {
        str(seed): score_seed(args.root / str(seed), windows, args.sets, policy)
        for seed in args.seeds
    }
    body = summarise(results, windows)
    print(body)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        head = (
            "# Phase 2: does the payment graph help?\n\n"
            f"Generated by `make compare`; do not edit by hand. Simulator v1, seeds "
            f"{', '.join(results)}, {policy.daily_alert_budget} alerts a day. The protocol was "
            "fixed beforehand in PLAN.md §0.16. The data is synthetic, so these numbers compare "
            "models with each other and do not predict results at a bank.\n"
        )
        (args.out / "phase2_graph.md").write_text(head + body + "\n", encoding="utf-8")
        (args.out / "phase2_graph.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
