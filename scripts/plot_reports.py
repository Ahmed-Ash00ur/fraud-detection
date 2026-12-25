"""Draw the pictures of README.md from the numbers in `reports/`: python scripts/plot_reports.py"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import msgspec
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter

from fraud_detection.models.measures import BUDGETS, PERIODS, Measures, pooled
from fraud_detection.models.policies import DRIFT_DAY
from fraud_detection.models.retrain_backtest import ALARM, LIVE_FROM, STATIC, Arms

REPORTS, DOCS = Path("reports"), Path("docs")
BLUE, ORANGE = "#257de0", "#f47230"
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
PSI_LIMIT = 0.2
USUAL_BUDGET = 100

mpl.rcParams.update(
    {
        "font.size": 11,
        "text.color": INK,
        "axes.edgecolor": GRID,
        "axes.labelcolor": SOFT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
    }
)


def percent(ax: Axes, axis: str) -> None:
    getattr(ax, axis).set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:g}%"))


def save(fig: mpl.figure.Figure, name: str) -> None:
    fig.savefig(DOCS / name, dpi=150, facecolor="white", metadata={"Software": None})
    plt.close(fig)


def drift(m: Measures, worlds: dict[str, Arms]) -> None:
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(8, 6.6), sharex=True, height_ratios=(2, 3), layout="constrained"
    )
    psi = np.array(list(m.psi.values()))
    days = np.arange(LIVE_FROM, LIVE_FROM + psi.shape[1])
    top.plot(days, psi.mean(axis=0), color=BLUE)
    top.axhline(PSI_LIMIT, color=SOFT, linewidth=1, linestyle=(0, (4, 3)))
    top.text(LIVE_FROM, PSI_LIMIT - 0.006, "usual alarm level", color=SOFT, va="top")
    top.set(ylim=(0, 0.23), title="Drift of the model's scores (PSI): it hardly moves")

    def recall(arm: str) -> np.ndarray:
        caught, frauds = (
            np.sum([getattr(w[arm], f) for w in worlds.values()], axis=0)
            for f in ("frauds_in_top_100", "frauds")
        )
        return np.asarray(caught / frauds)

    bottom.plot(days, recall(ALARM), color=ORANGE, label="Retrained on alarm")
    bottom.plot(days, recall(STATIC), color=BLUE, label="First model for ever")
    bottom.set(ylim=(0, 1), xlabel="Simulated day", xlim=(LIVE_FROM - 0.5, days[-1] + 0.5))
    bottom.set_title("Share of all frauds among the 100 highest scores of the day")
    percent(bottom, "yaxis")
    bottom.legend(loc="lower left")

    won = [
        [c.evening + 1 for c in w[ALARM].contests if c.challenger_wins and c.evening >= DRIFT_DAY]
        for w in worlds.values()
    ]
    served = [days[0] for days in won if days]
    first, last = min(served), max(served)
    for ax in (top, bottom):
        ax.axvline(DRIFT_DAY, color=INK, linewidth=1)
    bottom.axvspan(first, last, color=ORANGE, alpha=0.12, linewidth=0)
    top.text(DRIFT_DAY + 0.3, 0.1, f"day {DRIFT_DAY}: the fraudsters\nchange tactics", va="center")
    bottom.text(
        first,
        0.97,
        f"new model goes live in {len(served)} of\n{len(won)} worlds, day {first} to {last}",
        va="top",
    )
    save(fig, "drift.png")


def reliability(m: Measures) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.4), layout="constrained")
    ax.plot([1e-3, 1], [1e-3, 1], color=SOFT, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(0.0125, 0.0095, "probability is right", color=SOFT, rotation=0, va="top")
    for period, color in zip(PERIODS, (BLUE, ORANGE), strict=True):
        bins = pooled(m.worlds, period).bins[1:]  # the first one is 0.00% on both axes
        x, y = ([getattr(b, f) / b.payments for b in bins] for f in ("predicted", "frauds"))
        ax.plot(x, y, color=color, marker="o", markersize=7, markeredgecolor="white", label=period)
    ax.set(xscale="log", yscale="log", xlim=(1.5e-3, 1.15), ylim=(1.5e-3, 1.15))
    ax.set(
        xlabel="Predicted probability of fraud (payments below 0.1% are left out)",
        ylabel="Really fraud",
    )
    ax.set_title("The model says less than the truth, much less after the tactics change")
    for axis in ("xaxis", "yaxis"):
        percent(ax, axis)
    ax.minorticks_off()
    ax.legend(loc="upper left")
    save(fig, "probabilities.png")


def money(m: Measures) -> None:
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    nets = np.array([[w.budgets[b].net for b in BUDGETS] for w in m.worlds.values()])
    for world in nets:
        ax.plot(BUDGETS, world, color="#c4c4c4", linewidth=1)
    mean = dict(zip(BUDGETS, nets.mean(axis=0), strict=True))
    ax.plot(BUDGETS, list(mean.values()), color=BLUE, marker="o", markersize=7, mec="white")
    used = np.mean([w.budgets[BUDGETS[-1]].reviews for w in m.worlds.values()])
    notes = {
        0: ("no analysts, only\nautomatic blocks", (12, 0.45 * mean[0])),
        USUAL_BUDGET: ("the budget\nof this project", (140, 0.9 * mean[0])),
        BUDGETS[-1]: (f"only {used:,.0f} payments a day\nare worth a review", (700, 0.9 * mean[0])),
    }
    for b, (note, place) in notes.items():
        ax.annotate(
            f"{mean[b]:,.0f}\n{note}",
            (b, mean[b]),
            xytext=place,
            va="top",
            arrowprops={"arrowstyle": "-", "color": SOFT, "linewidth": 0.8, "shrinkB": 6},
        )
    ax.set(
        ylim=(0, 1.1 * nets.max()), xlim=(-15, BUDGETS[-1] + 15), xlabel="Reviews allowed per day"
    )
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title("EGP saved per day after costs: mean and each of the five worlds (grey)")
    save(fig, "money_by_budget.png")


def main() -> None:
    m = msgspec.json.decode((REPORTS / "probabilities_and_budget.json").read_bytes(), type=Measures)
    raw = (REPORTS / "phase5_retraining.json").read_bytes()
    drift(m, msgspec.json.decode(raw, type=dict[str, Arms]))
    reliability(m)
    money(m)


if __name__ == "__main__":
    main()
