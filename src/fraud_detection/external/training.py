"""LightGBM training and report tables shared by the public-dataset checks."""

from __future__ import annotations

import lightgbm as lgb
import msgspec
import numpy as np
from numpy.typing import NDArray

from fraud_detection.external.paired import Comparison

Floats = NDArray[np.float64]
Mask = NDArray[np.bool_]


class Boosting(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    params: dict[str, float | int]
    num_boost_round: int
    early_stopping_rounds: int
    num_threads: int


def boosted(
    x: NDArray[np.float32],
    y: NDArray[np.int64],
    fit: Mask,
    stop: Mask,
    cfg: Boosting,
    seed: int,
    categorical: list[int] | None = None,
) -> Floats:
    """Fit on `fit`, stop early on `stop` and score every row."""
    params = {
        **cfg.params,
        "objective": "binary",
        "metric": "average_precision",
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": cfg.num_threads,
        "verbosity": -1,
    }
    data = lgb.Dataset(x[fit], y[fit], categorical_feature=categorical or [])
    booster = lgb.train(
        params,
        data,
        num_boost_round=cfg.num_boost_round,
        valid_sets=[lgb.Dataset(x[stop], y[stop], reference=data)],
        callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, verbose=False)],
    )
    return np.asarray(booster.predict(x), dtype=np.float64)


def section(c: Comparison, steps: list[tuple[str, str]], title: str, counts: str) -> list[str]:
    metrics = list(next(iter(c.values.values())))
    lines = ["", f"## {title}", "", counts, ""]
    lines.append("| Model | " + " | ".join(metrics) + " | PR-AUC spread between seeds |")
    lines.append("| :--- |" + " ---: |" * (len(metrics) + 1))
    for m in c.values:
        cells = ("{:.3f} [{:.3f}, {:.3f}]".format(*c.value(m, k)) for k in metrics)
        lines.append(f"| {m} | " + " | ".join(cells) + f" | {c.spread[m]['PR-AUC']:.3f} |")
    lines += ["", "| Paired difference | " + " | ".join(metrics) + " |"]
    lines.append("| :--- |" + " ---: |" * len(metrics))
    for b, a in steps:
        cells = ("{:+.3f} [{:+.3f}, {:+.3f}]".format(*c.difference(b, a, k)) for k in metrics)
        lines.append(f"| {b} minus {a} | " + " | ".join(cells) + " |")
    return lines


def as_json(c: Comparison, steps: list[tuple[str, str]]) -> dict[str, object]:
    return {
        "values": {m: {k: c.value(m, k) for k in v} for m, v in c.values.items()},
        "differences": {
            f"{b} minus {a}": {k: c.difference(b, a, k) for k in c.values[a]} for b, a in steps
        },
    }
