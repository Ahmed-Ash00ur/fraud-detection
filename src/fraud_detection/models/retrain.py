"""Retraining with the labels known on a given evening, and the contest a new model has to win.

Nothing here reads the ground truth. The rules are in PLAN.md §0.29.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import lightgbm as lgb
import msgspec
import numpy as np
from numpy.typing import NDArray

from fraud_detection.decisioning.cost_engine import DecisionPolicy
from fraud_detection.features.processor import FEATURES
from fraud_detection.models.dataset import DAY_MS, MATURITY_DAYS
from fraud_detection.models.train_lgbm import CATEGORICAL, Calibrator, Model

Floats = NDArray[np.float64]
Bools = NDArray[np.bool_]
Days = NDArray[np.int64]
Labels = Literal["matured", "buffer", "early frauds", "delay-corrected"]

NEVER = np.iinfo(np.int64).max
FIRST_DAY = 15  # the days before only fill the customer histories
BUFFER_MS = 2 * DAY_MS
CALIBRATION_DAYS = 14
FOLDS = 3
FOLD_DAYS = 3  # one theft can last over midnight, so neighbouring days stay together
LEAST_SHARE = 0.1  # no reported fraud stands for more than ten


class Recipe(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    labels: Labels
    recent_weight: float = 1.0  # of the last seven days, for training only


class RetrainConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """configs/retrain.yaml, chosen in PLAN.md §0.30."""

    recipe: Recipe
    window: int  # days of payments in the share of stopped frauds
    drop: float  # an alarm means the share fell by more than this part of its usual value
    held_back: int  # days on which Champion and Challenger compete
    retry: int  # days from one contest to the next
    threads: int


@dataclass(frozen=True)
class History:
    """Payments in time order with everything reported about them. Times are ms since day 1."""

    ids: NDArray[np.int64]
    x: NDArray[np.float32]
    amount: Floats
    at: NDArray[np.int64]
    reported_at: NDArray[np.int64]  # NEVER if nobody reported it
    is_hop: Bools  # reported as a transfer between mules

    @property
    def day(self) -> Days:
        return self.at // DAY_MS + 1

    def known(self, evening: int) -> Bools:
        """Reported as fraud by the end of that day."""
        return self.reported_at < evening * DAY_MS


@dataclass(frozen=True)
class Examples:
    rows: Bools
    y: NDArray[np.int8]
    weight: Floats
    calibrate: Bools


def arrived_by(history: History, evening: int) -> Floats:
    """For each payment, the share of reports that arrive by its present age.

    Measured on payments at least two weeks old, for thefts and for mule transfers separately.
    """
    age = evening * DAY_MS - history.at
    known = history.known(evening) & (history.day >= FIRST_DAY)
    share = np.ones(len(age))
    for group in (history.is_hop, ~history.is_hop):
        old = known & group & (age > 2 * MATURITY_DAYS * DAY_MS)
        delays = np.sort((history.reported_at - history.at)[old])
        if len(delays):
            share[group] = np.searchsorted(delays, age[group], side="right") / len(delays)
    return np.maximum(share, LEAST_SHARE)


def examples(history: History, evening: int, recipe: Recipe) -> Examples:
    """Which payments to learn from on that evening, and as what."""
    day, known = history.day, history.known(evening)
    past = (day >= FIRST_DAY) & (day <= evening)
    matured = day <= evening - MATURITY_DAYS
    weight = np.ones(len(day))
    if recipe.labels == "matured":
        rows = past & matured
    elif recipe.labels == "early frauds":
        rows = past & (matured | known)
    elif recipe.labels == "buffer":
        rows = past & (known | (evening * DAY_MS - history.at > BUFFER_MS))
    else:
        rows = past
        weight[known] = 1 / arrived_by(history, evening)[known]
    # The recent days of this recipe hold nothing but fraud, which would raise every probability.
    calibrate = rows & matured if recipe.labels == "early frauds" else rows
    last = int(day[calibrate].max())
    calibrate = calibrate & (day > last - CALIBRATION_DAYS)
    return Examples(rows, known.astype(np.int8), weight, calibrate)


def retrain(
    history: History,
    evening: int,
    recipe: Recipe,
    params: dict[str, float | int],
    trees: int,
    *,
    threads: int = 4,
) -> Model:
    """A calibrated model from everything known on that evening."""
    data, day = examples(history, evening, recipe), history.day
    weight = np.where(day > evening - MATURITY_DAYS, recipe.recent_weight, 1.0) * data.weight
    settings = {
        **params,
        "objective": "binary",
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": threads,
        "verbosity": -1,
    }

    def fit(rows: Bools) -> lgb.Booster:
        train_set = lgb.Dataset(
            history.x[rows],
            data.y[rows],
            weight=weight[rows],
            feature_name=list(FEATURES),
            categorical_feature=CATEGORICAL,
        )
        return lgb.train(settings, train_set, num_boost_round=trees)

    fold = (day // FOLD_DAYS) % FOLDS
    unseen = np.zeros(len(day))
    for k in range(FOLDS):
        held = data.calibrate & (fold == k)
        if held.any():
            booster = fit(data.rows & (fold != k))
            unseen[held] = np.asarray(booster.predict(history.x[held]), dtype=np.float64)
    c = data.calibrate
    return Model(fit(data.rows), Calibrator.fit(unseen[c], data.y[c], data.weight[c]))


class Tally(msgspec.Struct, frozen=True):
    """What one model did on the days of the contest, judged by the reports so far."""

    net: float
    blocks: int


def judge(
    history: History,
    evening: int,
    first_day: int,
    review: Bools,
    block: Bools,
    policy: DecisionPolicy,
) -> Tally:
    """Money saved on `first_day`..`evening`. Mule transfers move money that was already counted."""
    day = history.day
    days = (day >= first_day) & (day <= evening)
    known, amount = history.known(evening), history.amount
    stopped = review * policy.analyst_catch_rate + block * 1.0
    saved = np.where(known & ~history.is_hop, stopped * (amount + policy.fraud_fixed_cost), 0.0)
    friction = review * (policy.review_friction_fixed + policy.review_friction_rate * amount)
    friction = friction + block * (
        policy.block_friction_fixed + policy.block_friction_rate * amount
    )
    net = saved - review * policy.review_cost - np.where(known, 0.0, friction)
    return Tally(float(net[days].sum()), int(block[days].sum()))


def challenger_wins(champion: Tally, challenger: Tally) -> bool:
    return challenger.net > champion.net and challenger.blocks <= 2 * max(champion.blocks, 1)
