"""Let models decide past days as if they had been live, and compare what they save.

The backtest and the live retrainer both use this, so what was tested is what runs.
"""

from __future__ import annotations

from dataclasses import dataclass

import msgspec
import numpy as np

from fraud_detection.decisioning.budget import LOOKBACK_DAYS
from fraud_detection.decisioning.cost_engine import DecisionPolicy, expected_costs
from fraud_detection.models.dataset import DAY_MS
from fraud_detection.models.policies import (
    CHOSEN,
    VARIANTS,
    Actions,
    Bools,
    Floats,
    Payments,
    choose,
)
from fraud_detection.models.retrain import (
    NEVER,
    History,
    Recipe,
    RetrainConfig,
    Tally,
    challenger_wins,
    judge,
    retrain,
)
from fraud_detection.models.train_lgbm import Model, ModelConfig
from fraud_detection.monitoring.drift import caught_share, usual_share

POLICY = next(v for v in VARIANTS if v.name == CHOSEN)


@dataclass(frozen=True)
class Contender:
    """A model with what it would decide on every scored day."""

    model: Model
    learned_until: int  # the last day it learned from
    score: Floats
    actions: Actions


class Contest(msgspec.Struct, frozen=True):
    evening: int
    champion: Tally
    challenger: Tally

    @property
    def challenger_wins(self) -> bool:
        return challenger_wins(self.champion, self.challenger)


class Arena:
    """The payments of a world so far. `first_day` is the first one that models decide."""

    def __init__(self, history: History, first_day: int, policy: DecisionPolicy) -> None:
        self.history = history
        self.day = history.day
        self.first_day = first_day
        self.policy = policy
        self.scored = self.day >= first_day - LOOKBACK_DAYS  # the review price looks back
        self._reported = np.flatnonzero((history.reported_at != NEVER) & self.scored)
        self._reported_day = history.reported_at[self._reported] // DAY_MS + 1

    def payments(self, score: Floats, probability: Floats) -> Payments:
        s, h = self.scored, self.history
        return Payments(
            ids=h.ids[s],
            day=self.day[s] - self.first_day,
            time_of_day=h.at[s] % DAY_MS,
            amount=h.amount[s],
            score=score,
            probability=probability,
        )

    def enter(self, model: Model, learned_until: int) -> Contender:
        score = model.score(self.history.x[self.scored])
        payments = self.payments(score, model.calibrator(score))
        return Contender(model, learned_until, score, choose(payments, self.policy, POLICY))

    def review_values(self, contender: Contender) -> Floats:
        """What a review of each scored payment would save. The review price learns from these."""
        amount = self.history.amount[self.scored]
        costs = expected_costs(self.policy, contender.model.calibrator(contender.score), amount)
        return np.minimum(costs["APPROVE"], costs["BLOCK"]) - costs["REVIEW"]

    def everywhere(self, part: Bools) -> Bools:
        """From the scored payments to all payments."""
        out = np.zeros(len(self.day), dtype=bool)
        out[self.scored] = part
        return out

    def compete(self, champion: Contender, challenger: Contender, evening: int) -> Contest:
        """On the days that the Challenger has not learned from."""

        def tally(c: Contender) -> Tally:
            review, block = self.everywhere(c.actions.review), self.everywhere(c.actions.block)
            first = challenger.learned_until + 1
            return judge(self.history, evening, first, review, block, self.policy)

        return Contest(evening, tally(champion), tally(challenger))

    def stopped_shares(
        self, stopped: Bools, reference: tuple[int, int], evening: int, window: int
    ) -> tuple[float, float]:
        """(share of the reported frauds stopped lately, what is usual). `stopped`: all payments."""
        caught, day = stopped[self._reported], self.day[self._reported]
        now = caught_share(caught, day, self._reported_day, evening, window)
        usual = usual_share(caught, day, self._reported_day, reference, evening, window)
        return now, usual


def train_until(
    history: History, day: int, cfg: RetrainConfig, base: ModelConfig, trees: int, threads: int
) -> Model:
    """A model from what was known at the end of `day`, with the settings of the first model."""
    recipe: Recipe = cfg.recipe
    params = {**base.lightgbm, "seed": base.seed}
    return retrain(history, day, recipe, params, trees, threads=threads)


def reference_days(base: ModelConfig) -> tuple[int, int]:
    """The week after everything the first model learned from."""
    return base.calibrate.last_day + 1, base.calibrate.last_day + 7
