"""Payment + state -> features -> model -> decision. The API and the stream worker both use this."""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

import msgspec
import numpy as np
from prometheus_client import Counter

from fraud_detection.common.config import load_yaml
from fraud_detection.common.schemas import PaymentEvent
from fraud_detection.common.settings import Settings
from fraud_detection.decisioning.cost_engine import (
    Action,
    DecisionPolicy,
    decide,
    expected_costs,
    review_value,
)
from fraud_detection.features.offline_replay import load_reference
from fraud_detection.features.processor import FEATURES, FeatureProcessor
from fraud_detection.features.state_backend import EntityState
from fraud_detection.models.export_onnx import OnnxScorer
from fraud_detection.models.registry import ModelFiles, Registry

log = logging.getLogger(__name__)
DECISIONS = Counter(
    "fraud_decisions", "Payments decided, by the model that did it.", ["decision", "model"]
)


class Decision(msgspec.Struct, frozen=True):
    """One scored payment, as published to the decisions topic."""

    payment: PaymentEvent
    decision: Action
    fraud_probability: float
    raw_score: float
    expected_cost_egp: float
    review_value_egp: float  # what a review would save; the budget controller learns from it
    review_price_egp: float  # what a review had to save to be chosen
    model_version: str
    scored_at_ms: int
    # Which side an analyst had frozen. Such a payment is blocked whatever its score.
    frozen: str | None
    # What the model saw. Retraining learns from exactly this. JSON has no NaN: null means unknown.
    features: list[float | None]


class ReadyModel:
    """A model in memory that has already scored once, because the first run is slow."""

    def __init__(self, files: ModelFiles) -> None:
        self.version = files.version
        self.score = OnnxScorer(files.onnx)
        self.calibrator = files.calibrator
        self.score(np.zeros((1, len(FEATURES)), dtype=np.float32))


class Scorer:
    def __init__(
        self,
        model: ModelFiles,
        processor: FeatureProcessor,
        policy: DecisionPolicy,
    ) -> None:
        self._model = ReadyModel(model)
        self._processor = processor
        self._policy = policy

    @classmethod
    def load(cls, settings: Settings) -> Scorer:
        registry = Registry(settings.model_dir)
        return cls(
            registry.files(registry.live_version()),
            FeatureProcessor(load_reference(settings.raw_dir)),
            load_yaml(Path(settings.policy), DecisionPolicy),
        )

    @property
    def version(self) -> str:
        return self._model.version

    async def follow(self, settings: Settings) -> None:
        """Switch whenever the registry names another model. If that fails, the old one stays."""
        registry = Registry(settings.model_dir)
        while True:
            await asyncio.sleep(settings.model_every_s)
            try:
                version = registry.live_version()
                if version != self.version:
                    files = await asyncio.to_thread(registry.files, version)
                    self._model = await asyncio.to_thread(ReadyModel, files)
                    log.info("now scoring with model %s", version)
            except Exception:
                log.exception("could not switch the model; %s stays in service", self.version)

    def __call__(self, payment: PaymentEvent, state: EntityState) -> Decision:
        model = self._model  # one payment, one model, even if `follow` switches meanwhile
        x = np.array([self._processor.extract(payment, state)], dtype=np.float32)
        raw = model.score(x).astype(np.float64)
        probability = float(model.calibrator(raw)[0])
        price = state.review_price
        if price is None:
            price = self._policy.fallback_review_price
        action, cost = decide(self._policy, probability, payment.amount, price)
        costs = expected_costs(self._policy, probability, payment.amount)
        value = review_value(costs)
        if state.frozen is not None:
            # There is nothing left to review, so the budget controller must not learn from it.
            action, cost, value = "BLOCK", costs["BLOCK"], 0.0
        DECISIONS.labels(action, model.version).inc()
        return Decision(
            payment=payment,
            decision=action,
            fraud_probability=probability,
            raw_score=float(raw[0]),
            expected_cost_egp=round(cost, 2),
            review_value_egp=value,
            review_price_egp=price,
            model_version=model.version,
            scored_at_ms=time.time_ns() // 1_000_000,
            frozen=state.frozen,
            features=[None if v != v else v for v in x[0].tolist()],
        )
