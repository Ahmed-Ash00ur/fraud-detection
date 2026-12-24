"""Payment + state -> features -> model -> decision. The API and the stream worker both use this."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import msgspec
import numpy as np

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
from fraud_detection.features.processor import FeatureProcessor
from fraud_detection.features.state_backend import EntityState
from fraud_detection.models.export_onnx import OnnxScorer
from fraud_detection.models.train_lgbm import Calibrator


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
    # Kept for REVIEW and BLOCK, so the sink can explain them. JSON has no NaN: null means unknown.
    features: list[float | None] | None


class Scorer:
    def __init__(
        self,
        model: bytes,
        calibrator: Calibrator,
        processor: FeatureProcessor,
        policy: DecisionPolicy,
    ) -> None:
        self.version = hashlib.sha256(model).hexdigest()[:12]
        self._score = OnnxScorer(model)
        self._calibrator = calibrator
        self._processor = processor
        self._policy = policy

    @classmethod
    def load(cls, settings: Settings) -> Scorer:
        path = settings.model_dir / "model.onnx"
        if not path.exists():
            raise SystemExit(f"{path} is missing: run `make export`")
        raw = (settings.model_dir / "calibrator.json").read_bytes()
        return cls(
            path.read_bytes(),
            msgspec.json.decode(raw, type=Calibrator),
            FeatureProcessor(load_reference(settings.raw_dir)),
            load_yaml(Path(settings.policy), DecisionPolicy),
        )

    def __call__(self, payment: PaymentEvent, state: EntityState) -> Decision:
        x = np.array([self._processor.extract(payment, state)], dtype=np.float32)
        raw = self._score(x).astype(np.float64)
        probability = float(self._calibrator(raw)[0])
        price = state.review_price
        if price is None:
            price = self._policy.fallback_review_price
        action, cost = decide(self._policy, probability, payment.amount, price)
        costs = expected_costs(self._policy, probability, payment.amount)
        value = review_value(costs)
        if state.frozen is not None:
            # There is nothing left to review, so the budget controller must not learn from it.
            action, cost, value = "BLOCK", costs["BLOCK"], 0.0
        return Decision(
            payment=payment,
            decision=action,
            fraud_probability=probability,
            raw_score=float(raw[0]),
            expected_cost_egp=round(cost, 2),
            review_value_egp=value,
            review_price_egp=price,
            model_version=self.version,
            scored_at_ms=time.time_ns() // 1_000_000,
            frozen=state.frozen,
            features=None
            if action == "APPROVE"
            else [None if np.isnan(v) else float(v) for v in x[0]],
        )
