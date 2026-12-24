"""Where the live services find each other. Every value can be set in the environment."""

from __future__ import annotations

import os
from pathlib import Path

import msgspec


class Settings(msgspec.Struct, frozen=True):
    redis_url: str = "redis://localhost:6379/0"
    redis_prefix: str = "fraud:"
    kafka_bootstrap: str = "localhost:19092"
    topic_prefix: str = "events."
    database_url: str = "postgresql://fraud:fraud_dev_only@localhost:5432/fraud"
    price_every_s: float = 5.0  # how often the review price is refreshed
    feedback_every_s: float = 0.25  # how often new verdicts are looked for
    review_api_url: str = "http://localhost:8001"
    raw_dir: Path = Path("data/raw")
    model_dir: Path = Path("data/registry/tabular")
    policy: Path = Path("configs/decision_policy.yaml")

    @classmethod
    def from_env(cls) -> Settings:
        """`FRAUD_REDIS_URL` sets `redis_url`, and so on."""
        names = {f: f"FRAUD_{f.upper()}" for f in cls.__struct_fields__}
        found = {f: os.environ[name] for f, name in names.items() if name in os.environ}
        return msgspec.convert(found, cls, strict=False, dec_hook=lambda kind, value: kind(value))
