"""A small simulated world shared by the tests."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import msgspec
import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray
from services import database_schema, delete_topics, need, redis_namespace

from fraud_detection.common.config import load_yaml
from fraud_detection.common.settings import Settings
from fraud_detection.features.offline_replay import events_from, load_reference, replay
from fraud_detection.features.processor import FEATURES, FeatureProcessor
from fraud_detection.features.state_backend import InMemoryBackend
from fraud_detection.models.dataset import Window, build_slice
from fraud_detection.models.export_onnx import convert
from fraud_detection.models.train_lgbm import ModelConfig, train
from fraud_detection.simulator.config import SimulatorConfig
from fraud_detection.simulator.runner import simulate

ROOT = Path(__file__).resolve().parents[1]


SMALL_MODEL = ModelConfig(
    seed=1,
    train=Window(3, 18, 25),
    early_stop=Window(19, 23, 30),
    calibrate=Window(24, 29, 36),
    lightgbm={"learning_rate": 0.1, "num_leaves": 15, "min_data_in_leaf": 20},
    num_boost_round=60,
    early_stopping_rounds=20,
    num_threads=2,
)


def small_config(seed: int = 7) -> SimulatorConfig:
    cfg = load_yaml(ROOT / "configs/simulator.yaml", SimulatorConfig)
    replace = msgspec.structs.replace
    return replace(
        cfg,
        seed=seed,
        days=40,
        drift_day=30,
        population=replace(cfg.population, accounts=1500, merchants=150, cash_agents=40),
        legit=replace(cfg.legit, savings_groups=10),
        fraud=replace(cfg.fraud, rings=8, ato_per_day=4, app_scam_per_day=4),
    )


@dataclass(frozen=True)
class World:
    cfg: SimulatorConfig
    tables: dict[str, pl.DataFrame]
    raw: Path
    processor: FeatureProcessor
    features: NDArray[np.float32]


@pytest.fixture(scope="session")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    cfg = small_config()
    tables = simulate(cfg)
    raw = tmp_path_factory.mktemp("raw")
    for name, frame in tables.items():
        frame.write_parquet(raw / f"{name}.parquet")
    (raw / "manifest.json").write_text(json.dumps({"start_ms": cfg.start_ms}))
    processor = FeatureProcessor(load_reference(raw))
    tx = tables["transactions"]
    features = replay(events_from(tx), processor, InMemoryBackend(), len(tx))
    return World(cfg, tables, raw, processor, features)


@pytest.fixture(scope="session")
def model_dir(world: World, tmp_path_factory: pytest.TempPathFactory) -> Path:
    tx = world.tables["transactions"]
    frame = pl.concat(
        [
            tx.select("transaction_id", "event_ts_ms"),
            pl.DataFrame({n: world.features[:, i] for i, n in enumerate(FEATURES)}),
        ],
        how="horizontal",
    )
    cfg = SMALL_MODEL
    labels, start = world.tables["fraud_labels"], world.cfg.start_ms
    fitted = train(
        cfg,
        *(build_slice(frame, labels, start, w) for w in (cfg.train, cfg.early_stop, cfg.calibrate)),
    )
    directory: Path = tmp_path_factory.mktemp("registry")
    fitted.save(directory)
    (directory / "model.onnx").write_bytes(convert(fitted.booster))
    trees = {"trees": fitted.booster.best_iteration}
    (directory / "metadata.json").write_text(json.dumps(trees))
    return directory


@pytest.fixture
def live(world: World, model_dir: Path) -> Iterator[Settings]:
    need(19092, "Redpanda")
    with redis_namespace() as base, database_schema(base.database_url) as url:
        settings = msgspec.structs.replace(
            base,
            topic_prefix=base.redis_prefix.replace(":", "."),
            database_url=url,
            raw_dir=world.raw,
            model_dir=model_dir,
            policy=ROOT / "configs/decision_policy.yaml",
        )
        try:
            yield settings
        finally:
            asyncio.run(delete_topics(settings))
