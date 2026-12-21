"""A small simulated world shared by the tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import msgspec
import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

from fraud_detection.common.config import load_yaml
from fraud_detection.features.offline_replay import events_from, load_reference, replay
from fraud_detection.features.processor import FeatureProcessor
from fraud_detection.features.state_backend import InMemoryBackend
from fraud_detection.simulator.config import SimulatorConfig
from fraud_detection.simulator.runner import simulate

ROOT = Path(__file__).resolve().parents[1]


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
    processor = FeatureProcessor(load_reference(raw))
    tx = tables["transactions"]
    features = replay(events_from(tx), processor, InMemoryBackend(), len(tx))
    return World(cfg, tables, raw, processor, features)
