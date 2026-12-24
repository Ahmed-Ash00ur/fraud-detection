"""LightGBM on one of the feature sets, calibrated on a later, matured window.

`python -m fraud_detection.models.train_lgbm --features tabular`
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import msgspec
import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.isotonic import IsotonicRegression

from fraud_detection.common.config import load_yaml
from fraud_detection.features.processor import FEATURES
from fraud_detection.models.dataset import MATURITY_DAYS, Slice, Window, build_slice, load_start_ms
from fraud_detection.models.feature_sets import FEATURE_SETS, load_features

CATEGORICAL = ["channel_id", "auth_method_id"]


class ModelConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    seed: int
    train: Window
    early_stop: Window
    calibrate: Window
    lightgbm: dict[str, float | int]
    num_boost_round: int
    early_stopping_rounds: int
    num_threads: int

    def __post_init__(self) -> None:
        for window in (self.train, self.early_stop, self.calibrate):
            if window.labels_as_of_day - window.last_day < MATURITY_DAYS:
                raise ValueError(f"labels need {MATURITY_DAYS} days to mature: {window}")


class Calibrator(msgspec.Struct, frozen=True):
    """Isotonic curve stored as plain numbers, so loading a model never unpickles code."""

    x: list[float]
    y: list[float]

    @classmethod
    def fit(
        cls,
        scores: NDArray[np.float64],
        y: NDArray[np.int8],
        weight: NDArray[np.float64] | None = None,
    ) -> Calibrator:
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(scores, y, sample_weight=weight)
        return cls(iso.X_thresholds_.tolist(), iso.y_thresholds_.tolist())

    def __call__(self, scores: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.interp(scores, self.x, self.y)


class Model:
    """A booster with its calibrator."""

    def __init__(self, booster: lgb.Booster, calibrator: Calibrator) -> None:
        self.booster = booster
        self.calibrator = calibrator

    def score(self, x: NDArray[np.float32]) -> NDArray[np.float64]:
        """Uncalibrated score, used for ranking because calibration creates ties."""
        return np.asarray(self.booster.predict(x), dtype=np.float64)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(directory / "model.txt")
        (directory / "calibrator.json").write_bytes(msgspec.json.encode(self.calibrator))

    @classmethod
    def load(cls, directory: Path, columns: tuple[str, ...] = FEATURES) -> Model:
        booster = lgb.Booster(model_file=directory / "model.txt")
        if tuple(booster.feature_name()) != columns:
            raise ValueError("the saved model was trained on a different feature list")
        raw = (directory / "calibrator.json").read_bytes()
        return cls(booster, msgspec.json.decode(raw, type=Calibrator))


def train(
    cfg: ModelConfig,
    train_set: Slice,
    stop_set: Slice,
    calibration_set: Slice,
    *,
    columns: tuple[str, ...] = FEATURES,
) -> Model:
    params = {
        **cfg.lightgbm,
        "objective": "binary",
        "metric": "average_precision",
        "seed": cfg.seed,
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": cfg.num_threads,
        "verbosity": -1,
    }
    data = lgb.Dataset(
        train_set.x, train_set.y, feature_name=list(columns), categorical_feature=CATEGORICAL
    )
    booster = lgb.train(
        params,
        data,
        num_boost_round=cfg.num_boost_round,
        valid_sets=[lgb.Dataset(stop_set.x, stop_set.y, reference=data)],
        callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, verbose=False)],
    )
    scores = np.asarray(booster.predict(calibration_set.x), dtype=np.float64)
    return Model(booster, Calibrator.fit(scores, calibration_set.y))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/model.yaml")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--registry", type=Path, default=Path("data/registry"))
    parser.add_argument("--features", choices=list(FEATURE_SETS), default="tabular")
    args = parser.parse_args()

    started = time.perf_counter()
    cfg = load_yaml(args.config, ModelConfig)
    columns = FEATURE_SETS[args.features]
    directory = args.registry / args.features
    features = load_features(args.processed, args.features)
    labels = pl.read_parquet(args.raw / "fraud_labels.parquet")
    start_ms = load_start_ms(args.raw)
    slices = [
        build_slice(features, labels, start_ms, w, columns)
        for w in (cfg.train, cfg.early_stop, cfg.calibrate)
    ]
    model = train(cfg, *slices, columns=columns)
    model.save(directory)
    gain = model.booster.feature_importance("gain")
    order = np.argsort(gain)[::-1]
    metadata = {
        "trees": model.booster.best_iteration,
        "rows": [len(s.y) for s in slices],
        "known_frauds": [int(s.y.sum()) for s in slices],
        "gain_share": {columns[i]: round(float(gain[i] / gain.sum()), 4) for i in order},
    }
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    top = {columns[i]: metadata["gain_share"][columns[i]] for i in order[:10]}  # type: ignore[index]
    print(json.dumps({**metadata, "gain_share": top}, indent=2))
    print(f"trained in {time.perf_counter() - started:.1f}s -> {directory}")


if __name__ == "__main__":
    main()
