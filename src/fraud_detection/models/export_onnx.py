"""Convert a trained LightGBM model to ONNX and check that both give the same scores.

`python -m fraud_detection.models.export_onnx --features hybrid`
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType

from fraud_detection.models.feature_sets import FEATURE_SETS, load_features
from fraud_detection.models.registry import Registry
from fraud_detection.models.train_lgbm import Model

MAX_DIFFERENCE = 1e-5


def convert(booster: lgb.Booster) -> bytes:
    inputs = [("features", FloatTensorType([None, booster.num_feature()]))]
    # Without a name the converter makes up a random one, and one model would get many versions.
    onnx = convert_lightgbm(booster, name="fraud", initial_types=inputs, zipmap=False)
    data: bytes = onnx.SerializeToString()
    return data


class OnnxScorer:
    """Scores with ONNX Runtime on one CPU thread, as the live services do."""

    def __init__(self, model: bytes) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self._session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])

    def __call__(self, x: NDArray[np.float32]) -> NDArray[np.float32]:
        probability = self._session.run(["probabilities"], {"features": x})[0]
        return np.asarray(probability, dtype=np.float32)[:, 1]


def largest_difference(booster: lgb.Booster, model: bytes, x: NDArray[np.float32]) -> float:
    native = np.asarray(booster.predict(x), dtype=np.float64)
    return float(np.abs(native - OnnxScorer(model)(x)).max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--registry", type=Path, default=Path("data/registry"))
    parser.add_argument("--features", choices=list(FEATURE_SETS), default="hybrid")
    args = parser.parse_args()

    columns = FEATURE_SETS[args.features]
    directory = args.registry / args.features
    booster = Model.load(directory, columns).booster
    model = convert(booster)
    x = load_features(args.processed, args.features).select(columns).to_numpy()
    difference = largest_difference(booster, model, x)
    if difference > MAX_DIFFERENCE:
        raise SystemExit(f"ONNX differs from LightGBM by {difference:.1e}")
    (directory / "model.onnx").write_bytes(model)
    Registry(directory).reset()
    size = len(model) / 1e6
    print(f"{directory}/model.onnx: {size:.1f} MB, largest difference {difference:.1e}", end=" ")
    print(f"over {len(x)} payments")


if __name__ == "__main__":
    main()
