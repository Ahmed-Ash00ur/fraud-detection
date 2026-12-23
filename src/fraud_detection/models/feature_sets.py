"""Which columns each model may use. Every set contains the previous one."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from fraud_detection.features.processor import FEATURES
from fraud_detection.graph.columns import GNN_FEATURES, GRAPH_FEATURES, REPORT_FEATURES

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "tabular": FEATURES,
    "reports": (*FEATURES, *REPORT_FEATURES),
    "graph": (*FEATURES, *REPORT_FEATURES, *GRAPH_FEATURES),
    "hybrid": (*FEATURES, *REPORT_FEATURES, *GRAPH_FEATURES, *GNN_FEATURES),
}
TITLES = {
    "tabular": "M1 Tabular",
    "reports": "M1b + report history",
    "graph": "M2 + graph features",
    "hybrid": "M3 + GraphSAGE",
}
_FILES = {"reports": "graph.parquet", "graph": "graph.parquet", "hybrid": "gnn.parquet"}


def load_features(processed: Path, feature_set: str) -> pl.DataFrame:
    """Everything the set needs, one row per payment. All files share the same row order."""
    frame = pl.read_parquet(processed / "features.parquet")
    names = list(FEATURE_SETS)
    wanted = names[: names.index(feature_set) + 1]
    for file in dict.fromkeys(_FILES[n] for n in wanted if n in _FILES):
        extra = pl.read_parquet(processed / file)
        if not extra["transaction_id"].equals(frame["transaction_id"]):
            raise ValueError(f"{file} was built from other payments than features.parquet")
        frame = pl.concat([frame, extra.drop("transaction_id")], how="horizontal")
    return frame
