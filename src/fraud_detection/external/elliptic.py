"""The Elliptic Bitcoin dataset, restricted to what was known when a transaction was made.

In December 2026 the publishers warned that columns f23-f94 and f131-f166 contain information from
after the transaction. We keep f2-f22 and build neighbour information ourselves, only from
parents: the transactions whose outputs are being spent, which are always older.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

Floats = NDArray[np.float32]
Ints = NDArray[np.int64]

OWN = tuple(f"f{i}" for i in range(2, 23))
EVERYTHING = tuple(f"f{i}" for i in range(2, 167))
STATISTICS = ("mean", "std", "min", "max")
ANCESTOR_FEATURES = (
    "parents",
    "grandparent_links",
    "chain_length",
    *(f"parent_{s}_{f}" for s in STATISTICS for f in OWN),
    *(f"grandparent_mean_{f}" for f in OWN),
)


@dataclass
class Elliptic:
    step: Ints
    label: Ints  # 1 illicit, 0 licit, -1 unknown
    x: Floats  # f2-f166
    parent: Ints  # one entry per link
    child: Ints

    @property
    def own(self) -> Floats:
        return self.x[:, : len(OWN)]


def load(directory: Path) -> Elliptic:
    features = pl.read_csv(directory / "elliptic_txs_features.csv", has_header=False)
    if features.width != 167:
        raise ValueError(f"expected an id and 166 features, found {features.width} columns")
    ids = features.to_series(0).alias("txId")
    classes = pl.read_csv(directory / "elliptic_txs_classes.csv")
    found = ids.to_frame().join(classes, on="txId", how="left", maintain_order="left")
    codes = {"1": 1, "2": 0, "unknown": -1}
    label = found["class"].replace_strict(codes, return_dtype=pl.Int64).to_numpy()
    links = pl.read_csv(directory / "elliptic_txs_edgelist.csv")
    number = ids.to_frame().with_row_index("n").with_columns(pl.col("n").cast(pl.Int64))

    def end(column: str) -> Ints:
        joined = links.join(
            number, left_on=column, right_on="txId", how="left", maintain_order="left"
        )
        return joined["n"].to_numpy()

    return Elliptic(
        step=features.to_series(1).to_numpy(),
        label=label,
        x=features[:, 2:].to_numpy().astype(np.float32),
        parent=end("txId1"),
        child=end("txId2"),
    )


def over_parents(values: Floats, parent: Ints, child: Ints) -> dict[str, Floats]:
    """Statistics of `values` over each transaction's parents; NaN when it has none."""
    order = np.argsort(child, kind="stable")
    owner, start, count = np.unique(child[order], return_index=True, return_counts=True)
    v = values[parent[order]].astype(np.float64)
    n = count[:, None]
    mean = np.add.reduceat(v, start) / n
    square = np.add.reduceat(v * v, start) / n
    found = {
        "mean": mean,
        "std": np.sqrt(np.maximum(square - mean**2, 0)),
        "min": np.minimum.reduceat(v, start),
        "max": np.maximum.reduceat(v, start),
    }
    out = {}
    for name, stat in found.items():
        out[name] = np.full(values.shape, np.nan, dtype=np.float32)
        out[name][owner] = stat
    return out


def chain_length(n: int, parent: Ints, child: Ints) -> Ints:
    """Links in the longest path of ancestors that ends in each transaction."""
    length = np.zeros(n, dtype=np.int64)
    waiting = np.bincount(child, minlength=n)
    order = np.argsort(parent, kind="stable")
    children = child[order]
    start = np.searchsorted(parent[order], np.arange(n + 1))
    ready = np.flatnonzero(waiting == 0).tolist()
    done = 0
    while ready:
        node = ready.pop()
        done += 1
        for c in children[start[node] : start[node + 1]].tolist():
            length[c] = max(length[c], length[node] + 1)
            waiting[c] -= 1
            if waiting[c] == 0:
                ready.append(c)
    if done != n:
        raise ValueError("the links contain a cycle, so they do not follow time")
    return length


def ancestor_features(d: Elliptic) -> Floats:
    """Columns in the order of ANCESTOR_FEATURES."""
    n = len(d.step)
    parents = np.bincount(d.child, minlength=n)
    grandparents = np.bincount(d.child, weights=parents[d.parent], minlength=n)
    first = over_parents(d.own, d.parent, d.child)
    known = parents[d.parent] > 0  # parents that have parents of their own in the data
    second = over_parents(first["mean"], d.parent[known], d.child[known])
    counts = np.stack([parents, grandparents, chain_length(n, d.parent, d.child)], 1)
    blocks = [counts, *(first[s] for s in STATISTICS), second["mean"]]
    return np.concatenate(blocks, 1).astype(np.float32)
