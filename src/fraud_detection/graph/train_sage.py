"""Train GraphSAGE and turn it into features for the final model.

`python -m fraud_detection.graph.train_sage --raw data/raw --out data/processed`

LightGBM learns how far to trust these scores from its own training days, so on those days they must
come from networks that never trained on them. The training window is split into four one-week
blocks; each block is scored by a network trained on the other three. Later days are scored by a
network trained on the whole window.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import msgspec
import numpy as np
import polars as pl
import torch
from numpy.typing import NDArray
from torch.nn.functional import binary_cross_entropy_with_logits

from fraud_detection.common.config import load_yaml
from fraud_detection.common.device import get_device, seed_everything
from fraud_detection.graph.columns import GNN_FEATURES
from fraud_detection.graph.sage import PaymentSAGE
from fraud_detection.graph.temporal import CASH_OUT, DAY, ECOM, P2P, PaymentGraph, load_graph
from fraud_detection.models.dataset import (
    MATURITY_DAYS,
    Window,
    day_start_ms,
    known_fraud_ids,
    load_start_ms,
)

Ints = NDArray[np.int64]


class SageConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    seed: int
    train: Window
    folds: int
    epochs: int
    negatives_per_fraud: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    side_loss_weight: float

    def __post_init__(self) -> None:
        if self.train.labels_as_of_day - self.train.last_day < MATURITY_DAYS:
            raise ValueError(f"labels need {MATURITY_DAYS} days to mature: {self.train}")


def fit(g: PaymentGraph, frauds: Ints, others: Ints, cfg: SageConfig, seed: int) -> PaymentSAGE:
    """Train on all known frauds and a fresh sample of other payments every epoch."""
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    model = PaymentSAGE().to(g.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    per_epoch = len(frauds) * (1 + cfg.negatives_per_fraud)
    steps = cfg.epochs * -(-per_epoch // cfg.batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, cfg.learning_rate, steps)
    weights = torch.tensor([1.0, cfg.side_loss_weight, cfg.side_loss_weight], device=g.device)
    for _ in range(cfg.epochs):
        sample = rng.choice(others, per_epoch - len(frauds), replace=False)
        event = np.concatenate([frauds, sample])
        target = np.repeat(np.array([1.0, 0.0], dtype=np.float32), [len(frauds), len(sample)])
        order = rng.permutation(len(event))
        for start in range(0, len(order), cfg.batch_size):
            batch = order[start : start + cfg.batch_size]
            logits = model(g, torch.from_numpy(event[batch]).to(g.device))
            y = torch.from_numpy(target[batch]).to(g.device).unsqueeze(1).expand_as(logits)
            loss = (binary_cross_entropy_with_logits(logits, y, reduction="none") * weights).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            schedule.step()
    return model.eval()


@torch.no_grad()
def predict(
    model: PaymentSAGE, g: PaymentGraph, events: Ints, batch_size: int = 4096
) -> NDArray[np.float32]:
    parts = [
        model(g, torch.from_numpy(events[i : i + batch_size]).to(g.device)).cpu().numpy()
        for i in range(0, len(events), batch_size)
    ]
    return np.concatenate(parts) if parts else np.empty((0, len(GNN_FEATURES)), dtype=np.float32)


def known_labels(raw: Path, ids: pl.Series, window: Window) -> NDArray[np.bool_]:
    """Payments reported as fraud by the label cut-off of the training window."""
    labels = pl.read_parquet(raw / "fraud_labels.parquet")
    cutoff = day_start_ms(load_start_ms(raw), window.labels_as_of_day + 1)
    return ids.is_in(known_fraud_ids(labels, cutoff).implode()).to_numpy()


def cross_fit(
    g: PaymentGraph, known: NDArray[np.bool_], start_offset: int, cfg: SageConfig
) -> tuple[PaymentSAGE, NDArray[np.float32]]:
    """The final network, and scores for every payment from the first training day on."""
    day = (g.ts.cpu().numpy() - start_offset) // DAY + 1
    # Card payments in shops and top-ups are not links in this graph.
    linked = np.isin(g.channel.cpu().numpy(), (P2P, CASH_OUT, ECOM))
    first, last = cfg.train.first_day, cfg.train.last_day
    inside = linked & (day >= first) & (day <= last)
    block = (day - first) * cfg.folds // (last - first + 1)
    scores = np.full((len(day), len(GNN_FEATURES)), np.nan, dtype=np.float32)
    for fold in range(cfg.folds):
        rest = inside & (block != fold)
        frauds, others = np.flatnonzero(rest & known), np.flatnonzero(rest & ~known)
        model = fit(g, frauds, others, cfg, cfg.seed + 1 + fold)
        held_out = np.flatnonzero(inside & (block == fold))
        scores[held_out] = predict(model, g, held_out)
    frauds, others = np.flatnonzero(inside & known), np.flatnonzero(inside & ~known)
    final = fit(g, frauds, others, cfg, cfg.seed)
    later = np.flatnonzero(linked & (day > last))
    scores[later] = predict(final, g, later)
    return final, scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/model_gnn.yaml")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--registry", type=Path, default=Path("data/registry"))
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # repeatable matrix products

    started = time.perf_counter()
    cfg = load_yaml(args.config, SageConfig)
    device = get_device()
    ids = pl.read_parquet(
        args.raw / "transactions.parquet", columns=["transaction_id", "event_ts_ms"]
    )
    g = load_graph(args.raw, device)
    known = known_labels(args.raw, ids["transaction_id"], cfg.train)
    # The simulation starts at local midnight; the graph counts from the start of that UTC day.
    start_offset = load_start_ms(args.raw) - int(ids["event_ts_ms"][0]) // DAY * DAY
    model, scores = cross_fit(g, known, start_offset, cfg)

    columns = {n: scores[:, i] for i, n in enumerate(GNN_FEATURES)}
    pl.DataFrame({"transaction_id": ids["transaction_id"], **columns}).write_parquet(
        args.out / "gnn.parquet"
    )
    directory = args.registry / "sage"
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), directory / "sage.pt")
    seconds = time.perf_counter() - started
    metadata = {
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "seconds": round(seconds, 1),
        "parameters": sum(p.numel() for p in model.parameters()),
        "config": msgspec.to_builtins(cfg),
    }
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"GraphSAGE: {cfg.folds + 1} networks on {device.type} in {seconds:.0f}s -> {directory}")


if __name__ == "__main__":
    main()
