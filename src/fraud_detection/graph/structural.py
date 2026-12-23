"""Report history and explicit graph features for each payment.

`python -m fraud_detection.graph.structural --raw data/raw --out data/processed`
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numpy.typing import NDArray
from torch import Tensor

from fraud_detection.common.device import get_device
from fraud_detection.graph.columns import (
    GRAPH_FEATURES,
    PAIR_FEATURES,
    REPORT_FEATURES,
    SIDE_FEATURES,
)
from fraud_detection.graph.proximity import proximity_features
from fraud_detection.graph.temporal import ACCOUNT, DAY, PaymentGraph, load_graph

MONTH = 30 * DAY
NEIGHBOURS = 20
CHUNK = 32_768
NAN = float("nan")


def _count_distinct(values: Tensor, valid: Tensor) -> Tensor:
    """Distinct valid values in each row."""
    ordered = torch.where(valid, values, -1).sort(dim=1).values
    changed = torch.ones_like(ordered, dtype=torch.bool)
    changed[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    return (changed & (ordered >= 0)).sum(1).float()


class _Side:
    """The neighbourhood of one end of a payment, as known at the last refresh."""

    def __init__(self, g: PaymentGraph, node: Tensor, t: Tensor) -> None:
        self.g, self.node, self.t = g, node, t
        into, self.in_ok = g.inflow.recent(node, t, NEIGHBOURS, MONTH)
        out, self.out_ok = g.outflow.recent(node, t, NEIGHBOURS, MONTH)
        self.into = into
        self.senders, self.receivers = g.inflow.other[into], g.outflow.other[out]
        self.neighbours = torch.cat([self.senders, self.receivers], 1)
        self.ok = torch.cat([self.in_ok, self.out_ok], 1)
        phones, self.phone_ok = g.phones.recent(node, t, 4, MONTH)
        self.phones = g.phones.other[phones]

    def features(self) -> list[Tensor]:
        g, node, t = self.g, self.node, self.t
        later = t.unsqueeze(1)
        in_links, _ = g.inflow.totals(node, t, MONTH)
        out_links, _ = g.outflow.totals(node, t, MONTH)
        received = g.inflow.totals(node, t, 7 * DAY)[1]
        sent = g.outflow.totals(node, t, 7 * DAY)[1]

        def share(hit: Tensor, among: Tensor) -> Tensor:
            total = among.sum(1).float()
            return torch.where(total > 0, (hit & among).sum(1) / total.clamp(min=1), NAN)

        same = self.senders.unsqueeze(2) == self.senders.unsqueeze(1)
        repeats = (same & self.in_ok.unsqueeze(1)).sum(2) > 1
        accounts = self.ok & (g.kind[self.neighbours] == ACCOUNT)
        young = later - g.created[self.neighbours] < 90 * DAY
        suspect = g.is_suspect(self.neighbours, later)

        flat, when = self.phones.reshape(-1), t.repeat_interleave(self.phones.shape[1])
        users, users_ok = g.users.recent(flat, when, 10, MONTH)
        peers = g.users.other[users].reshape(len(node), -1)
        peers_ok = (users_ok & self.phone_ok.reshape(-1, 1)).reshape(len(node), -1)
        peers_ok = peers_ok & (peers != node.unsqueeze(1))

        fresh = self.in_ok & (g.inflow.ts[self.into] >= later - DAY)
        depth = torch.where(fresh, g.flow_depth[g.inflow.event[self.into]], 0).amax(1).float()
        return [
            in_links,
            out_links,
            torch.log((sent + 100) / (received + 100)),
            share(repeats, self.in_ok),
            share(young, accounts),
            share(suspect, accounts),
            _count_distinct(peers, peers_ok),
            _count_distinct(peers, peers_ok & g.is_suspect(peers, later)),
            depth,
        ]


def _chunk(g: PaymentGraph, event: Tensor) -> tuple[Tensor, Tensor]:
    t = g.snapshot(event)
    payer, payee = g.payer[event], g.payee[event]

    def reports(node: Tensor) -> Tensor:
        count = g.reports.totals(node.clamp(min=0), t, MONTH)[0]
        return torch.where(node >= 0, count, NAN)

    payee_reports = reports(payee)
    paid = g.inflow.totals(payee, t, MONTH)[0]
    history = [
        reports(payer),
        payee_reports,
        payee_reports / paid.clamp(min=1),
        reports(g.phone[event]),
        reports(g.subnet[event]),
    ]

    a, b = _Side(g, payer, t), _Side(g, payee, t)
    to_account = g.kind[payee] == ACCOUNT
    shared = a.neighbours.unsqueeze(2) == b.neighbours.unsqueeze(1)
    shared = shared & a.ok.unsqueeze(2) & b.ok.unsqueeze(1)
    phones = a.phones.unsqueeze(2) == b.phones.unsqueeze(1)
    phones = phones & a.phone_ok.unsqueeze(2) & b.phone_ok.unsqueeze(1)
    paid_back = (b.receivers == payer.unsqueeze(1)) & b.out_ok
    pair = [
        shared.any(2).sum(1).float(),
        phones.any(2).any(1).float(),
        paid_back.any(1).float(),
    ]
    only_accounts = [torch.where(to_account, x, NAN) for x in (*b.features(), *pair)]
    structure = [*a.features(), *only_accounts]
    return torch.stack(history, 1), torch.stack(structure, 1)


@torch.no_grad()
def graph_features(g: PaymentGraph, events: NDArray[np.int64], workers: int = 6) -> pl.DataFrame:
    """Report and graph features of the given payments, one row each, in the given order."""
    history, structure = [], []
    for start in range(0, len(events), CHUNK):
        event = torch.from_numpy(events[start : start + CHUNK]).to(g.device)
        h, s = _chunk(g, event)
        history.append(h.cpu().numpy())
        structure.append(s.cpu().numpy())
    past, shape = np.concatenate(history), np.concatenate(structure)
    names = [
        *(f"{side}_{n}" for side in ("payer", "payee") for n in SIDE_FEATURES),
        *PAIR_FEATURES,
    ]
    columns = {n: past[:, i] for i, n in enumerate(REPORT_FEATURES)}
    columns |= {n: shape[:, i] for i, n in enumerate(names)}
    columns |= proximity_features(g, events, workers)
    return pl.DataFrame(columns).select(*REPORT_FEATURES, *GRAPH_FEATURES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    started = time.perf_counter()
    graph = load_graph(args.raw, get_device())
    loaded = time.perf_counter()
    features = graph_features(graph, np.arange(len(graph.ts)))
    ids = pl.read_parquet(args.raw / "transactions.parquet", columns=["transaction_id"])
    args.out.mkdir(parents=True, exist_ok=True)
    pl.concat([ids, features], how="horizontal").write_parquet(args.out / "graph.parquet")
    print(
        f"{len(features)} rows x {features.width} graph features on {graph.device.type}: "
        f"load {loaded - started:.1f}s, compute {time.perf_counter() - loaded:.1f}s"
    )


if __name__ == "__main__":
    main()
