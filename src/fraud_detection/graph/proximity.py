"""Closeness to reported accounts, refreshed every hour.

Two views over the last 30 days of transfers and shared devices: personalised PageRank that restarts
at reported accounts, and the number of steps to the nearest one. Merchants and cash agents are left
out because they connect everybody to everybody.
"""

from __future__ import annotations

import multiprocessing as mp

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from fraud_detection.graph.temporal import ACCOUNT, DAY, DEVICE, HOUR, P2P, PaymentGraph

WINDOW = 30 * DAY
RESTART = 0.2
STEPS = 12
FAR = 5  # reported when nothing suspicious lies within four steps


class ProximityTracker:
    """Rebuilds the graph for one refresh time and answers for all nodes at once."""

    def __init__(self, graph: PaymentGraph) -> None:
        ts, channel = graph.ts.cpu().numpy(), graph.channel.cpu().numpy()
        kind = graph.kind.cpu().numpy()
        # Dense numbering of accounts and devices only.
        self.nodes = np.flatnonzero((kind == ACCOUNT) | (kind == DEVICE))
        self.position = np.full(len(kind), -1, dtype=np.int64)
        self.position[self.nodes] = np.arange(len(self.nodes))
        transfer = np.flatnonzero(channel == P2P)
        payer, payee = graph.payer.cpu().numpy(), graph.payee.cpu().numpy()
        self._transfers = (
            ts[transfer],
            self.position[payer[transfer]],
            self.position[payee[transfer]],
        )
        used = np.argsort(graph.phones.ts.cpu().numpy(), kind="stable")
        event = graph.phones.event.cpu().numpy()[used]
        phone = graph.phone.cpu().numpy()
        self._devices = (
            ts[event],
            self.position[payer[event]],
            self.position[phone[event]],
        )
        self._suspect_from = graph.suspect_from.cpu().numpy()[self.nodes]

    def at(self, now: int) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """PageRank relative to an even spread, and steps to the nearest suspect, as of `now`."""
        n = len(self.nodes)
        seeds = self._suspect_from < now
        if not seeds.any():
            return np.zeros(n, dtype=np.float32), np.full(n, FAR, dtype=np.float32)
        left, right = [], []
        for ts, a, b in (self._transfers, self._devices):
            low, high = np.searchsorted(ts, [now - WINDOW, now])
            left.append(a[low:high])
            right.append(b[low:high])
        a, b = np.concatenate(left), np.concatenate(right)
        ones = np.ones(2 * len(a), dtype=np.float32)
        links = sp.csr_array((ones, (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(n, n))
        links.data = np.log1p(links.data)  # repeated payments strengthen a link, but slowly

        strength = np.asarray(links.sum(axis=0)).ravel()
        spread = 1.0 / np.maximum(strength, 1e-9)
        restart = seeds / seeds.sum()
        rank = restart.copy()
        for _ in range(STEPS):
            rank = RESTART * restart + (1 - RESTART) * (links @ (rank * spread))

        steps = np.full(n, FAR, dtype=np.float32)
        steps[seeds] = 0
        frontier = seeds.astype(np.float32)
        for step in range(1, FAR):
            frontier = ((links @ frontier) > 0).astype(np.float32)
            steps = np.where((frontier > 0) & (steps == FAR), step, steps)
        return (rank * n).astype(np.float32), steps.astype(np.float32)


def proximity_features(
    graph: PaymentGraph, events: NDArray[np.int64], workers: int = 6
) -> dict[str, NDArray[np.float32]]:
    """PageRank and distance for the payer and payee of each payment, from the last full hour."""
    tracker = ProximityTracker(graph)
    hour = graph.ts.cpu().numpy()[events] // HOUR
    sides = {
        "payer": tracker.position[graph.payer.cpu().numpy()[events]],
        "payee": tracker.position[graph.payee.cpu().numpy()[events]],
    }
    out = {
        f"{side}_{name}": np.full(len(events), np.nan, dtype=np.float32)
        for side in sides
        for name in ("fraud_pagerank", "steps_to_fraud")
    }
    bounds = np.append(np.flatnonzero(np.diff(hour, prepend=-1)), len(hour))
    ranges = list(zip(bounds[:-1].tolist(), bounds[1:].tolist(), strict=True))
    jobs = [
        (int(hour[low]) * HOUR, sides["payer"][low:high], sides["payee"][low:high])
        for low, high in ranges
    ]
    if workers == 1:
        _set_tracker(tracker)
        parts = [_lookup(*job) for job in jobs]
    else:
        with mp.get_context("spawn").Pool(workers, _set_tracker, (tracker,)) as pool:
            parts = pool.starmap(_lookup, jobs, chunksize=24)
    for (low, high), part in zip(ranges, parts, strict=True):
        for name, values in part.items():
            out[name][low:high] = values
    return out


_tracker: ProximityTracker


def _set_tracker(tracker: ProximityTracker) -> None:
    global _tracker
    _tracker = tracker


def _lookup(
    now: int, payer: NDArray[np.int64], payee: NDArray[np.int64]
) -> dict[str, NDArray[np.float32]]:
    rank, steps = _tracker.at(now)
    out = {}
    for side, here in (("payer", payer), ("payee", payee)):
        known = here >= 0  # merchants are not in this graph
        out[f"{side}_fraud_pagerank"] = np.where(known, np.log10(rank[here] + 1e-3), np.nan)
        out[f"{side}_steps_to_fraud"] = np.where(known, steps[here], np.nan)
    return out
