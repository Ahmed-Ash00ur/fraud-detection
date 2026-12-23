"""The payment graph as it was known at any moment.

Accounts, merchants, devices and subnets share one integer node space. Links are stored per owner in
time order, so "the last k links of this node before time t" is a binary search. Every lookup is
strictly before its cut-off, which is what keeps the future out of the features.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import Tensor

from fraud_detection.common.schemas import (
    CARD_ECOM,
    CHANNELS,
    P2P_INSTANT,
    WALLET_CASH_OUT,
)

MINUTE = 60_000
HOUR = 60 * MINUTE
DAY = 24 * HOUR
REFRESH_MS = MINUTE  # the graph is refreshed once a minute, online and offline (PLAN.md §0.6)
SPAN = 1 << 34  # larger than any time offset (198 days), so (node, time) packs into one integer
NEVER = SPAN - 1
P2P, CASH_OUT, ECOM = (CHANNELS.index(c) for c in (P2P_INSTANT, WALLET_CASH_OUT, CARD_ECOM))
ACCOUNT, MERCHANT, DEVICE, SUBNET = range(4)


class Relation:
    """Links owned by a node, sorted by owner and then by time."""

    def __init__(self, owner: Tensor, other: Tensor, ts: Tensor, event: Tensor, amount: Tensor):
        key = owner * SPAN + ts
        # Stable, so links in the same millisecond keep their order in the file.
        self.key, order = torch.sort(key, stable=True)
        self.other = other[order]
        self.ts = ts[order]
        self.event = event[order]
        self.amount = amount[order].float()
        zero = torch.zeros(1, dtype=torch.float64, device=key.device)
        self._running = torch.cat([zero, amount[order].double().cumsum(0)])

    def _before(self, node: Tensor, t: Tensor) -> Tensor:
        """Index just after the node's last link strictly before `t`."""
        return torch.searchsorted(self.key, node * SPAN + t.clamp(min=0))

    def totals(self, node: Tensor, t: Tensor, window: int) -> tuple[Tensor, Tensor]:
        """Number of links and summed amount in [t - window, t)."""
        low, high = self._before(node, t - window), self._before(node, t)
        return (high - low).float(), (self._running[high] - self._running[low]).float()

    def recent(self, node: Tensor, t: Tensor, k: int, window: int) -> tuple[Tensor, Tensor]:
        """Positions of the node's last `k` links in [t - window, t), newest first, and a mask."""
        low, high = self._before(node, t - window), self._before(node, t)
        index = high.unsqueeze(-1) - 1 - torch.arange(k, device=node.device)
        valid = index >= low.unsqueeze(-1)
        return torch.where(valid, index, 0), valid


@dataclass
class PaymentGraph:
    """Payments, their links and what had been reported by when. Times are offsets in ms."""

    device: torch.device
    # one entry per payment
    ts: Tensor
    channel: Tensor
    payer: Tensor
    payee: Tensor
    phone: Tensor  # device node, -1 when the payment has none
    subnet: Tensor
    amount: Tensor
    reported_at: Tensor  # NEVER when no report exists
    flow_depth: Tensor
    # one entry per node
    kind: Tensor
    created: Tensor
    tier: Tensor
    suspect_from: Tensor  # when an account was first named in a report
    # links
    inflow: Relation  # owner is paid by other
    outflow: Relation  # owner pays other
    phones: Relation  # account used device, at most once a day
    users: Relation  # device was used by account
    reports: Relation  # node was involved in a reported fraud

    def snapshot(self, event: Tensor) -> Tensor:
        """Time of the last graph refresh before each payment."""
        return self.ts[event] // REFRESH_MS * REFRESH_MS

    def is_suspect(self, node: Tensor, t: Tensor) -> Tensor:
        return self.suspect_from[node] < t


def flow_depth(
    ts: np.ndarray, payer: np.ndarray, payee: np.ndarray, amount: np.ndarray, window: int = DAY
) -> np.ndarray:
    """How many transfers in a row moved this money along.

    A payment continues an earlier one if its payer received at least half of its amount in a single
    transfer during the last day. Only strictly earlier transfers count.
    """
    received: dict[int, deque[tuple[int, float, int]]] = defaultdict(deque)
    depth = np.ones(len(ts), dtype=np.int64)
    rows = zip(ts.tolist(), payer.tolist(), payee.tolist(), amount.tolist(), strict=True)
    for i, (now, source, target, value) in enumerate(rows):
        best = 0
        incoming = received.get(source)
        if incoming:
            while incoming and incoming[0][0] < now - window:
                incoming.popleft()
            for when, got, hops in incoming:
                if when < now and got >= 0.5 * value and hops > best:
                    best = hops
        depth[i] = best + 1
        received[target].append((now, value, best + 1))
    return depth


def load_graph(raw: Path, device: torch.device) -> PaymentGraph:
    tx = pl.read_parquet(raw / "transactions.parquet")
    labels = pl.read_parquet(raw / "fraud_labels.parquet")
    accounts = pl.read_parquet(raw / "accounts.parquet")
    merchants = pl.read_parquet(raw / "merchants.parquet")
    devices = pl.read_parquet(raw / "devices.parquet")
    return build_graph(tx, labels, accounts, merchants, devices, device)


def build_graph(
    tx: pl.DataFrame,
    labels: pl.DataFrame,
    accounts: pl.DataFrame,
    merchants: pl.DataFrame,
    devices: pl.DataFrame,
    device: torch.device,
) -> PaymentGraph:
    """Number the nodes and index the links. `tx` must be in time order."""
    subnets = tx["ip_subnet_24"].drop_nulls().unique().sort()
    names = [accounts["account_id"], merchants["merchant_id"], devices["device_id"], subnets]
    kind = np.repeat(np.arange(4), [len(n) for n in names])
    ids = pl.DataFrame({"name": pl.concat([n.alias("name") for n in names])}).with_row_index("node")
    ids = ids.with_columns(pl.col("node").cast(pl.Int64))

    def number(column: str) -> np.ndarray:
        found = tx.select(pl.col(column).alias("name")).join(
            ids, on="name", how="left", maintain_order="left"
        )
        return found["node"].fill_null(-1).to_numpy()

    origin = int(tx["event_ts_ms"][0]) // DAY * DAY
    ts = tx["event_ts_ms"].to_numpy() - origin
    payer, payee = number("payer_account_id"), number("payee_id")
    phone, subnet = number("device_id"), number("ip_subnet_24")
    codes = {c: i for i, c in enumerate(CHANNELS)}
    channel = tx["channel"].replace_strict(codes, return_dtype=pl.Int64).to_numpy()
    amount = tx["amount"].to_numpy()

    found = tx.select("transaction_id").join(
        labels.select("transaction_id", "reported_at_ms", "fraud_typology"),
        on="transaction_id",
        how="left",
        maintain_order="left",
    )
    reported_at = (found["reported_at_ms"] - origin).fill_null(NEVER).to_numpy()
    reported_at = np.minimum(reported_at, NEVER)
    typology = found["fraud_typology"].fill_null("")
    is_hop, is_scam = (typology == "MULE_HOP").to_numpy(), (typology == "APP_SCAM").to_numpy()

    # A report names the receiver. It names the sender only in a mule chain, and the device and
    # subnet unless it was a scam, where the victim used their own phone.
    known = reported_at < NEVER
    named = [
        (payee, known),
        (payer, known & is_hop),
        (phone, known & ~is_scam & (phone >= 0)),
        (subnet, known & ~is_scam & (subnet >= 0)),
    ]
    report_node = np.concatenate([node[mask] for node, mask in named])
    report_event = np.concatenate([np.flatnonzero(mask) for _, mask in named])
    suspect_from = np.full(len(kind), NEVER, dtype=np.int64)
    np.minimum.at(suspect_from, report_node, reported_at[report_event])
    suspect_from[kind != ACCOUNT] = NEVER

    n_nodes = len(kind)
    created = np.zeros(n_nodes, dtype=np.int64)
    created[kind == ACCOUNT] = accounts["created_at_ms"].to_numpy() - origin
    created[kind == MERCHANT] = merchants["created_at_ms"].to_numpy() - origin
    tier = np.zeros(n_nodes, dtype=np.int64)
    tier[kind == ACCOUNT] = accounts["kyc_tier"].to_numpy()

    out = np.flatnonzero((channel == P2P) | (channel == CASH_OUT))
    into = np.flatnonzero((channel == P2P) | (channel == CASH_OUT) | (channel == ECOM))
    depth = np.ones(len(ts), dtype=np.int64)
    depth[out] = flow_depth(ts[out], payer[out], payee[out], amount[out])

    # One link per account, device and day keeps a busy phone from crowding out the others.
    with_phone = np.flatnonzero(phone >= 0)
    daily = np.stack([payer[with_phone], phone[with_phone], ts[with_phone] // DAY])
    _, first = np.unique(daily, axis=1, return_index=True)
    used = with_phone[np.sort(first)]

    def tensor(values: np.ndarray) -> Tensor:
        return torch.from_numpy(np.array(values)).to(device)

    def relation(owner: np.ndarray, other: np.ndarray, event: np.ndarray) -> Relation:
        return Relation(
            tensor(owner[event]),
            tensor(other[event]),
            tensor(ts[event]),
            tensor(event),
            tensor(amount[event]),
        )

    return PaymentGraph(
        device=device,
        ts=tensor(ts),
        channel=tensor(channel),
        payer=tensor(payer),
        payee=tensor(payee),
        phone=tensor(phone),
        subnet=tensor(subnet),
        amount=tensor(amount).float(),
        reported_at=tensor(reported_at),
        flow_depth=tensor(depth),
        kind=tensor(kind),
        created=tensor(created),
        tier=tensor(tier),
        suspect_from=tensor(suspect_from),
        inflow=relation(payee, payer, into),
        outflow=relation(payer, payee, out),
        phones=relation(payer, phone, used),
        users=relation(phone, payer, used),
        reports=Relation(
            tensor(report_node),
            tensor(report_node),
            tensor(reported_at[report_event]),
            tensor(report_event),
            tensor(amount[report_event]),
        ),
    )
