"""A two-step GraphSAGE over the payment graph.

Each payment looks at three nodes: payer, payee and device. Around each one we take the most recent
links before the last refresh, and the most recent links of those neighbours. The model never sees
an identity, only properties and timing, so it works on accounts that did not exist during training.

The number of sampled links is fixed and gaps are masked. That keeps every step a plain tensor
operation, which gives the same result on every run and on CPU and GPU, and lets a node without any
history pass through like any other.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from fraud_detection.graph.temporal import (
    CASH_OUT,
    DAY,
    ECOM,
    MINUTE,
    P2P,
    PaymentGraph,
    Relation,
)

MONTH = 30 * DAY
RELATIONS = ("inflow", "outflow", "phones", "users")
FIRST = {"inflow": 10, "outflow": 10, "phones": 3, "users": 8}
SECOND = {"inflow": 5, "outflow": 5, "phones": 2, "users": 4}
# What can follow a link: devices only lead to their users, everything else to payments and phones.
NEXT = {
    "inflow": ("inflow", "outflow", "phones"),
    "outflow": ("inflow", "outflow", "phones"),
    "phones": ("users",),
    "users": ("inflow", "outflow", "phones"),
}
STATIC = 8  # node properties that need no counting
DYNAMIC = 5  # recent activity counts
LINK = 3
PAYMENT = 4
HIDDEN = 32
EMBEDDING = 16


def _static(g: PaymentGraph, node: Tensor, t: Tensor, ok: Tensor) -> Tensor:
    kind = g.kind[node]
    age = torch.log1p((t - g.created[node]).clamp(min=0) / DAY) / 10
    x = torch.stack(
        [
            *((kind == k).float() for k in range(4)),
            torch.where(kind <= 1, age, 0.0),
            g.tier[node] / 3,
            g.is_suspect(node, t).float(),
            torch.ones_like(age),  # tells a real node from a gap
        ],
        -1,
    )
    return x * ok.unsqueeze(-1)


def _dynamic(g: PaymentGraph, node: Tensor, t: Tensor, ok: Tensor) -> Tensor:
    in_count, in_sum = g.inflow.totals(node, t, MONTH)
    out_count, out_sum = g.outflow.totals(node, t, MONTH)
    users, _ = g.users.totals(node, t, MONTH)
    x = torch.stack([in_count, out_count, in_sum, out_sum, users], -1)
    return torch.log1p(x.clamp(min=0)) / 10 * ok.unsqueeze(-1)


def _links(
    g: PaymentGraph, name: str, node: Tensor, t: Tensor, ok: Tensor, k: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Neighbours, their mask, and properties of the links: size, recency and known fraud."""
    relation: Relation = getattr(g, name)
    index, valid = relation.recent(node, t, k, MONTH)
    valid = valid & ok.unsqueeze(-1)
    when = t.unsqueeze(-1)
    link = torch.stack(
        [
            torch.log1p(relation.amount[index]) / 10,
            torch.log1p((when - relation.ts[index]).clamp(min=0) / MINUTE) / 10,
            (g.reported_at[relation.event[index]] < when).float(),
        ],
        -1,
    )
    return relation.other[index], valid, link * valid.unsqueeze(-1)


def _pool(message: Tensor, ok: Tensor) -> Tensor:
    """Mean and maximum over the neighbours that exist; zeros when there are none."""
    mask = ok.unsqueeze(-1)
    message = message * mask
    mean = message.sum(-2) / mask.sum(-2).clamp(min=1)
    return torch.cat([mean, message.amax(-2)], -1)


def _block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, outputs), nn.ReLU())


class PaymentSAGE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.far = nn.ModuleDict({r: _block(STATIC + LINK, HIDDEN) for r in RELATIONS})
        self.near = nn.ModuleDict({r: _block(HIDDEN + LINK, HIDDEN) for r in RELATIONS})
        self.join = nn.ModuleDict(
            {r: _block(STATIC + DYNAMIC + 2 * HIDDEN * len(NEXT[r]), HIDDEN) for r in RELATIONS}
        )
        self.embed = nn.Sequential(
            nn.Linear(STATIC + DYNAMIC + 2 * HIDDEN * len(RELATIONS), HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, EMBEDDING),
        )
        self.payment = nn.Sequential(
            nn.Linear(4 * EMBEDDING + PAYMENT, 2 * HIDDEN), nn.ReLU(), nn.Linear(2 * HIDDEN, 1)
        )
        self.payer = nn.Linear(EMBEDDING, 1)
        self.payee = nn.Linear(EMBEDDING, 1)

    def embedding(self, g: PaymentGraph, node: Tensor, t: Tensor) -> Tensor:
        """Describe nodes as known at time `t`. A node of -1 means there is none."""
        ok = node >= 0
        node = node.clamp(min=0)
        parts = [_static(g, node, t, ok), _dynamic(g, node, t, ok)]
        for r in RELATIONS:
            near, near_ok, near_link = _links(g, r, node, t, ok, FIRST[r])
            when = t.unsqueeze(-1).expand_as(near)
            own = [_static(g, near, when, near_ok), _dynamic(g, near, when, near_ok)]
            for q in NEXT[r]:
                far, far_ok, far_link = _links(g, q, near, when, near_ok, SECOND[q])
                x = _static(g, far, when.unsqueeze(-1).expand_as(far), far_ok)
                own.append(_pool(self.far[q](torch.cat([x, far_link], -1)), far_ok))
            h = self.join[r](torch.cat(own, -1))
            parts.append(_pool(self.near[r](torch.cat([h, near_link], -1)), near_ok))
        out: Tensor = self.embed(torch.cat(parts, -1))
        return out

    def forward(self, g: PaymentGraph, event: Tensor) -> Tensor:
        """Fraud logits from the whole payment, from the payer alone and from the payee alone."""
        t = g.snapshot(event)
        nodes = torch.cat([g.payer[event], g.payee[event], g.phone[event]])
        payer, payee, phone = self.embedding(g, nodes, t.repeat(3)).chunk(3)
        channel = g.channel[event]
        payment = torch.stack(
            [
                torch.log1p(g.amount[event]) / 10,
                *((channel == c).float() for c in (P2P, CASH_OUT, ECOM)),
            ],
            -1,
        )
        both = torch.cat([payer, payee, phone, payer * payee, payment], -1)
        return torch.cat([self.payment(both), self.payer(payer), self.payee(payee)], -1)
