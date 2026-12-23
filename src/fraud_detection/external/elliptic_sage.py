"""GraphSAGE over ancestors only: every message travels from an older transaction to a newer one."""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn.functional import binary_cross_entropy_with_logits

from fraud_detection.common.device import seed_everything
from fraud_detection.external.elliptic import Elliptic

Mask = NDArray[np.bool_]


class AncestorSAGE(nn.Module):
    def __init__(self, inputs: int, hidden: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.enter = nn.Linear(inputs, hidden)
        self.own = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
        self.parents = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(layers))
        self.norm = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.leave = nn.Linear(hidden, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, parent: Tensor, child: Tensor) -> Tensor:
        h = torch.relu(self.enter(x))
        count = torch.zeros(len(x), 1, device=x.device)
        count = count.index_add(0, child, torch.ones(len(child), 1, device=x.device)).clamp(min=1)
        for own, parents, norm in zip(self.own, self.parents, self.norm, strict=True):
            mean = torch.zeros_like(h).index_add(0, child, h[parent]) / count
            h = h + self.dropout(torch.relu(norm(own(h) + parents(mean))))
        out: Tensor = self.leave(h).squeeze(-1)
        return out


def scores(
    d: Elliptic,
    fit_on: Mask,
    device: torch.device,
    *,
    use_links: bool,
    hidden: int,
    layers: int,
    dropout: float,
    epochs: int,
    learning_rate: float,
    seed: int,
) -> NDArray[np.float32]:
    """Train on the labelled transactions in `fit_on`, then score every transaction."""
    seed_everything(seed)
    x = np.sign(d.own) * np.log1p(np.abs(d.own))
    x = (x - x[fit_on].mean(0)) / (x[fit_on].std(0) + 1e-6)
    inputs = torch.from_numpy(x.astype(np.float32)).to(device)
    keep = np.ones(len(d.child), dtype=bool) if use_links else np.zeros(len(d.child), dtype=bool)
    parent, child = (torch.from_numpy(a[keep]).to(device) for a in (d.parent, d.child))
    # Links stay inside a time step, so training needs only the transactions of `fit_on`.
    position = np.cumsum(fit_on) - 1
    keep &= fit_on[d.child] & fit_on[d.parent]
    near = torch.from_numpy(np.flatnonzero(fit_on)).to(device)
    links = [torch.from_numpy(position[a[keep]]).to(device) for a in (d.parent, d.child)]
    label = d.label[fit_on]
    target = torch.from_numpy(label.astype(np.float32)).to(device)
    rows = torch.from_numpy(np.flatnonzero(label >= 0)).to(device)

    net = AncestorSAGE(x.shape[1], hidden, layers, dropout).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, learning_rate, epochs)
    for _ in range(epochs):
        loss = binary_cross_entropy_with_logits(net(inputs[near], *links)[rows], target[rows])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()
        schedule.step()
    with torch.no_grad():
        result: NDArray[np.float32] = net.eval()(inputs, parent, child).cpu().numpy()
    return result
