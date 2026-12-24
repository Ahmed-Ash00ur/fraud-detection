"""The payments around a case: who paid whom, and who shared the device, up to two steps away."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import psycopg
from psycopg.rows import dict_row
from pydantic import BaseModel

WINDOW = "24 hours"  # on either side of the payment
FIRST_STEP, SECOND_STEP = 6, 2  # payments drawn per account, largest first
Kind = Literal["account", "merchant", "agent", "device"]
KINDS: dict[str, Kind] = {"ACCOUNT": "account", "MERCHANT": "merchant", "CASH_OUT_AGENT": "agent"}


class Node(BaseModel):
    id: str
    kind: Kind
    frozen: bool = False
    hidden: int = 0  # links left out to keep the picture readable


class Link(BaseModel):
    """All payments from one party to another, or an account's use of the device."""

    source: str
    target: str
    payments: int
    amount: float
    minutes: float  # first payment, relative to the case
    status: Literal["case", "fraud", "blocked", "open", "used"]


class Network(BaseModel):
    nodes: list[Node]
    links: list[Link]


# Everyday shopping is left out. Transfers and cash withdrawals are how stolen money moves.
LINKS = f"""
SELECT payer_account_id AS source, payee_id AS target, payee_type,
       count(*) AS payments, sum(amount)::float8 AS amount,
       (extract(epoch FROM min(event_ts) - %(at)s) / 60)::float8 AS minutes,
       CASE WHEN bool_or(transaction_id = %(id)s) THEN 'case'
            WHEN bool_or(coalesce(is_fraud, false)) THEN 'fraud'
            WHEN bool_and(decision = 'BLOCK') THEN 'blocked'
            ELSE 'open' END AS status
FROM decisions LEFT JOIN current_labels USING (transaction_id)
WHERE event_ts BETWEEN %(at)s - interval '{WINDOW}' AND %(at)s + interval '{WINDOW}'
  AND (payer_account_id = ANY(%(pivots)s) OR payee_id = ANY(%(pivots)s))
  AND (channel IN ('P2P_INSTANT', 'WALLET_CASH_OUT') OR transaction_id = %(id)s)
GROUP BY 1, 2, 3 ORDER BY amount DESC, source, target"""
DEVICE_USERS = f"""
SELECT payer_account_id AS source, count(*) AS payments, sum(amount)::float8 AS amount,
       (extract(epoch FROM min(event_ts) - %(at)s) / 60)::float8 AS minutes
FROM decisions
WHERE device_id = %(device)s
  AND event_ts BETWEEN %(at)s - interval '{WINDOW}' AND %(at)s + interval '{WINDOW}'
GROUP BY 1 ORDER BY payments DESC, source"""
FROZEN = "SELECT DISTINCT entity_id FROM freezes WHERE released_at IS NULL AND entity_id = ANY(%s)"


async def around(db: psycopg.AsyncConnection[Any], case: dict[str, Any]) -> Network:
    nodes: dict[str, Node] = {}
    links: dict[tuple[str, str], Link] = {}

    async def rows(query: str, params: Mapping[str, Any] | Sequence[Any]) -> list[dict[str, Any]]:
        async with db.cursor(row_factory=dict_row) as cursor:
            return await (await cursor.execute(query.encode(), params)).fetchall()

    async def step(pivots: list[str], per_pivot: int) -> list[str]:
        """Draw the largest links of each pivot and return the accounts seen for the first time."""
        params = {"at": case["event_ts"], "id": case["transaction_id"], "pivots": pivots}
        drawn = dict.fromkeys(pivots, 0)
        found: list[str] = []
        for row in await rows(LINKS, params):
            ends = (row["source"], row["target"])
            if ends in links:
                continue
            touched = [end for end in ends if end in drawn]
            wanted = row["status"] != "open"  # the case itself and anything already judged
            if not wanted and all(drawn[end] >= per_pivot for end in touched):
                for end in touched:
                    nodes[end].hidden += 1
                continue
            for end in touched:
                drawn[end] += 1
            links[ends] = Link(**{k: v for k, v in row.items() if k != "payee_type"})
            for end, kind in zip(ends, ("ACCOUNT", row["payee_type"]), strict=True):
                if end not in nodes:
                    nodes[end] = Node(id=end, kind=KINDS[kind])
                    if kind == "ACCOUNT":  # shops and agents have thousands of customers
                        found.append(end)
        return found

    parties = {case["payer_account_id"]: "ACCOUNT", case["payee_id"]: case["payee_type"]}
    for party, kind in parties.items():
        nodes[party] = Node(id=party, kind=KINDS[kind])
    found = await step([p for p, kind in parties.items() if kind == "ACCOUNT"], FIRST_STEP)
    if found:
        await step(found, SECOND_STEP)

    device = case["device_id"]
    if device is not None:
        users = await rows(DEVICE_USERS, {"at": case["event_ts"], "device": device})
        if len(users) > 1:  # a device of one's own says nothing
            nodes[device] = Node(id=device, kind="device", hidden=max(len(users) - FIRST_STEP, 0))
            for user in users[:FIRST_STEP]:
                nodes.setdefault(user["source"], Node(id=user["source"], kind="account"))
                links[user["source"], device] = Link(**user, target=device, status="used")

    for row in await rows(FROZEN, (list(nodes),)):
        nodes[row["entity_id"]].frozen = True
    return Network(nodes=list(nodes.values()), links=list(links.values()))


def short_time(minutes: float) -> str:
    size = abs(minutes)
    if size < 1:
        text = f"{size * 60:.0f} s"
    else:
        text = f"{size:.0f} min" if size < 90 else f"{size / 60:.0f} h"
    return f"{text} {'later' if minutes > 0 else 'earlier'}"


COLOURS = {"case": "#1d4ed8", "fraud": "#b91c1c", "blocked": "#b91c1c", "open": "#64748b"}
SHAPES = {"account": "box", "merchant": "house", "agent": "house", "device": "ellipse"}


def quoted(text: str) -> str:
    """Ids come from outside, so none may end the string it stands in."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def to_dot(network: Network, payer: str, payee: str) -> str:
    """Graphviz source. Money flows from left to right."""
    lines = [
        "digraph {",
        'rankdir=LR; bgcolor="transparent"; nodesep=0.25; ranksep=0.7;',
        'node [fontname="sans-serif", fontsize=11, style="filled,rounded", color="#94a3b8", '
        'fillcolor="#f8fafc", fontcolor="#0f172a"];',
        'edge [fontname="sans-serif", fontsize=10, color="#64748b", fontcolor="#334155"];',
    ]
    for node in network.nodes:
        notes = [node.id]
        if node.kind != "account":
            notes[0] = f"{node.kind} {node.id}"
        if node.id in (payer, payee):
            notes.append("payer" if node.id == payer else "payee")
        if node.frozen:
            notes.append("FROZEN")
        if node.hidden:
            notes.append(f"+{node.hidden} not shown")
        style = [f"shape={SHAPES[node.kind]}"]
        if node.frozen:
            style.append('fillcolor="#fee2e2", color="#b91c1c"')
        elif node.id in (payer, payee):
            style.append('fillcolor="#dbeafe", color="#1d4ed8"')
        label = "\\n".join(quoted(note)[1:-1] for note in notes)
        lines.append(f'{quoted(node.id)} [label="{label}", {", ".join(style)}];')
    for link in network.links:
        ends = f"{quoted(link.source)} -> {quoted(link.target)}"
        if link.status == "used":
            lines.append(f'{ends} [style=dashed, arrowhead=none, label="used", constraint=false];')
            continue
        many = f"{link.payments} payments, " if link.payments > 1 else ""
        when = "this payment" if link.status == "case" else short_time(link.minutes)
        note = {"blocked": "\\nblocked", "fraud": "\\nfraud"}.get(link.status, "")
        width = 2.5 if link.status == "case" else 1.2
        style_name = "dashed" if link.status == "blocked" else "solid"
        lines.append(
            f'{ends} [label="{many}EGP {link.amount:,.0f}\\n{when}{note}", '
            f'color="{COLOURS[link.status]}", penwidth={width}, style={style_name}];'
        )
    return "\n".join([*lines, "}"])
