"""The queue, the verdicts, what an analyst reads, and the dashboard."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import psycopg
import pytest
from conftest import ROOT, World
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb
from services import database_schema
from streamlit.testing.v1 import AppTest

from fraud_detection.common.settings import Settings
from fraud_detection.features.processor import FEATURES
from fraud_detection.review import cases, client, dashboard_path
from fraud_detection.review.app import create_app
from fraud_detection.review.network import Link, Network, Node, to_dot
from fraud_detection.review.reasons import describe, in_words

NOON = datetime(2026, 4, 1, 10, tzinfo=UTC)  # 12:00 in Cairo
INSERT = """
INSERT INTO decisions (transaction_id, event_ts, channel, payer_account_id, payee_id, payee_type,
    amount, payer_balance_before, device_id, mcc, auth_method, decision, fraud_probability,
    raw_score, expected_cost_egp, review_value_egp, review_price_egp, model_version, reasons,
    features, feature_values, scored_at)
VALUES (%s, %s, %s, %s, %s, %s, %s, 5000, %s, '4829', 'PIN', %s, 0.3, 0.3, 0, %s, 80, 'm', %s, %s,
    '{}', now())"""


@pytest.fixture
def settings() -> Iterator[Settings]:
    base = Settings(policy=ROOT / "configs/decision_policy.yaml")
    with database_schema(base.database_url) as url:
        yield Settings(policy=base.policy, database_url=url)


@pytest.fixture
def api(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as api:
        yield api


def add(
    settings: Settings,
    i: int,
    payer: str = "A",
    payee: str = "B",
    *,
    decision: str = "REVIEW",
    value: float = 100.0,
    amount: float = 1000.0,
    minutes: float = 0,
    payee_type: str = "ACCOUNT",
    channel: str = "P2P_INSTANT",
    device: str | None = "D",
) -> None:
    reasons = [{"feature": "device_distinct_accounts_24h", "value": 4.0, "log_odds": 1.5}]
    alert = decision != "APPROVE"
    with psycopg.connect(settings.database_url) as db:
        db.execute(
            INSERT.encode(),
            (
                i, NOON + timedelta(minutes=minutes), channel, payer, payee, payee_type, amount,
                device, decision, value, Jsonb(reasons) if alert else None,
                Jsonb(dict.fromkeys(FEATURES, 1.0)) if alert else None,
            ),
        )  # fmt: skip


def verdict(i: int, **changes: Any) -> dict[str, Any]:
    body = {"transaction_id": i, "is_fraud": True, "typology": "MULE_HOP", "analyst": "Mona"}
    return {**body, **changes}


HONEST: dict[str, Any] = {"is_fraud": False, "typology": None}


def frozen(settings: Settings) -> set[str]:
    with psycopg.connect(settings.database_url) as db:
        rows = db.execute(b"SELECT DISTINCT entity_id FROM freezes WHERE released_at IS NULL")
        return {row[0] for row in rows}


def test_queues(settings: Settings, api: TestClient) -> None:
    add(settings, 1, value=90, minutes=-2000)  # the day before
    add(settings, 2, value=300)
    add(settings, 3, value=200)
    add(settings, 4, decision="BLOCK")
    add(settings, 5, decision="APPROVE", minutes=5)

    def ids(queue: str) -> list[int]:
        found = api.get("/v1/cases", params={"queue": queue}).json()["cases"]
        return [case["transaction_id"] for case in found]

    assert (ids("waiting"), ids("blocked"), ids("decided")) == ([2, 3, 1], [4], [])
    assert api.post("/v1/feedback", json=verdict(2)).status_code == 200
    assert api.post("/v1/feedback", json=verdict(4, **HONEST)).status_code == 200
    assert (ids("waiting"), ids("blocked"), ids("decided")) == ([3, 1], [], [4, 2])
    summary = api.get("/v1/cases").json()["summary"]
    expected = {"waiting": 2, "waiting_egp": 290, "reviews_today": 2, "budget": 100}
    assert summary.items() >= (expected | {"decided": 2, "fraud": 1}).items()


def test_the_newest_verdict_counts_and_moves_the_freezes(
    settings: Settings, api: TestClient
) -> None:
    add(settings, 1)
    add(settings, 2, "A", "C", minutes=30)
    first = api.post("/v1/feedback", json=verdict(1, freeze=["payer", "payee"])).json()
    assert frozen(settings) == {"A", "B"}
    # Known when the newest payment arrived, on the clock of the payments.
    assert datetime.fromisoformat(first["reported_at"]) == NOON + timedelta(minutes=30)
    again = api.post("/v1/feedback", json=verdict(1, freeze=["payee", "payer"]))
    assert again.json()["label_id"] == first["label_id"]  # a repeated request

    api.post("/v1/feedback", json=verdict(2, freeze=["payer"]))
    honest = verdict(1, **HONEST, replaces=first["label_id"])
    assert api.post("/v1/feedback", json=honest).status_code == 200
    assert frozen(settings) == {"A"}  # the other case still holds A
    history = api.get("/v1/cases/1").json()["labels"]
    assert [label["is_fraud"] for label in history] == [False, True]


def test_the_second_of_two_analysts_is_told(settings: Settings, api: TestClient) -> None:
    add(settings, 1)

    async def both() -> list[object]:
        async def one(analyst: str) -> object:
            async with await cases.connect(settings.database_url) as db:
                return await cases.record(db, cases.Feedback(**verdict(1, analyst=analyst)))

        return await asyncio.gather(*(one(n) for n in "abcd"), return_exceptions=True)

    results = asyncio.run(both())
    winners = [r for r in results if isinstance(r, cases.Label)]
    assert len(winners) == 1
    assert sum(isinstance(r, cases.AlreadyDecided) for r in results) == 3
    late = api.post("/v1/feedback", json=verdict(1, **HONEST))
    assert late.status_code == 409 and winners[0].analyst in late.json()["detail"]


@pytest.mark.parametrize(
    ("changes", "status"),
    [
        ({"typology": None}, 422),
        ({"is_fraud": False}, 422),
        ({**HONEST, "freeze": ["payer"]}, 422),
        ({"freeze": ["payee"]}, 422),  # a shop
        ({"freeze": ["device"]}, 422),  # there is none
        ({"analyst": "  "}, 422),
        ({"transaction_id": 99}, 404),
    ],
)
def test_wrong_verdicts_change_nothing(
    settings: Settings, api: TestClient, changes: dict[str, Any], status: int
) -> None:
    add(settings, 1, payee="SHOP", payee_type="MERCHANT", channel="CARD_ECOM", device=None)
    assert api.post("/v1/feedback", json={**verdict(1), **changes}).status_code == status
    assert api.get("/v1/cases").json()["summary"]["decided"] == 0
    assert frozen(settings) == set()


def test_the_victim_is_never_suggested() -> None:
    assert cases.suggested_freeze("APP_SCAM", "ACCOUNT", "D") == ["payee"]
    assert cases.suggested_freeze("ATO", "ACCOUNT", "D") == ["payee", "device"]
    assert cases.suggested_freeze("CARD_TESTING", "MERCHANT", "D") == ["device"]
    assert cases.suggested_freeze("MULE_HOP", "CASH_OUT_AGENT", None) == ["payer"]


def test_every_feature_has_words(world: World) -> None:
    for row in world.features[::97]:
        for name, value in zip(FEATURES, row.tolist(), strict=True):
            text = describe(name, None if value != value else value, "03:12")
            assert text[0].isupper() or text[0].isdigit()
            assert not re.search(r"[{}]|nan|None", text), text


def test_reasons_that_say_the_same_are_added() -> None:
    def reason(feature: str, value: float | None, weight: float) -> dict[str, object]:
        return {"feature": feature, "value": value, "log_odds": weight}

    words = in_words(
        [
            reason("payer_txn_count_1h", 1.0, 1.0),
            reason("hour_sin", 0.5, 0.75),
            reason("hour_cos", 0.5, 0.5),
        ],
        "03:12",
    )
    assert words == [
        ("It was made at 03:12", 1.25),
        ("The payer made 1 payment in the hour before", 1.0),
    ]


def test_network_follows_money_but_not_shops(settings: Settings, api: TestClient) -> None:
    add(settings, 1, "victim", "m1")
    add(settings, 2, "m1", "m2", minutes=5, decision="BLOCK")
    add(
        settings,
        3,
        "m2",
        "agent",
        minutes=9,
        payee_type="CASH_OUT_AGENT",
        channel="WALLET_CASH_OUT",
    )
    add(settings, 4, "stranger", "agent", payee_type="CASH_OUT_AGENT", channel="WALLET_CASH_OUT",
        device="D2")  # fmt: skip
    add(settings, 5, "m1", "shop", payee_type="MERCHANT", channel="CARD_POS", device=None)
    add(settings, 6, "m1", "m9", minutes=25 * 60)  # too late to matter
    for i in range(10):
        add(settings, 10 + i, f"payer{i}", "m1", amount=10 + i, device=None)
    case = api.get("/v1/cases/1").json()
    assert case["reasons"] == [
        {"text": "4 accounts used this device in the 24 hours before", "weight": 1.5}
    ]
    network = Network(**case["network"])
    links = {(link.source, link.target): link for link in network.links}
    assert links["victim", "m1"].status == "case"
    assert (links["m1", "m2"].status, links["m1", "m2"].minutes) == ("blocked", 5)
    assert ("m2", "agent") in links
    assert not {"stranger", "shop", "m9"} & {node.id for node in network.nodes}
    small = [link for link in network.links if link.source.startswith("payer")]
    hidden = next(node.hidden for node in network.nodes if node.id == "m1")
    assert len(small) > 0 and len(small) + hidden == 10


def test_an_id_cannot_break_out_of_the_drawing() -> None:
    bad = 'x"]; evil [label="\\'
    network = Network(
        nodes=[Node(id=bad, kind="account"), Node(id="B", kind="account", frozen=True)],
        links=[Link(source=bad, target="B", payments=1, amount=1, minutes=0, status="case")],
    )
    dot = to_dot(network, bad, "B")
    # Without its strings, only Graphviz words of our own are left.
    assert "evil" not in re.sub(r'"(?:[^"\\]|\\.)*"', "", dot)
    assert "FROZEN" in dot


@pytest.fixture
def screen(api: TestClient, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.setattr(client, "connect", lambda: api)
    return AppTest.from_file(str(dashboard_path()), default_timeout=20)


def press(screen: AppTest, name: str) -> None:
    screen.session_state.opened_at = 0.0  # as if the analyst had read the case
    screen.button(name).click().run()
    assert not screen.exception


def test_dashboard_clears_and_confirms(
    settings: Settings, api: TestClient, screen: AppTest
) -> None:
    add(settings, 1, value=300)
    add(settings, 2, "V", "M", value=200)
    screen.run()
    assert not screen.exception
    assert screen.session_state.open == 1  # the most valuable one opens by itself
    press(screen, "honest-1")
    assert api.get("/v1/cases/1").json()["is_fraud"] is False
    assert screen.session_state.open == 2
    assert "Cleared as honest: EGP 1,000 from A" in screen.success[0].value
    press(screen, "fraud-2")
    assert api.get("/v1/cases/2").json()["labels"][0]["typology"] == "APP_SCAM"
    assert frozen(settings) == {"M"}
    assert screen.info[0].value == "Nothing here."
    again = next(button for button in screen.button if button.label == "Look again")
    again.click().run()
    assert "The account M will be frozen" in screen.warning[0].value  # no worker runs here
    press(screen, "honest-2")  # a mistake can be undone
    assert frozen(settings) == set()


def test_dashboard_ignores_a_key_pressed_too_soon(
    settings: Settings, api: TestClient, screen: AppTest
) -> None:
    add(settings, 1)
    screen.run()
    screen.session_state.opened_at = float("inf")
    screen.button("honest-1").click().run()
    assert "Too fast" in screen.warning[0].value
    assert api.get("/v1/cases").json()["summary"]["decided"] == 0


def test_an_id_is_never_shown_as_a_link(settings: Settings, screen: AppTest) -> None:
    add(settings, 1, "[pay](//x.co)")
    screen.run()
    assert r"\[pay\]\(\/\/x\.co\)" in screen.subheader[0].value


def test_dashboard_says_what_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client, "connect", lambda: httpx.Client(base_url="http://localhost:9"))
    screen = AppTest.from_file(str(dashboard_path()), default_timeout=20).run()
    assert not screen.exception
    assert "make review" in screen.error[0].value
