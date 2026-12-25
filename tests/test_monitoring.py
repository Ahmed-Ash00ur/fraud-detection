"""Metrics, dashboards and alert rules must agree with each other and with the programs."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import httpx
import psycopg
import pytest
from conftest import ROOT, World
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from services import database_schema

import fraud_detection.stream.budget_controller
import fraud_detection.stream.feedback
import fraud_detection.stream.retrainer
import fraud_detection.stream.sink  # noqa: F401  (each of them registers its metrics)
from fraud_detection.common.config import load_yaml
from fraud_detection.common.schemas import PaymentEvent
from fraud_detection.common.settings import Settings
from fraud_detection.decisioning.cost_engine import DecisionPolicy
from fraud_detection.features.state_backend import EntityState
from fraud_detection.features.state_store import LocalStore, StateUnavailable
from fraud_detection.models.registry import Registry
from fraud_detection.serving.app import create_app
from fraud_detection.serving.scorer import Scorer
from fraud_detection.stream.replay import Caller
from fraud_detection.stream.schema import SCHEMA

DEPLOY = ROOT / "deploy"
BOARDS = sorted((DEPLOY / "grafana/dashboards").glob("*.json"))


def value(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


def api(world: World, model_dir: Path, store: LocalStore) -> TestClient:
    registry = Registry(model_dir)
    policy = load_yaml(ROOT / "configs/decision_policy.yaml", DecisionPolicy)
    model = registry.files(registry.first_version())
    return TestClient(create_app(Scorer(model, world.processor, policy), store))


def test_answers_and_refusals_are_timed_by_status(world: World, model_dir: Path) -> None:
    class Broken(LocalStore):
        async def observe(self, event: PaymentEvent) -> EntityState:
            raise StateUnavailable("gone")

    def count(status: str) -> float:
        return value("fraud_request_seconds_count", status=status)

    before = {status: count(status) for status in ("200", "422", "503")}
    payment = world.tables["transactions"].row(0, named=True)
    good = api(world, model_dir, LocalStore())
    answer = good.post("/v1/score", json=payment).json()
    good.post("/v1/score", json={})
    api(world, model_dir, Broken()).post("/v1/score", json=payment)
    good.get("/health")
    assert {s: count(s) - n for s, n in before.items()} == {"200": 1, "422": 1, "503": 1}
    labels = {"decision": answer["decision"], "model": answer["model_version"]}
    assert value("fraud_decisions_total", **labels) >= 1
    assert "fraud_request_seconds_bucket" in good.get("/metrics").text


def test_one_process_answers_for_all_of_them(tmp_path: Path) -> None:
    """The API runs as two processes, and Prometheus reaches either of them."""
    count = (
        "from fraud_detection.monitoring.metrics import exposition\n"
        "from fraud_detection.serving.app import REQUESTS\n"
        "REQUESTS.labels('200').observe(0.001)\n"
        "print(exposition().decode())"
    )
    env = {**os.environ, "PROMETHEUS_MULTIPROC_DIR": str(tmp_path)}
    run = [sys.executable, "-W", "ignore", "-c", count]
    texts = [subprocess.run(run, env=env, check=True, capture_output=True, text=True) for _ in "12"]
    assert 'fraud_request_seconds_count{status="200"} 1.0' in texts[0].stdout
    assert 'fraud_request_seconds_count{status="200"} 2.0' in texts[1].stdout


@pytest.mark.parametrize("path", [*BOARDS, DEPLOY / "prometheus/alerts.yml"], ids=lambda p: p.stem)
def test_every_metric_that_is_shown_exists(path: Path) -> None:
    """A renamed metric would leave an empty panel or an alert that never rings."""
    known = {name for metric in REGISTRY.collect() for name in names_of(metric.name)}
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        panels = json.loads(text)["panels"]
        text = " ".join(t.get("expr", "") for p in panels for t in p["targets"])
    assert set(re.findall(r"\bfraud_[a-z_]+", text)) <= known


def names_of(name: str) -> list[str]:
    return [name, *(f"{name}_{end}" for end in ("total", "bucket", "count", "sum"))]


def test_every_query_of_the_dashboards_fits_the_database() -> None:
    boards = [json.loads(path.read_text(encoding="utf-8")) for path in BOARDS]
    queries = [
        t["rawSql"] for b in boards for p in b["panels"] for t in p["targets"] if "rawSql" in t
    ]
    queries += [
        a["target"]["rawSql"] for b in boards for a in b.get("annotations", {}).get("list", [])
    ]
    assert len(queries) > 10
    with database_schema(Settings().database_url) as url, psycopg.connect(url) as db:
        db.execute(SCHEMA.encode())
        for query in queries:
            db.execute(query.encode())


def test_a_payment_without_an_answer_is_asked_about_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers: Iterator[httpx.Response | Exception] = iter(
        [httpx.ConnectError("down"), httpx.Response(503), httpx.Response(200)]
    )

    def answer(request: httpx.Request) -> httpx.Response:
        found = next(answers)
        if isinstance(found, Exception):
            raise found
        return found

    async def at_once(_: float) -> None:
        return None

    async def go() -> int:
        caller = Caller("http://test")
        transport = httpx.MockTransport(answer)
        caller._http = httpx.AsyncClient(base_url="http://test", transport=transport)
        monkeypatch.setattr("fraud_detection.stream.replay.asyncio.sleep", at_once)
        await caller.ask(b"{}")
        await caller.close()
        return caller.unanswered

    assert asyncio.run(go()) == 2
    assert next(answers, None) is None


def test_the_demo_refuses_to_clear_any_other_database() -> None:
    env = {k: v for k, v in os.environ.items() if k != "FRAUD_DEMO"}
    command = [sys.executable, "-m", "fraud_detection.stream.demo", "prepare"]
    result = subprocess.run(command, env=env, capture_output=True, text=True)
    assert result.returncode == 1 and "only for the demo" in result.stderr
