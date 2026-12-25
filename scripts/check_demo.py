"""Is the demo really working? Asks every part that a visitor would see.

`python3 scripts/check_demo.py`   after `make demo`; needs nothing but Python itself

It waits until everything holds, because some panels need a finished day of payments first.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


def address(name: str, port: int) -> str:
    return f"http://localhost:{os.environ.get(name, port)}"


GRAFANA, PROMETHEUS = address("GRAFANA_PORT", 3000), address("PROMETHEUS_PORT", 9090)
API, DASHBOARD = address("API_PORT", 8000), address("DASHBOARD_PORT", 8501)


def ask(url: str, body: object = None) -> Any:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=20) as response:
        text = response.read()
    return json.loads(text) if text[:1] in b"{[" else text.decode()


def number(query: str) -> float:
    found = ask(f"{PROMETHEUS}/api/v1/query?query={urllib.parse.quote(query)}")["data"]["result"]
    return float(found[0]["value"][1]) if found else 0.0


def empty_panels(uid: str) -> list[str]:
    """Panels that show an error or nothing at all, except those where nothing is good news."""
    board = ask(f"{GRAFANA}/api/dashboards/uid/{uid}")["dashboard"]
    bad = []
    for panel in board["panels"]:
        for target in panel["targets"]:
            query = {**target, "intervalMs": 5000, "maxDataPoints": 200, "range": True}
            if "expr" in query:
                query["expr"] = query["expr"].replace("$__range", "15m")
            name = f"{panel['title']} ({target['refId']})"
            times = {"from": "now-15m", "to": "now"}
            try:
                answer = ask(f"{GRAFANA}/api/ds/query", {"queries": [query], **times})
            except urllib.error.HTTPError as error:
                bad.append(f"{name}: {error.read().decode()[:200]}")
                continue
            filled = any(
                value is not None
                for frame in answer["results"][target["refId"]]["frames"]
                for field, column in zip(
                    frame["schema"]["fields"], frame["data"]["values"], strict=True
                )
                if field["type"] != "time"
                for value in column
            )
            if not filled and "noValue" not in panel["fieldConfig"]["defaults"]:
                bad.append(f"{name}: no data")
    return bad


def problems() -> list[str]:
    found = []
    targets = ask(f"{PROMETHEUS}/api/v1/targets")["data"]["activeTargets"]
    down = [t["labels"]["job"] for t in targets if t["health"] != "up"]
    if down or len(targets) != 7:
        found.append(f"Prometheus reaches {len(targets) - len(down)} of 7 programs; down: {down}")
    rules = ask(f"{PROMETHEUS}/api/v1/rules")["data"]["groups"]
    if sum(len(group["rules"]) for group in rules) < 8:
        found.append("Prometheus has not loaded the alert rules")
    for uid in ("live-scoring", "fraud-and-drift"):
        found += [f"{uid}: {text}" for text in empty_panels(uid)]
    if number("sum(rate(fraud_decisions_total[30s]))") <= 0:
        found.append("no payments are being decided")
    if ask(f"{API}/ready")["status"] != "ready":
        found.append("the API is not ready")
    if ask(f"{DASHBOARD}/_stcore/health") != "ok":
        found.append("the dashboard for analysts is not ready")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", type=float, default=300, help="give up after so many seconds")
    started, wait = time.monotonic(), parser.parse_args().wait
    while True:
        try:
            found = problems()
        except (OSError, KeyError) as error:
            found = [repr(error)]
        if not found or time.monotonic() - started > wait:
            break
        time.sleep(5)
    print("\n".join(found) if found else "every program, target and panel works")
    failed = number('sum(fraud_request_seconds_count{status!="200"})')
    answered = number('sum(fraud_request_seconds_count{status="200"})')
    print(f"the API answered {answered:.0f} payments; {failed:.0f} requests failed")
    if found or failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
