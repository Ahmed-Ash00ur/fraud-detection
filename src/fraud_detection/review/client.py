"""How the dashboard reaches the API for analysts."""

import httpx

from fraud_detection.common.settings import Settings


def connect() -> httpx.Client:
    return httpx.Client(base_url=Settings.from_env().review_api_url, timeout=10)
