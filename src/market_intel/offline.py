"""Canned OANDA practice payloads for the offline CLI demo and local trials.

Tests build their own MockTransport handlers. This module exists so
`python -m market_intel.cli demo` can exercise the real adapter with zero
network access and zero credentials.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import httpx

DEMO_ACCOUNT_ID = "101-000-0000000-001"
DEMO_TOKEN = "offline-demo-token-not-a-secret"
DEMO_NOW = datetime(2026, 3, 12, 12, 0, tzinfo=timezone.utc)
DEMO_PIP_VALUE_PER_1000 = Decimal("0.08")
DEMO_STOP_PIPS = Decimal("25")


def oanda_practice_mock_transport(
    *,
    equity: Decimal = Decimal("100.00"),
    bid: str = "1.27000",
    ask: str = "1.27020",
    account_id: str = DEMO_ACCOUNT_ID,
    currency: str = "GBP",
) -> httpx.MockTransport:
    """Return a MockTransport that speaks a tiny subset of OANDA v20 practice."""

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == f"/v3/accounts/{account_id}" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "account": {
                        "id": account_id,
                        "currency": currency,
                        "balance": str(equity),
                        "NAV": str(equity),
                        "unrealizedPL": "0.0000",
                    }
                },
            )
        if path == f"/v3/accounts/{account_id}/pricing" and request.method == "GET":
            instrument = request.url.params.get("instruments", "GBP_USD")
            return httpx.Response(
                200,
                json={
                    "prices": [
                        {
                            "instrument": instrument,
                            "time": DEMO_NOW.isoformat().replace("+00:00", "Z"),
                            "bids": [{"price": bid, "liquidity": 1000000}],
                            "asks": [{"price": ask, "liquidity": 1000000}],
                        }
                    ]
                },
            )
        if path == f"/v3/accounts/{account_id}/orders" and request.method == "POST":
            return httpx.Response(
                201,
                json={
                    "orderCreateTransaction": {"id": "1001", "reason": "MARKET_ORDER"},
                    "orderFillTransaction": {
                        "id": "1002",
                        "price": ask,
                        "instrument": "GBP_USD",
                    },
                },
            )
        return httpx.Response(404, json={"errorMessage": f"unmocked path {path}"})

    return httpx.MockTransport(handler)


def calendar_mock_transport(
    *,
    events: list[dict] | None = None,
    fail_status: int | None = None,
    malformed: bool = False,
) -> httpx.MockTransport:
    """Offline economic-calendar feed for the demo and local trials."""

    payload_events = events if events is not None else []

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        if fail_status is not None:
            return httpx.Response(fail_status, json={"error": "calendar unavailable"})
        if malformed:
            return httpx.Response(200, json={"events": [{"name": "broken"}]})
        return httpx.Response(200, json={"events": payload_events})

    return httpx.MockTransport(handler)
