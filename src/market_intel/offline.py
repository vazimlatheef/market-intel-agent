"""Canned OANDA practice payloads for the offline CLI demo and local trials.

Tests build their own MockTransport handlers. This module exists so
`python -m market_intel.cli demo` can exercise the real adapter with zero
network access and zero credentials.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import httpx

DEMO_ACCOUNT_ID = "101-000-0000000-001"
DEMO_TOKEN = "offline-demo-token-not-a-secret"
DEMO_NOW = datetime(2026, 3, 12, 12, 0, tzinfo=timezone.utc)
DEMO_PIP_VALUE_PER_1000 = Decimal("0.08")
DEMO_STOP_PIPS = Decimal("25")


def demo_h1_candles(
    *,
    instrument: str = "GBP_USD",
    count: int = 24,
    include_incomplete: bool = True,
    start: datetime | None = None,
) -> list[dict]:
    """Deterministic H1 mid candles with an optional still-forming last bar."""

    origin = start or (DEMO_NOW - timedelta(hours=count))
    rows: list[dict] = []
    price = Decimal("1.26500")
    completed = count - 1 if include_incomplete else count
    for index in range(completed):
        open_px = price
        close_px = price + Decimal("0.00040")
        high_px = close_px + Decimal("0.00020")
        low_px = open_px - Decimal("0.00010")
        stamp = origin + timedelta(hours=index)
        rows.append(
            {
                "complete": True,
                "volume": 1000 + index,
                "time": stamp.isoformat().replace("+00:00", "Z"),
                "mid": {
                    "o": f"{open_px:.5f}",
                    "h": f"{high_px:.5f}",
                    "l": f"{low_px:.5f}",
                    "c": f"{close_px:.5f}",
                },
            }
        )
        price = close_px
    if include_incomplete:
        stamp = origin + timedelta(hours=completed)
        rows.append(
            {
                "complete": False,
                "volume": 12,
                "time": stamp.isoformat().replace("+00:00", "Z"),
                "mid": {
                    "o": f"{price:.5f}",
                    "h": f"{price + Decimal('0.01000'):.5f}",
                    "l": f"{price - Decimal('0.01000'):.5f}",
                    "c": f"{price + Decimal('0.00900'):.5f}",
                },
            }
        )
    return rows


def oanda_practice_mock_transport(
    *,
    equity: Decimal = Decimal("100.00"),
    bid: str = "1.27000",
    ask: str = "1.27020",
    account_id: str = DEMO_ACCOUNT_ID,
    currency: str = "GBP",
    tradeable: bool = True,
    candles: list[dict] | None = None,
    captured_orders: list[dict] | None = None,
    open_trades: list[dict] | None = None,
    closed_trades: list[dict] | None = None,
) -> httpx.MockTransport:
    """Return a MockTransport that speaks a tiny subset of OANDA v20 practice."""

    candle_rows = candles if candles is not None else demo_h1_candles()
    open_rows = list(open_trades or [])
    closed_rows = list(closed_trades or [])

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v3/accounts" and request.method == "GET":
            return httpx.Response(200, json={"accounts": [{"id": account_id, "tags": []}]})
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
        if path == f"/v3/accounts/{account_id}/summary" and request.method == "GET":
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
                            "tradeable": tradeable,
                            "bids": [{"price": bid, "liquidity": 1000000}],
                            "asks": [{"price": ask, "liquidity": 1000000}],
                        }
                    ]
                },
            )
        if path.startswith("/v3/instruments/") and path.endswith("/candles") and request.method == "GET":
            instrument = path.split("/")[3]
            price = (request.url.params.get("price") or "M").upper()
            rows = candle_rows
            if price == "MBA":
                half = (Decimal(ask) - Decimal(bid)) / Decimal("2")
                mba_rows = []
                for row in candle_rows:
                    mid = row.get("mid") or {}
                    if row.get("bid") and row.get("ask"):
                        mba_rows.append(row)
                        continue
                    mba_rows.append(
                        {
                            **row,
                            "bid": {
                                "o": f"{Decimal(mid['o']) - half:.5f}",
                                "h": f"{Decimal(mid['h']) - half:.5f}",
                                "l": f"{Decimal(mid['l']) - half:.5f}",
                                "c": f"{Decimal(mid['c']) - half:.5f}",
                            },
                            "ask": {
                                "o": f"{Decimal(mid['o']) + half:.5f}",
                                "h": f"{Decimal(mid['h']) + half:.5f}",
                                "l": f"{Decimal(mid['l']) + half:.5f}",
                                "c": f"{Decimal(mid['c']) + half:.5f}",
                            },
                        }
                    )
                rows = mba_rows
            return httpx.Response(
                200,
                json={
                    "instrument": instrument,
                    "granularity": request.url.params.get("granularity", "H1"),
                    "candles": rows,
                },
            )
        if path == f"/v3/accounts/{account_id}/openTrades" and request.method == "GET":
            return httpx.Response(200, json={"trades": open_rows, "lastTransactionID": "2000"})
        if path == f"/v3/accounts/{account_id}/trades" and request.method == "GET":
            state = (request.url.params.get("state") or "CLOSED").upper()
            if state == "OPEN":
                return httpx.Response(200, json={"trades": open_rows})
            if state == "CLOSED":
                return httpx.Response(200, json={"trades": closed_rows})
            return httpx.Response(200, json={"trades": [*open_rows, *closed_rows]})
        if path == f"/v3/accounts/{account_id}/orders" and request.method == "POST":
            body = request.read()
            parsed = json.loads(body.decode("utf-8"))
            if captured_orders is not None:
                captured_orders.append(parsed)
            order = parsed.get("order") or {}
            units = str(order.get("units") or "0")
            fill_price = ask if not str(units).startswith("-") else bid
            client = order.get("tradeClientExtensions") or order.get("clientExtensions") or {}
            opened = {
                "id": "2001",
                "instrument": order.get("instrument", "GBP_USD"),
                "price": fill_price,
                "openTime": DEMO_NOW.isoformat().replace("+00:00", "Z"),
                "initialUnits": units,
                "currentUnits": units,
                "state": "OPEN",
                "realizedPL": "0.0000",
                "clientExtensions": client,
            }
            if not any(str(row.get("id")) == "2001" for row in open_rows):
                open_rows.append(opened)
            return httpx.Response(
                201,
                json={
                    "orderCreateTransaction": {"id": "1001", "reason": "MARKET_ORDER"},
                    "orderFillTransaction": {
                        "id": "1002",
                        "price": fill_price,
                        "instrument": order.get("instrument", "GBP_USD"),
                        "tradeOpened": {"tradeID": "2001", "units": units, "price": fill_price},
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
