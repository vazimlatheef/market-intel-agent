"""OANDA v20 practice REST adapter.

Targets https://api-fxpractice.oanda.com only. Pass an httpx.MockTransport in
tests and the offline demo so no network call is required. Live fxtrade hosts
are rejected at construction time.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

import httpx

from market_intel.exceptions import LiveTradingDisabledError
from market_intel.models import (
    AccountSnapshot,
    PaperOrderRequest,
    PaperOrderResult,
    Quote,
    normalize_instrument,
)

PRACTICE_BASE_URL = "https://api-fxpractice.oanda.com"
LIVE_HOST_MARKERS = ("api-fxtrade.oanda.com", "fxtrade.oanda.com")


def _reject_live_url(url: str) -> None:
    lowered = url.lower()
    if any(marker in lowered for marker in LIVE_HOST_MARKERS):
        raise LiveTradingDisabledError(
            "OANDA live/fxtrade endpoints are disabled. Use the practice API only."
        )


class OandaPracticeAdapter:
    """Paper/practice OANDA adapter implementing BrokerAdapter."""

    def __init__(
        self,
        *,
        account_id: str,
        api_token: str,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 10.0,
        base_url: str = PRACTICE_BASE_URL,
    ) -> None:
        _reject_live_url(base_url)
        if not account_id:
            raise ValueError("account_id is required.")
        if not api_token:
            raise ValueError("api_token is required.")

        self._account_id = account_id
        self._base_url = base_url.rstrip("/")
        self._client = httpx.Client(
            base_url=self._base_url,
            headers={
                "Authorization": f"Bearer {api_token}",
                "Content-Type": "application/json",
                "Accept-Datetime-Format": "RFC3339",
            },
            transport=transport,
            timeout=timeout,
        )

    @property
    def name(self) -> str:
        return "oanda-practice"

    @property
    def paper_mode(self) -> bool:
        return True

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OandaPracticeAdapter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def get_account(self) -> AccountSnapshot:
        payload = self._get(f"/v3/accounts/{self._account_id}")
        account = payload["account"]
        currency = str(account["currency"])
        balance = Decimal(str(account["balance"]))
        equity = Decimal(str(account.get("NAV", account["balance"])))
        unrealized = Decimal(str(account.get("unrealizedPL", "0")))
        return AccountSnapshot(
            account_id=str(account["id"]),
            currency=currency,
            balance=balance,
            equity=equity,
            unrealized_pnl=unrealized,
            paper=True,
        )

    def get_quote(self, instrument: str) -> Quote:
        symbol = normalize_instrument(instrument)
        payload = self._get(
            f"/v3/accounts/{self._account_id}/pricing",
            params={"instruments": symbol},
        )
        prices = payload.get("prices") or []
        if not prices:
            raise RuntimeError(f"OANDA practice returned no prices for {symbol}.")
        price = prices[0]
        bid = Decimal(str(price["bids"][0]["price"]))
        ask = Decimal(str(price["asks"][0]["price"]))
        stamp = price.get("time")
        when = (
            datetime.fromisoformat(stamp.replace("Z", "+00:00"))
            if stamp
            else datetime.now(timezone.utc)
        )
        return Quote(instrument=symbol, bid=bid, ask=ask, time=when)

    def place_paper_order(self, request: PaperOrderRequest) -> PaperOrderResult:
        if request.paper is not True:
            raise LiveTradingDisabledError("Orders must be paper/practice only.")
        symbol = normalize_instrument(request.instrument)
        body = {
            "order": {
                "type": "MARKET",
                "instrument": symbol,
                "units": str(request.units),
                "timeInForce": "FOK",
                "positionFill": "DEFAULT",
            }
        }
        payload = self._post(f"/v3/accounts/{self._account_id}/orders", json=body)
        fill = payload.get("orderFillTransaction") or {}
        created = payload.get("orderCreateTransaction") or {}
        order_id = str(fill.get("id") or created.get("id") or "unknown")
        fill_price = Decimal(str(fill["price"])) if fill.get("price") is not None else None
        status = "FILLED" if fill else str(created.get("reason", "CREATED"))
        return PaperOrderResult(
            order_id=order_id,
            instrument=symbol,
            units=request.units,
            fill_price=fill_price,
            paper=True,
            status=status,
        )

    def _get(self, path: str, params: dict[str, str] | None = None) -> dict[str, Any]:
        response = self._client.get(path, params=params)
        return self._parse(response)

    def _post(self, path: str, json: dict[str, Any]) -> dict[str, Any]:
        response = self._client.post(path, json=json)
        return self._parse(response)

    def _parse(self, response: httpx.Response) -> dict[str, Any]:
        _reject_live_url(str(response.request.url))
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise RuntimeError("OANDA practice returned a non-object JSON payload.")
        return payload
