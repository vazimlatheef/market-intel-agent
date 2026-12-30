"""OANDA v20 practice REST adapter.

Targets https://api-fxpractice.oanda.com only. Pass an httpx.MockTransport in
tests and the offline demo so no network call is required. Live fxtrade hosts
are rejected at construction time.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import httpx

from market_intel.exceptions import LiveTradingDisabledError
from market_intel.models import (
    AccountSnapshot,
    Candle,
    ClientExtensions,
    MbaCandle,
    PaperOrderRequest,
    PaperOrderResult,
    PracticeTrade,
    Quote,
    format_price,
    normalize_instrument,
    parse_oanda_time,
    pip_size_for,
    sanitize_client_id,
)

PRACTICE_BASE_URL = "https://api-fxpractice.oanda.com"
PRACTICE_HOST = "api-fxpractice.oanda.com"
LIVE_HOST_MARKERS = ("api-fxtrade.oanda.com", "fxtrade.oanda.com")
ALLOWED_GRANULARITIES = frozenset(
    {
        "S5",
        "S10",
        "S15",
        "S30",
        "M1",
        "M2",
        "M4",
        "M5",
        "M10",
        "M15",
        "M30",
        "H1",
        "H2",
        "H3",
        "H4",
        "H6",
        "H8",
        "H12",
        "D",
        "W",
        "M",
    }
)
ALLOWED_CANDLE_PRICES = frozenset({"M", "B", "A"})
MBA_CHUNK = timedelta(days=10)
DEFAULT_TAKE_PROFIT_MULTIPLE = Decimal("2")
CLIENT_TAG = "market-intel"


def format_oanda_rfc3339(when: datetime) -> str:
    """Format a UTC timestamp OANDA v20 accepts on candle `from`/`to`.

    Practice rejects fractional seconds on some candle windows and rejects
    any `to` that is still in the future. Seconds precision is enough for
    H1/H4 research fetches.
    """

    if when.tzinfo is None:
        raise ValueError("OANDA candle bounds must be timezone-aware.")
    utc = when.astimezone(timezone.utc).replace(microsecond=0)
    return utc.strftime("%Y-%m-%dT%H:%M:%SZ")


def clamp_mba_window(
    start: datetime,
    end: datetime,
    *,
    now: datetime | None = None,
) -> tuple[datetime, datetime] | None:
    """Return a fetchable [start, end) window, or None when nothing is available.

    `end` is never allowed past `now`. Equal or inverted windows after the
    clamp produce no request, which avoids OANDA 400s on empty ranges.
    """

    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("MBA candle bounds must be timezone-aware.")
    when = now or datetime.now(timezone.utc)
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    start_utc = start.astimezone(timezone.utc)
    end_utc = end.astimezone(timezone.utc)
    cap = when.astimezone(timezone.utc)
    if end_utc > cap:
        end_utc = cap
    if start_utc >= end_utc:
        return None
    return start_utc, end_utc


def _reject_live_url(url: str) -> None:
    lowered = url.lower()
    if any(marker in lowered for marker in LIVE_HOST_MARKERS):
        raise LiveTradingDisabledError(
            "OANDA live/fxtrade endpoints are disabled. Use the practice API only."
        )
    if PRACTICE_HOST not in lowered:
        raise LiveTradingDisabledError(
            "Only api-fxpractice.oanda.com is allowed. Live OANDA hosts are rejected."
        )


def _auth_headers(api_token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
        "Accept-Datetime-Format": "RFC3339",
    }


def discover_practice_account_id(
    api_token: str,
    *,
    transport: httpx.BaseTransport | None = None,
    timeout: float = 10.0,
    base_url: str = PRACTICE_BASE_URL,
) -> str:
    """Return the first practice account id from GET /v3/accounts."""

    _reject_live_url(base_url)
    if not api_token:
        raise ValueError("api_token is required.")
    with httpx.Client(
        base_url=base_url.rstrip("/"),
        headers=_auth_headers(api_token),
        transport=transport,
        timeout=timeout,
    ) as client:
        response = client.get("/v3/accounts")
        _reject_live_url(str(response.request.url))
        response.raise_for_status()
        payload = response.json()
    accounts = payload.get("accounts") if isinstance(payload, dict) else None
    if not accounts:
        raise RuntimeError("OANDA practice returned no accounts for this token.")
    account_id = str(accounts[0].get("id") or "")
    if not account_id:
        raise RuntimeError("OANDA practice account list omitted an account id.")
    return account_id


def bracket_prices(
    *,
    instrument: str,
    units: int,
    bid: Decimal,
    ask: Decimal,
    stop_pips: Decimal,
    take_profit_pips: Decimal,
) -> tuple[str, str]:
    """Return (stop_loss, take_profit) prices formatted to instrument precision."""

    pip = pip_size_for(instrument)
    stop_distance = Decimal(stop_pips) * pip
    take_distance = Decimal(take_profit_pips) * pip
    if units > 0:
        stop = Decimal(ask) - stop_distance
        take = Decimal(ask) + take_distance
    else:
        stop = Decimal(bid) + stop_distance
        take = Decimal(bid) - take_distance
    return format_price(instrument, stop), format_price(instrument, take)


def build_market_order_payload(
    request: PaperOrderRequest,
    *,
    bid: Decimal,
    ask: Decimal,
) -> dict[str, Any]:
    """Build a practice MARKET order with atomic brackets and clientExtensions."""

    symbol = normalize_instrument(request.instrument)
    take_profit_pips = (
        Decimal(request.take_profit_pips)
        if request.take_profit_pips is not None
        else Decimal(request.stop_pips) * DEFAULT_TAKE_PROFIT_MULTIPLE
    )
    stop_price, take_price = bracket_prices(
        instrument=symbol,
        units=request.units,
        bid=Decimal(bid),
        ask=Decimal(ask),
        stop_pips=Decimal(request.stop_pips),
        take_profit_pips=take_profit_pips,
    )
    extensions = request.client_extensions or ClientExtensions(
        id=sanitize_client_id(f"paper-{symbol}-{request.units}"),
        tag=CLIENT_TAG,
        comment="paper-practice",
    )
    client = {
        "id": sanitize_client_id(extensions.id),
        "tag": extensions.tag[:128],
        "comment": extensions.comment[:128],
    }
    return {
        "order": {
            "type": "MARKET",
            "instrument": symbol,
            "units": str(request.units),
            "timeInForce": "FOK",
            "positionFill": "DEFAULT",
            "stopLossOnFill": {"price": stop_price, "timeInForce": "GTC"},
            "takeProfitOnFill": {"price": take_price, "timeInForce": "GTC"},
            "clientExtensions": client,
            "tradeClientExtensions": client,
        }
    }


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
            headers=_auth_headers(api_token),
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
        when = parse_oanda_time(stamp) if stamp else datetime.now(timezone.utc)
        tradeable = bool(price.get("tradeable", True))
        return Quote(
            instrument=symbol,
            bid=bid,
            ask=ask,
            time=when,
            tradeable=tradeable,
        )

    def get_candles(
        self,
        instrument: str,
        granularity: str,
        count: int,
        price: str = "M",
    ) -> tuple[Candle, ...]:
        symbol = normalize_instrument(instrument)
        grain = granularity.strip().upper()
        kind = price.strip().upper()
        if grain not in ALLOWED_GRANULARITIES:
            raise ValueError(f"Unsupported candle granularity: {granularity!r}")
        if kind not in ALLOWED_CANDLE_PRICES:
            raise ValueError(f"Unsupported candle price component: {price!r}")
        if count <= 0:
            raise ValueError("Candle count must be positive.")
        payload = self._get(
            f"/v3/instruments/{symbol}/candles",
            params={
                "granularity": grain,
                "count": str(count),
                "price": kind,
            },
        )
        key = {"M": "mid", "B": "bid", "A": "ask"}[kind]
        rows = payload.get("candles") or []
        candles: list[Candle] = []
        for row in rows:
            ohlc = row.get(key) or row.get("mid") or {}
            candles.append(
                Candle(
                    instrument=symbol,
                    granularity=grain,
                    time=parse_oanda_time(str(row["time"])),
                    open=Decimal(str(ohlc["o"])),
                    high=Decimal(str(ohlc["h"])),
                    low=Decimal(str(ohlc["l"])),
                    close=Decimal(str(ohlc["c"])),
                    volume=int(row.get("volume") or 0),
                    complete=bool(row.get("complete")),
                    price=kind,  # type: ignore[arg-type]
                )
            )
        return tuple(candles)

    def get_mba_candles(
        self,
        instrument: str,
        granularity: str,
        *,
        start: datetime,
        end: datetime,
        now: datetime | None = None,
    ) -> tuple[MbaCandle, ...]:
        """Fetch mid/bid/ask candles for research backfill. Practice host only."""

        window = clamp_mba_window(start, end, now=now)
        if window is None:
            return ()
        start, end = window
        symbol = normalize_instrument(instrument)
        grain = granularity.strip().upper()
        if grain not in ALLOWED_GRANULARITIES:
            raise ValueError(f"Unsupported candle granularity: {granularity!r}")

        collected: dict[datetime, MbaCandle] = {}
        cursor = start
        while cursor < end:
            chunk_end = min(cursor + MBA_CHUNK, end)
            from_stamp = format_oanda_rfc3339(cursor)
            to_stamp = format_oanda_rfc3339(chunk_end)
            if from_stamp >= to_stamp:
                break
            payload = self._get(
                f"/v3/instruments/{symbol}/candles",
                params={
                    "granularity": grain,
                    "price": "MBA",
                    "from": from_stamp,
                    "to": to_stamp,
                },
            )
            for row in payload.get("candles") or []:
                parsed = _parse_mba_candle(row, instrument=symbol, granularity=grain)
                if parsed is not None:
                    collected[parsed.time] = parsed
            cursor = chunk_end
        return tuple(collected[stamp] for stamp in sorted(collected))

    def place_paper_order(self, request: PaperOrderRequest) -> PaperOrderResult:
        if request.paper is not True:
            raise LiveTradingDisabledError("Orders must be paper/practice only.")
        symbol = normalize_instrument(request.instrument)
        quote = self.get_quote(symbol)
        body = build_market_order_payload(request, bid=quote.bid, ask=quote.ask)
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

    def list_open_trades(self, *, tag: str = CLIENT_TAG) -> tuple[PracticeTrade, ...]:
        payload = self._get(f"/v3/accounts/{self._account_id}/openTrades")
        return _filter_trades(payload.get("trades") or [], tag=tag, default_state="OPEN")

    def list_closed_trades(
        self,
        *,
        tag: str = CLIENT_TAG,
        count: int = 500,
    ) -> tuple[PracticeTrade, ...]:
        payload = self._get(
            f"/v3/accounts/{self._account_id}/trades",
            params={"state": "CLOSED", "count": str(count)},
        )
        return _filter_trades(payload.get("trades") or [], tag=tag, default_state="CLOSED")

    def find_trade_by_client_id(self, client_id: str) -> PracticeTrade | None:
        wanted = sanitize_client_id(client_id)
        for trade in (*self.list_open_trades(tag=""), *self.list_closed_trades(tag="")):
            if trade.client_id == wanted:
                return trade
        return None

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


def _ohlc(row: dict[str, Any], key: str) -> dict[str, Any]:
    block = row.get(key) or {}
    if not isinstance(block, dict) or not block:
        raise RuntimeError(f"OANDA practice candle omitted {key} OHLC.")
    return block


def _parse_mba_candle(
    row: dict[str, Any],
    *,
    instrument: str,
    granularity: str,
) -> MbaCandle | None:
    if not isinstance(row, dict) or not row.get("time"):
        return None
    mid = _ohlc(row, "mid")
    bid = row.get("bid") or mid
    ask = row.get("ask") or mid
    if not isinstance(bid, dict):
        bid = mid
    if not isinstance(ask, dict):
        ask = mid
    return MbaCandle(
        instrument=instrument,
        granularity=granularity,
        time=parse_oanda_time(str(row["time"])),
        volume=int(row.get("volume") or 0),
        complete=bool(row.get("complete")),
        mid_open=Decimal(str(mid["o"])),
        mid_high=Decimal(str(mid["h"])),
        mid_low=Decimal(str(mid["l"])),
        mid_close=Decimal(str(mid["c"])),
        bid_open=Decimal(str(bid["o"])),
        bid_high=Decimal(str(bid["h"])),
        bid_low=Decimal(str(bid["l"])),
        bid_close=Decimal(str(bid["c"])),
        ask_open=Decimal(str(ask["o"])),
        ask_high=Decimal(str(ask["h"])),
        ask_low=Decimal(str(ask["l"])),
        ask_close=Decimal(str(ask["c"])),
    )


def _filter_trades(
    rows: list[Any],
    *,
    tag: str,
    default_state: str,
) -> tuple[PracticeTrade, ...]:
    trades: list[PracticeTrade] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        parsed = _parse_practice_trade(row, default_state=default_state)
        if parsed is None:
            continue
        if tag and parsed.client_tag != tag:
            continue
        trades.append(parsed)
    return tuple(trades)


def _parse_practice_trade(row: dict[str, Any], *, default_state: str) -> PracticeTrade | None:
    trade_id = str(row.get("id") or "")
    instrument = str(row.get("instrument") or "")
    if not trade_id or not instrument:
        return None
    raw_units = row.get("initialUnits", row.get("currentUnits", "0"))
    units = int(Decimal(str(raw_units)))
    extensions = row.get("clientExtensions") or row.get("tradeClientExtensions") or {}
    state_raw = str(row.get("state") or default_state).upper()
    state: str = "CLOSED" if state_raw == "CLOSED" else "OPEN"
    close_stamp = row.get("closeTime")
    exit_price = row.get("averageClosePrice")
    return PracticeTrade(
        trade_id=trade_id,
        instrument=normalize_instrument(instrument),
        units=units,
        entry_price=Decimal(str(row.get("price") or "0")),
        exit_price=Decimal(str(exit_price)) if exit_price not in (None, "") else None,
        opened_at=parse_oanda_time(str(row.get("openTime"))),
        closed_at=parse_oanda_time(str(close_stamp)) if close_stamp else None,
        realized_pnl=Decimal(str(row.get("realizedPL") or "0")),
        state=state,  # type: ignore[arg-type]
        client_id=str(extensions.get("id") or ""),
        client_tag=str(extensions.get("tag") or ""),
        client_comment=str(extensions.get("comment") or ""),
        paper=True,
    )
