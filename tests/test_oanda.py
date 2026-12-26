"""OANDA practice adapter over httpx.MockTransport — 100% offline."""

from decimal import Decimal

import httpx
import pytest

from market_intel.adapters.base import BrokerAdapter
from market_intel.adapters.oanda import PRACTICE_BASE_URL, OandaPracticeAdapter
from market_intel.exceptions import LiveTradingDisabledError
from market_intel.models import ClientExtensions, PaperOrderRequest
from market_intel.offline import DEMO_ACCOUNT_ID, DEMO_TOKEN, oanda_practice_mock_transport


def test_practice_adapter_matches_broker_protocol(practice_broker: OandaPracticeAdapter) -> None:
    assert isinstance(practice_broker, BrokerAdapter)
    assert practice_broker.paper_mode is True
    assert practice_broker.name == "oanda-practice"


def test_get_account_reads_practice_nav(practice_broker: OandaPracticeAdapter) -> None:
    account = practice_broker.get_account()
    assert account.account_id == DEMO_ACCOUNT_ID
    assert account.currency == "GBP"
    assert account.equity == Decimal("100.00")
    assert account.paper is True


def test_get_quote_reads_bid_ask(practice_broker: OandaPracticeAdapter) -> None:
    quote = practice_broker.get_quote("GBP/USD")
    assert quote.instrument == "GBP_USD"
    assert quote.bid == Decimal("1.27000")
    assert quote.ask == Decimal("1.27020")


def test_place_paper_order_posts_to_practice_orders(practice_broker: OandaPracticeAdapter) -> None:
    result = practice_broker.place_paper_order(
        PaperOrderRequest(instrument="GBP_USD", units=500, stop_pips=Decimal("25"))
    )
    assert result.paper is True
    assert result.units == 500
    assert result.fill_price == Decimal("1.27020")
    assert result.status == "FILLED"


def test_place_paper_order_stamps_brackets_and_client_extensions() -> None:
    captured: list[dict] = []
    adapter = OandaPracticeAdapter(
        account_id=DEMO_ACCOUNT_ID,
        api_token=DEMO_TOKEN,
        transport=oanda_practice_mock_transport(captured_orders=captured),
    )
    try:
        adapter.place_paper_order(
            PaperOrderRequest(
                instrument="GBP_USD",
                units=500,
                stop_pips=Decimal("25"),
                take_profit_pips=Decimal("50"),
                client_extensions=ClientExtensions(
                    id="run-1-order",
                    tag="market-intel",
                    comment="run-1",
                ),
            )
        )
    finally:
        adapter.close()
    order = captured[0]["order"]
    assert order["clientExtensions"]["id"] == "run-1-order"
    assert order["stopLossOnFill"]["price"] == "1.26770"
    assert order["takeProfitOnFill"]["price"] == "1.27520"
    assert order["tradeClientExtensions"]["id"] == "run-1-order"


def test_get_candles_parses_complete_flag(practice_broker: OandaPracticeAdapter) -> None:
    candles = practice_broker.get_candles("GBP_USD", "H1", 24, price="M")
    assert candles
    assert candles[0].instrument == "GBP_USD"
    assert any(candle.complete is False for candle in candles)
    assert all(candle.complete is True for candle in candles if candle.complete)


def test_live_fxtrade_base_url_is_rejected() -> None:
    with pytest.raises(LiveTradingDisabledError):
        OandaPracticeAdapter(
            account_id=DEMO_ACCOUNT_ID,
            api_token=DEMO_TOKEN,
            base_url="https://api-fxtrade.oanda.com",
            transport=oanda_practice_mock_transport(),
        )


def test_non_practice_host_is_rejected() -> None:
    with pytest.raises(LiveTradingDisabledError):
        OandaPracticeAdapter(
            account_id=DEMO_ACCOUNT_ID,
            api_token=DEMO_TOKEN,
            base_url="https://example.invalid",
            transport=oanda_practice_mock_transport(),
        )


def test_mock_transport_never_needs_network() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        assert request.url.host == "api-fxpractice.oanda.com"
        if request.url.path.endswith("/pricing"):
            return httpx.Response(
                200,
                json={
                    "prices": [
                        {
                            "instrument": "EUR_USD",
                            "time": "2026-03-12T12:00:00Z",
                            "bids": [{"price": "1.08000"}],
                            "asks": [{"price": "1.08020"}],
                        }
                    ]
                },
            )
        return httpx.Response(404, json={"errorMessage": "unexpected"})

    adapter = OandaPracticeAdapter(
        account_id=DEMO_ACCOUNT_ID,
        api_token="offline",
        transport=httpx.MockTransport(handler),
    )
    try:
        quote = adapter.get_quote("EUR_USD")
    finally:
        adapter.close()
    assert quote.bid == Decimal("1.08000")
    assert seen
    assert PRACTICE_BASE_URL.startswith("https://api-fxpractice.oanda.com")


def test_unmocked_path_raises(practice_broker: OandaPracticeAdapter) -> None:
    with pytest.raises(httpx.HTTPStatusError):
        practice_broker._get("/v3/accounts/does-not-exist")
