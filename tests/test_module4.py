"""Module 4: execution guards, candles, virtual equity, and read-only probe."""

from datetime import datetime, timezone
from decimal import Decimal

from market_intel.adapters.oanda import OandaPracticeAdapter, discover_practice_account_id
from market_intel.models import Candle, Quote, completed_candles, spread_in_pips
from market_intel.offline import (
    DEMO_ACCOUNT_ID,
    DEMO_NOW,
    DEMO_TOKEN,
    demo_h1_candles,
    oanda_practice_mock_transport,
)
from market_intel.probe import run_oanda_probe
from market_intel.risk.guardrails import TradeProposal, enforce_safety_overlay
from market_intel.signals.candles import baseline_candle_signal
from market_intel.models import Side

NOW = datetime(2026, 3, 12, 12, 0, tzinfo=timezone.utc)
PIP = Decimal("0.08")


def _proposal(**overrides: object) -> TradeProposal:
    payload = {
        "instrument": "GBP_USD",
        "action": Side.BUY,
        "risk_fraction": Decimal("0.01"),
        "stop_pips": Decimal("25"),
        "rationale": "test",
        "source": "test",
    }
    payload.update(overrides)
    return TradeProposal.model_validate(payload)


def test_spread_in_pips_for_gbp_usd() -> None:
    quote = Quote(
        instrument="GBP_USD",
        bid=Decimal("1.27000"),
        ask=Decimal("1.27132"),
        time=NOW,
    )
    assert spread_in_pips(quote) == Decimal("13.2")


def test_overlay_blocks_untradeable_market() -> None:
    decision = enforce_safety_overlay(
        _proposal(),
        equity=Decimal("100"),
        week_start_equity=Decimal("100"),
        now=NOW,
        events=(),
        pip_value_per_1000_units=PIP,
        tradeable=False,
    )
    assert decision.allowed is False
    assert decision.final_action is Side.HOLD
    assert decision.overridden is True
    assert any("not tradeable" in reason for reason in decision.reasons)


def test_overlay_blocks_wide_boxing_day_spread() -> None:
    decision = enforce_safety_overlay(
        _proposal(),
        equity=Decimal("100"),
        week_start_equity=Decimal("100"),
        now=NOW,
        events=(),
        pip_value_per_1000_units=PIP,
        spread_pips=Decimal("13.2"),
        max_spread_pips=Decimal("3.0"),
    )
    assert decision.allowed is False
    assert decision.overridden is True
    assert any("13.2" in reason and "spread" in reason.lower() for reason in decision.reasons)


def test_virtual_equity_cap_sizes_half_pound_risk() -> None:
    decision = enforce_safety_overlay(
        _proposal(),
        equity=Decimal("100000"),
        week_start_equity=Decimal("100000"),
        now=NOW,
        events=(),
        pip_value_per_1000_units=PIP,
        virtual_equity_cap=Decimal("50"),
    )
    assert decision.allowed is True
    assert decision.sizing is not None
    assert decision.sizing.equity == Decimal("50")
    assert decision.sizing.risk_amount == Decimal("0.50")
    assert decision.units == 250


def test_incomplete_candles_are_dropped() -> None:
    rows = demo_h1_candles(count=6, include_incomplete=True)
    candles = []
    for row in rows:
        mid = row["mid"]
        candles.append(
            Candle(
                instrument="GBP_USD",
                granularity="H1",
                time=datetime.fromisoformat(row["time"].replace("Z", "+00:00")),
                open=Decimal(mid["o"]),
                high=Decimal(mid["h"]),
                low=Decimal(mid["l"]),
                close=Decimal(mid["c"]),
                volume=int(row["volume"]),
                complete=bool(row["complete"]),
            )
        )
    done = completed_candles(candles)
    assert len(candles) == 6
    assert len(done) == 5
    assert all(candle.complete for candle in done)
    assert candles[-1].complete is False


def test_candle_signal_ignores_incomplete_repaint() -> None:
    adapter = OandaPracticeAdapter(
        account_id=DEMO_ACCOUNT_ID,
        api_token=DEMO_TOKEN,
        transport=oanda_practice_mock_transport(),
    )
    try:
        candles = adapter.get_candles("GBP_USD", "H1", 24)
    finally:
        adapter.close()
    proposal = baseline_candle_signal(candles, instrument="GBP_USD", now=DEMO_NOW)
    assert proposal.source == "candle-baseline"
    assert all(candle.complete for candle in completed_candles(candles))
    weekend = baseline_candle_signal(
        candles,
        instrument="GBP_USD",
        now=datetime(2026, 3, 14, 12, 0, tzinfo=timezone.utc),
    )
    assert weekend.action is Side.HOLD


def test_discover_account_id_from_practice_list() -> None:
    account_id = discover_practice_account_id(
        DEMO_TOKEN,
        transport=oanda_practice_mock_transport(),
    )
    assert account_id == DEMO_ACCOUNT_ID


def test_oanda_probe_is_read_only_and_hides_token(capsys) -> None:
    placed = {"orders": 0}

    inner = oanda_practice_mock_transport(equity=Decimal("100000.00"))

    def handler(request):
        if request.method == "POST":
            placed["orders"] += 1
        return inner.handle_request(request)

    import httpx

    code = run_oanda_probe(
        api_token=DEMO_TOKEN,
        account_id="",
        transport=httpx.MockTransport(handler),
        now=DEMO_NOW,
        virtual_cap=Decimal("50"),
    )
    output = capsys.readouterr().out
    assert code == 0
    assert placed["orders"] == 0
    assert DEMO_TOKEN not in output
    assert "READ-ONLY" in output
    assert "No order was submitted" in output
    assert "Spread" in output
    assert "completed" in output
    assert "Virtual equity" in output


def test_oanda_probe_requires_token(capsys, monkeypatch) -> None:
    monkeypatch.delenv("OANDA_API_TOKEN", raising=False)
    assert run_oanda_probe(api_token="") == 1
    assert "OANDA_API_TOKEN" in capsys.readouterr().out


def test_quote_tradeable_false_from_adapter() -> None:
    adapter = OandaPracticeAdapter(
        account_id=DEMO_ACCOUNT_ID,
        api_token=DEMO_TOKEN,
        transport=oanda_practice_mock_transport(tradeable=False),
    )
    try:
        quote = adapter.get_quote("GBP_USD")
    finally:
        adapter.close()
    assert quote.tradeable is False
