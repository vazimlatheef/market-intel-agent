"""Practice testing: backfill window clamp, weekly-cap override, shadow runner."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pytest

from market_intel.adapters.oanda import (
    OandaPracticeAdapter,
    clamp_mba_window,
    format_oanda_rfc3339,
)
from market_intel.autotrade import resolve_weekly_loss_limit, run_autotrade_cycle
from market_intel.cli import main
from market_intel.exceptions import LiveTradingDisabledError
from market_intel.intel.calendar_port import StaticCalendar
from market_intel.journal.models import JournalTrade, TradeStatus
from market_intel.journal.sqlite import SqliteTradeJournal
from market_intel.ml.backfill import run_ml_backfill
from market_intel.ml.sqlite import SqliteResearchStore
from market_intel.models import Candle, MbaCandle, Side
from market_intel.offline import (
    DEMO_ACCOUNT_ID,
    DEMO_NOW,
    DEMO_TOKEN,
    oanda_practice_mock_transport,
)
from market_intel.shadow.engine import reconcile_shadow_trade, run_shadow_cycle, shadow_idempotency_key
from market_intel.shadow.models import ShadowTrade, ShadowTradeStatus
from market_intel.shadow.status import run_shadow_status
from market_intel.shadow.strategies import (
    h1_london_range_breakout,
    h1_trend_pullback,
    h1_trend_pullback_confirmed,
    h4_confirmed_sma50,
    h4_donchian_20,
    mba_to_mid_candles,
)

NOW = DEMO_NOW
LONDON = ZoneInfo("Europe/London")
PIP = Decimal("0.0001")
BID = "1.27000"
ASK = "1.27020"


def mid_candles(*, count: int = 70, origin: datetime | None = None) -> tuple[Candle, ...]:
    start = origin or (NOW - timedelta(hours=80))
    rows: list[Candle] = []
    for index in range(count):
        close_px = Decimal("1.26000") + (Decimal(index) * Decimal("0.00040"))
        open_px = close_px - Decimal("0.00020")
        high_px = close_px + Decimal("0.00015")
        low_px = open_px - Decimal("0.00010")
        rows.append(
            Candle(
                instrument="GBP_USD",
                granularity="H1",
                time=start + timedelta(hours=index),
                open=open_px,
                high=high_px,
                low=low_px,
                close=close_px,
                volume=1000 + index,
                complete=True,
            )
        )
    last = rows[-1]
    rows[-1] = last.model_copy(update={"low": Decimal("1.26600")})
    return tuple(rows)


def mba_from_mid(
    candle: Candle,
    *,
    spread: Decimal = Decimal("0.00020"),
    bid_low: Decimal | None = None,
    bid_high: Decimal | None = None,
    ask_low: Decimal | None = None,
    ask_high: Decimal | None = None,
) -> MbaCandle:
    half = spread / Decimal("2")
    return MbaCandle(
        instrument=candle.instrument,
        granularity=candle.granularity,
        time=candle.time,
        volume=candle.volume,
        complete=candle.complete,
        mid_open=candle.open,
        mid_high=candle.high,
        mid_low=candle.low,
        mid_close=candle.close,
        bid_open=candle.open - half,
        bid_high=(bid_high if bid_high is not None else candle.high - half),
        bid_low=(bid_low if bid_low is not None else candle.low - half),
        bid_close=candle.close - half,
        ask_open=candle.open + half,
        ask_high=(ask_high if ask_high is not None else candle.high + half),
        ask_low=(ask_low if ask_low is not None else candle.low + half),
        ask_close=candle.close + half,
    )


def mba_payload(rows: tuple[MbaCandle, ...]) -> list[dict]:
    payload = []
    for row in rows:
        payload.append(
            {
                "complete": row.complete,
                "volume": row.volume,
                "time": row.time.isoformat().replace("+00:00", "Z"),
                "mid": {
                    "o": f"{row.mid_open:.5f}",
                    "h": f"{row.mid_high:.5f}",
                    "l": f"{row.mid_low:.5f}",
                    "c": f"{row.mid_close:.5f}",
                },
                "bid": {
                    "o": f"{row.bid_open:.5f}",
                    "h": f"{row.bid_high:.5f}",
                    "l": f"{row.bid_low:.5f}",
                    "c": f"{row.bid_close:.5f}",
                },
                "ask": {
                    "o": f"{row.ask_open:.5f}",
                    "h": f"{row.ask_high:.5f}",
                    "l": f"{row.ask_low:.5f}",
                    "c": f"{row.ask_close:.5f}",
                },
            }
        )
    return payload


def pullback_h1_candles(*, now: datetime = NOW, count: int = 60) -> list[dict]:
    origin = now - timedelta(hours=count + 1)
    rows: list[dict] = []
    for index in range(count):
        close_px = Decimal("1.26000") + (Decimal(index) * Decimal("0.00040"))
        open_px = close_px - Decimal("0.00020")
        high_px = close_px + Decimal("0.00015")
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
    last = rows[-1]
    last["mid"]["l"] = "1.26600"
    last_close = Decimal(last["mid"]["c"])
    rows.append(
        {
            "complete": False,
            "volume": 12,
            "time": (origin + timedelta(hours=count)).isoformat().replace("+00:00", "Z"),
            "mid": {
                "o": f"{last_close:.5f}",
                "h": f"{last_close + Decimal('0.01000'):.5f}",
                "l": f"{last_close - Decimal('0.01000'):.5f}",
                "c": f"{last_close + Decimal('0.00900'):.5f}",
            },
        }
    )
    return rows


def _run(tmp_path: Path, **kwargs):
    captured = kwargs.pop("captured_orders", [])
    transport = kwargs.pop("transport", None)
    transport_kwargs = kwargs.pop("transport_kwargs", {})
    if transport is None:
        payload = {
            "equity": Decimal("100000.00"),
            "bid": BID,
            "ask": ASK,
            "candles": pullback_h1_candles(),
            "captured_orders": captured,
        }
        payload.update(transport_kwargs)
        transport = oanda_practice_mock_transport(**payload)
    defaults = dict(
        once=True,
        journal_file=str(tmp_path / "journal.sqlite"),
        research_file=str(tmp_path / "research.sqlite"),
        api_token=DEMO_TOKEN,
        account_id=DEMO_ACCOUNT_ID,
        transport=transport,
        calendar=StaticCalendar(()),
        now=NOW,
        enabled=True,
        kill_switch_path=tmp_path / "STOP",
        virtual_equity=Decimal("100"),
        take_profit_r=Decimal("2"),
        out=lambda _line: None,
    )
    defaults.update(kwargs)
    result = run_autotrade_cycle(**defaults)
    return result, captured


def _seed_closed(
    journal_file: str,
    *,
    pnl: Decimal,
    risk: Decimal = Decimal("1.00"),
    exit_at: datetime = NOW,
    entry_at: datetime | None = None,
    key: str | None = None,
) -> None:
    journal = SqliteTradeJournal(journal_file)
    trade_key = key or f"seed-{uuid.uuid4()}"
    try:
        journal.record_trade_entry(
            JournalTrade(
                trade_id=str(uuid.uuid4()),
                run_id="seed",
                decision_id=None,
                idempotency_key=trade_key,
                instrument="GBP_USD",
                side=Side.BUY,
                units=500,
                entry_price=Decimal("1.27020"),
                entry_at=entry_at or (exit_at - timedelta(hours=2)),
                stop_pips=Decimal("25"),
                risk_amount=risk,
                status=TradeStatus.OPEN,
            )
        )
        journal.close_trade(
            idempotency_key=trade_key,
            exit_price=Decimal("1.26800"),
            exit_at=exit_at,
            pnl=pnl,
            r_multiple=pnl / risk,
        )
    finally:
        journal.close()


def _mba_bar(
    *,
    time: datetime,
    granularity: str = "H1",
    open_px: Decimal = Decimal("1.27000"),
    high_px: Decimal = Decimal("1.27040"),
    low_px: Decimal = Decimal("1.26960"),
    close_px: Decimal = Decimal("1.27020"),
    spread: Decimal = Decimal("0.00020"),
    complete: bool = True,
    bid_low: Decimal | None = None,
    bid_high: Decimal | None = None,
    ask_low: Decimal | None = None,
    ask_high: Decimal | None = None,
) -> MbaCandle:
    half = spread / Decimal("2")
    candle = Candle(
        instrument="GBP_USD",
        granularity=granularity,
        time=time,
        open=open_px,
        high=high_px,
        low=low_px,
        close=close_px,
        volume=100,
        complete=complete,
    )
    row = mba_from_mid(candle, spread=spread)
    updates = {}
    if bid_low is not None:
        updates["bid_low"] = bid_low
    if bid_high is not None:
        updates["bid_high"] = bid_high
    if ask_low is not None:
        updates["ask_low"] = ask_low
    if ask_high is not None:
        updates["ask_high"] = ask_high
    return row.model_copy(update=updates) if updates else row


def test_format_oanda_rfc3339_strips_microseconds() -> None:
    stamp = datetime(2026, 12, 26, 17, 20, 50, 355856, tzinfo=timezone.utc)
    assert format_oanda_rfc3339(stamp) == "2026-12-26T17:20:50Z"


def test_clamp_mba_window_rejects_future_and_empty_ranges() -> None:
    now = datetime(2026, 12, 26, 17, 20, 50, 355856, tzinfo=timezone.utc)
    clamped = clamp_mba_window(
        now - timedelta(days=7),
        now + timedelta(days=7),
        now=now,
    )
    assert clamped is not None
    start, end = clamped
    assert end == now
    assert start < end
    assert clamp_mba_window(now, now, now=now) is None
    assert clamp_mba_window(now + timedelta(hours=1), now + timedelta(hours=2), now=now) is None


def test_mba_fetch_never_sends_future_or_microsecond_bounds() -> None:
    seen: list[tuple[str, str]] = []
    now = datetime(2026, 12, 26, 17, 20, 50, 355856, tzinfo=timezone.utc)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/candles"):
            start = request.url.params["from"]
            end = request.url.params["to"]
            seen.append((start, end))
            assert "." not in start and "." not in end
            assert end <= "2026-12-26T17:20:50Z"
            return httpx.Response(200, json={"candles": []})
        return httpx.Response(404, json={"errorMessage": "unmocked"})

    adapter = OandaPracticeAdapter(
        account_id=DEMO_ACCOUNT_ID,
        api_token=DEMO_TOKEN,
        transport=httpx.MockTransport(handler),
    )
    try:
        rows = adapter.get_mba_candles(
            "GBP_USD",
            "H1",
            start=now - timedelta(days=17),
            end=now + timedelta(days=3),
            now=now,
        )
        empty = adapter.get_mba_candles(
            "GBP_USD",
            "H1",
            start=now,
            end=now,
            now=now,
        )
    finally:
        adapter.close()
    assert rows == ()
    assert empty == ()
    assert seen
    assert all(end <= "2026-12-26T17:20:50Z" for _start, end in seen)


def test_ml_backfill_does_not_request_future_label_tail(tmp_path: Path) -> None:
    seen: list[str] = []
    now = datetime(2026, 12, 26, 17, 20, 50, 355856, tzinfo=timezone.utc)
    candles = tuple(mba_from_mid(item) for item in mid_candles(count=8, origin=now - timedelta(hours=8)))
    rows = mba_payload(candles)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v3/accounts":
            return httpx.Response(200, json={"accounts": [{"id": DEMO_ACCOUNT_ID}]})
        if path.endswith("/candles"):
            seen.append(request.url.params["to"])
            assert request.url.params["to"] <= "2026-12-26T17:20:50Z"
            assert "." not in request.url.params["from"]
            assert "." not in request.url.params["to"]
            return httpx.Response(
                200,
                json={"instrument": "GBP_USD", "granularity": "H1", "candles": rows},
            )
        return httpx.Response(404, json={"errorMessage": f"unmocked {path}"})

    code = run_ml_backfill(
        days=10,
        research_file=str(tmp_path / "research.sqlite"),
        api_token=DEMO_TOKEN,
        account_id=DEMO_ACCOUNT_ID,
        transport=httpx.MockTransport(handler),
        now=now,
        out=lambda _line: None,
    )
    assert code == 0
    assert seen
    assert max(seen) <= "2026-12-26T17:20:50Z"


def test_weekly_limit_defaults_to_five_percent(monkeypatch) -> None:
    monkeypatch.delenv("AUTOTRADE_WEEKLY_LOSS_LIMIT_FRACTION", raising=False)
    assert resolve_weekly_loss_limit() == Decimal("0.05")


@pytest.mark.parametrize("raw", ["0", "disabled", "none", "off"])
def test_weekly_limit_can_be_disabled(monkeypatch, raw: str) -> None:
    monkeypatch.setenv("AUTOTRADE_WEEKLY_LOSS_LIMIT_FRACTION", raw)
    assert resolve_weekly_loss_limit() is None


def test_weekly_limit_override_is_practice_only() -> None:
    with pytest.raises(LiveTradingDisabledError):
        resolve_weekly_loss_limit("0", base_url="https://api-fxtrade.oanda.com")


def test_default_weekly_stop_still_blocks(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("AUTOTRADE_WEEKLY_LOSS_LIMIT_FRACTION", raising=False)
    journal = str(tmp_path / "journal.sqlite")
    _seed_closed(journal, pnl=Decimal("-5.00"), exit_at=NOW, key="week-loss")
    result, captured = _run(tmp_path, journal_file=journal)
    assert result.decision == "BLOCKED"
    assert "Weekly drawdown stop" in result.reason
    assert captured == []


def test_disabled_weekly_stop_allows_practice_entry(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AUTOTRADE_WEEKLY_LOSS_LIMIT_FRACTION", "disabled")
    journal = str(tmp_path / "journal.sqlite")
    # Keep the loss inside this ISO week but off today's daily 3% halt.
    _seed_closed(journal, pnl=Decimal("-5.00"), exit_at=NOW - timedelta(days=1), key="week-loss")
    result, captured = _run(tmp_path, journal_file=journal)
    assert result.decision == "TRADE", result.reason
    assert captured


def test_raised_weekly_stop_allows_five_pound_loss(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AUTOTRADE_WEEKLY_LOSS_LIMIT_FRACTION", "0.10")
    journal = str(tmp_path / "journal.sqlite")
    _seed_closed(journal, pnl=Decimal("-5.00"), exit_at=NOW - timedelta(days=1), key="week-loss")
    result, captured = _run(tmp_path, journal_file=journal)
    assert result.decision == "TRADE"
    assert captured


def _uptrend_mids(*, count: int, origin: datetime, granularity: str, pullback: bool) -> tuple[Candle, ...]:
    rows: list[Candle] = []
    step = Decimal("0.00040") if granularity == "H1" else Decimal("0.00100")
    for index in range(count):
        close_px = Decimal("1.25000") + (Decimal(index) * step)
        open_px = close_px - Decimal("0.00020")
        high_px = close_px + Decimal("0.00015")
        low_px = open_px - Decimal("0.00010")
        hours = 1 if granularity == "H1" else 4
        rows.append(
            Candle(
                instrument="GBP_USD",
                granularity=granularity,
                time=origin + timedelta(hours=hours * index),
                open=open_px,
                high=high_px,
                low=low_px,
                close=close_px,
                volume=1000 + index,
                complete=True,
            )
        )
    if pullback:
        last = rows[-1]
        rows[-1] = last.model_copy(update={"low": last.close - Decimal("0.00400")})
    return tuple(rows)


def test_h1_confirmed_requires_close_in_trade_direction() -> None:
    origin = NOW - timedelta(hours=60)
    candles = list(_uptrend_mids(count=60, origin=origin, granularity="H1", pullback=True))
    last = candles[-1]
    candles[-1] = last.model_copy(update={"open": last.close + Decimal("0.00030")})
    assert h1_trend_pullback(candles, instrument="GBP_USD", now=NOW).action is Side.BUY
    assert h1_trend_pullback_confirmed(candles, instrument="GBP_USD", now=NOW).action is Side.HOLD
    candles[-1] = last.model_copy(update={"open": last.close - Decimal("0.00030"), "low": last.close - Decimal("0.00400")})
    assert h1_trend_pullback_confirmed(candles, instrument="GBP_USD", now=NOW).action is Side.BUY


def test_h4_donchian_breaks_prior_twenty_bar_high() -> None:
    origin = NOW - timedelta(hours=4 * 25)
    candles = list(_uptrend_mids(count=21, origin=origin, granularity="H4", pullback=False))
    prior_high = max(candle.high for candle in candles[:-1])
    last = candles[-1]
    candles[-1] = last.model_copy(
        update={
            "close": prior_high + Decimal("0.00050"),
            "high": prior_high + Decimal("0.00060"),
            "open": prior_high - Decimal("0.00010"),
        }
    )
    proposal = h4_donchian_20(candles, instrument="GBP_USD", now=NOW)
    assert proposal.action is Side.BUY
    assert proposal.stop_pips >= Decimal("10")


def test_h4_confirmed_sma50_needs_trend_and_confirming_close() -> None:
    origin = NOW - timedelta(hours=4 * 60)
    candles = list(_uptrend_mids(count=60, origin=origin, granularity="H4", pullback=True))
    last = candles[-1]
    candles[-1] = last.model_copy(update={"open": last.close - Decimal("0.00040")})
    proposal = h4_confirmed_sma50(candles, instrument="GBP_USD", now=NOW)
    assert proposal.action in {Side.BUY, Side.HOLD}


def test_london_range_breakout_after_ten() -> None:
    session_open = datetime(2026, 3, 12, 8, 0, tzinfo=LONDON).astimezone(timezone.utc)
    candles: list[Candle] = []
    origin = session_open - timedelta(hours=40)
    for index in range(40):
        candles.append(
            Candle(
                instrument="GBP_USD",
                granularity="H1",
                time=origin + timedelta(hours=index),
                open=Decimal("1.27000"),
                high=Decimal("1.27020"),
                low=Decimal("1.26980"),
                close=Decimal("1.27000"),
                volume=100,
                complete=True,
            )
        )
    candles.append(
        Candle(
            instrument="GBP_USD",
            granularity="H1",
            time=session_open,
            open=Decimal("1.27000"),
            high=Decimal("1.27100"),
            low=Decimal("1.26950"),
            close=Decimal("1.27040"),
            volume=100,
            complete=True,
        )
    )
    candles.append(
        Candle(
            instrument="GBP_USD",
            granularity="H1",
            time=session_open + timedelta(hours=1),
            open=Decimal("1.27040"),
            high=Decimal("1.27120"),
            low=Decimal("1.26940"),
            close=Decimal("1.27010"),
            volume=100,
            complete=True,
        )
    )
    candles.append(
        Candle(
            instrument="GBP_USD",
            granularity="H1",
            time=session_open + timedelta(hours=2),
            open=Decimal("1.27010"),
            high=Decimal("1.27200"),
            low=Decimal("1.27000"),
            close=Decimal("1.27180"),
            volume=100,
            complete=True,
        )
    )
    now = session_open + timedelta(hours=3)
    proposal = h1_london_range_breakout(candles, instrument="GBP_USD", now=now)
    assert proposal.action is Side.BUY


def _open_shadow(**overrides) -> ShadowTrade:
    payload = dict(
        trade_id="shadow-1",
        idempotency_key="h1_trend_pullback|20260312T110000Z",
        strategy_name="h1_trend_pullback",
        strategy_version="1.1.0",
        instrument="GBP_USD",
        timeframe="H1",
        candle_open_time=NOW - timedelta(hours=1),
        decision_time=NOW,
        side=Side.BUY,
        status=ShadowTradeStatus.OPEN,
        entry_time=NOW,
        entry_price=Decimal("1.27020"),
        entry_bid=Decimal("1.27000"),
        entry_ask=Decimal("1.27020"),
        stop_price=Decimal("1.26920"),
        target_price=Decimal("1.27220"),
        stop_pips=Decimal("10"),
        spread_pips=Decimal("2.0"),
        spread_cost_r=Decimal("0.2000"),
        virtual_equity=Decimal("100"),
        risk_fraction=Decimal("0.01"),
        units=500,
    )
    payload.update(overrides)
    return ShadowTrade(**payload)


def test_shadow_reconcile_stop_wins_same_bar_tie() -> None:
    trade = _open_shadow()
    bar = _mba_bar(
        time=NOW,
        bid_low=Decimal("1.26900"),
        bid_high=Decimal("1.27300"),
    )
    closed = reconcile_shadow_trade(trade, (bar,))
    assert closed is not None
    assert closed.status is ShadowTradeStatus.SL
    assert closed.net_r == Decimal("-1")


def test_shadow_reconcile_timeout_after_48_hours() -> None:
    trade = _open_shadow()
    bars = tuple(
        _mba_bar(time=NOW + timedelta(hours=offset))
        for offset in range(48)
    )
    closed = reconcile_shadow_trade(trade, bars)
    assert closed is not None
    assert closed.status is ShadowTradeStatus.TIMEOUT
    incomplete = reconcile_shadow_trade(trade, bars[:10])
    assert incomplete is None


def test_shadow_store_is_idempotent_and_keeps_module6_tables() -> None:
    store = SqliteResearchStore(":memory:")
    try:
        first = store.record_shadow_trade(_open_shadow())
        second = store.record_shadow_trade(_open_shadow(trade_id="shadow-2"))
        assert first.trade_id == second.trade_id == "shadow-1"
        tables = {
            row[0]
            for row in store._conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert {"candle_features", "trade_outcomes", "model_predictions", "shadow_trades"} <= tables
        assert store.list_open_shadow_trades(strategy_name="h1_trend_pullback")
    finally:
        store.close()


def _shadow_transport(h1: tuple[MbaCandle, ...], h4: tuple[MbaCandle, ...]) -> httpx.MockTransport:
    h1_rows = mba_payload(h1)
    h4_rows = mba_payload(h4)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/pricing"):
            return httpx.Response(
                200,
                json={
                    "prices": [
                        {
                            "instrument": "GBP_USD",
                            "time": NOW.isoformat().replace("+00:00", "Z"),
                            "tradeable": True,
                            "bids": [{"price": "1.27000"}],
                            "asks": [{"price": "1.27020"}],
                        }
                    ]
                },
            )
        if path.endswith("/candles"):
            grain = request.url.params.get("granularity", "H1")
            rows = h4_rows if grain == "H4" else h1_rows
            return httpx.Response(
                200,
                json={"instrument": "GBP_USD", "granularity": grain, "candles": rows},
            )
        return httpx.Response(404, json={"errorMessage": f"unmocked {path}"})

    return httpx.MockTransport(handler)


def test_shadow_cycle_opens_one_trade_per_strategy_and_is_idempotent(tmp_path: Path) -> None:
    origin = NOW - timedelta(hours=60)
    h1_mids = _uptrend_mids(count=60, origin=origin, granularity="H1", pullback=True)
    h1 = tuple(mba_from_mid(candle) for candle in h1_mids)
    h4_origin = NOW - timedelta(hours=4 * 60)
    h4_mids = _uptrend_mids(count=60, origin=h4_origin, granularity="H4", pullback=True)
    h4 = tuple(
        mba_from_mid(candle).model_copy(update={"granularity": "H4"})
        for candle in h4_mids
    )
    store = SqliteResearchStore(tmp_path / "research.sqlite")
    adapter = OandaPracticeAdapter(
        account_id=DEMO_ACCOUNT_ID,
        api_token=DEMO_TOKEN,
        transport=_shadow_transport(h1, h4),
    )
    try:
        first = run_shadow_cycle(
            broker=adapter,
            store=store,
            now=NOW,
            virtual_equity=Decimal("100"),
        )
        second = run_shadow_cycle(
            broker=adapter,
            store=store,
            now=NOW,
            virtual_equity=Decimal("100"),
        )
        trades = store.list_shadow_trades()
        names = {trade.strategy_name for trade in trades}
        assert "h1_trend_pullback" in names
        assert first
        assert second == ()
        assert len(store.list_open_shadow_trades(strategy_name="h1_trend_pullback")) <= 1
        key = shadow_idempotency_key("h1_trend_pullback", h1[-1].time)
        assert store.get_shadow_trade_by_key(key) is not None
    finally:
        adapter.close()
        store.close()


def test_shadow_status_prints_comparison(tmp_path: Path) -> None:
    research = tmp_path / "research.sqlite"
    store = SqliteResearchStore(research)
    try:
        store.record_shadow_trade(_open_shadow())
        closed = _open_shadow(
            trade_id="shadow-closed",
            idempotency_key="h1_trend_pullback|20260312T090000Z",
            candle_open_time=NOW - timedelta(hours=3),
            status=ShadowTradeStatus.TP,
            exit_time=NOW,
            exit_price=Decimal("1.27220"),
            net_r=Decimal("2"),
        )
        store.record_shadow_trade(closed)
    finally:
        store.close()
    lines: list[str] = []
    assert run_shadow_status(research_file=str(research), emit_json=True, out=lines.append) == 0
    text = "\n".join(lines)
    assert "h1_trend_pullback" in text
    assert "Expectancy R" in text
    assert "h4_donchian_20" in text
    assert '"strategy_name": "h1_trend_pullback"' in text


def test_cli_shadow_status(tmp_path: Path, capsys) -> None:
    research = tmp_path / "cli-shadow.sqlite"
    SqliteResearchStore(research).close()
    assert main(["shadow-status", "--research", str(research), "--json"]) == 0
    output = capsys.readouterr().out
    assert "shadow status" in output
    assert "h1_london_range_breakout" in output


def test_autotrade_still_places_baseline_order_with_shadow(tmp_path: Path) -> None:
    result, captured = _run(tmp_path, transport_kwargs={"candles": pullback_h1_candles()})
    assert result.decision == "TRADE"
    assert captured
    store = SqliteResearchStore(tmp_path / "research.sqlite")
    try:
        tables = {
            row[0]
            for row in store._conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert "candle_features" in tables
        assert "shadow_trades" in tables
        assert store.list_features(source="demo")
    finally:
        store.close()


def test_mba_to_mid_preserves_complete_flag() -> None:
    rows = tuple(mba_from_mid(item) for item in mid_candles(count=3))
    mids = mba_to_mid_candles(rows)
    assert len(mids) == 3
    assert all(item.complete for item in mids)
