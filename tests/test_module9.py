"""Module 9: shadow fills use the live decision-time quote, not the stale close."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from market_intel.adapters.oanda import OandaPracticeAdapter
from market_intel.cli import main
from market_intel.leverage.report import collect_closed_sim_trades, run_leverage_report
from market_intel.ml.labeler import label_demo_setup, label_setup
from market_intel.ml.models import CandleFeature, FeatureSource, OutcomeStatus
from market_intel.ml.sqlite import SqliteResearchStore
from market_intel.models import MbaCandle, Quote, Side
from market_intel.offline import DEMO_ACCOUNT_ID, DEMO_TOKEN
from market_intel.shadow.engine import reconcile_shadow_trade, run_shadow_cycle
from market_intel.shadow.invariants import (
    count_stored_shadow_violations,
    shadow_invariant_violations,
)
from market_intel.shadow.models import SHADOW_STRATEGY_VERSION, ShadowTrade, ShadowTradeStatus
from market_intel.shadow.status import collect_shadow_status, run_shadow_status

NOW = datetime(2026, 12, 31, 8, 5, 32, tzinfo=timezone.utc)
CANDLE_OPEN = datetime(2026, 12, 31, 7, 0, tzinfo=timezone.utc)
LIVE_BID = Decimal("1.26661")
LIVE_ASK = Decimal("1.26669")
STALE_BID_CLOSE = Decimal("1.26790")
STALE_ASK_CLOSE = Decimal("1.26793")
PIP = Decimal("0.0001")


def _mba(
    *,
    time: datetime,
    mid_close: Decimal,
    bid_close: Decimal | None = None,
    ask_close: Decimal | None = None,
    bid_low: Decimal | None = None,
    bid_high: Decimal | None = None,
    ask_low: Decimal | None = None,
    ask_high: Decimal | None = None,
    granularity: str = "H1",
    complete: bool = True,
) -> MbaCandle:
    half = Decimal("0.000015")
    bid_c = bid_close if bid_close is not None else mid_close - half
    ask_c = ask_close if ask_close is not None else mid_close + half
    return MbaCandle(
        instrument="GBP_USD",
        granularity=granularity,
        time=time,
        volume=1000,
        complete=complete,
        mid_open=mid_close - Decimal("0.00020"),
        mid_high=mid_close + Decimal("0.00015"),
        mid_low=mid_close - Decimal("0.00030"),
        mid_close=mid_close,
        bid_open=bid_c - Decimal("0.00020"),
        bid_high=bid_high if bid_high is not None else bid_c + Decimal("0.00015"),
        bid_low=bid_low if bid_low is not None else bid_c - Decimal("0.00030"),
        bid_close=bid_c,
        ask_open=ask_c - Decimal("0.00020"),
        ask_high=ask_high if ask_high is not None else ask_c + Decimal("0.00015"),
        ask_low=ask_low if ask_low is not None else ask_c - Decimal("0.00030"),
        ask_close=ask_c,
    )


def _uptrend_h1(*, last_bid_close: Decimal, last_ask_close: Decimal) -> tuple[MbaCandle, ...]:
    rows: list[MbaCandle] = []
    origin = CANDLE_OPEN - timedelta(hours=59)
    for index in range(60):
        close_px = Decimal("1.25000") + (Decimal(index) * Decimal("0.00030"))
        stamp = origin + timedelta(hours=index)
        rows.append(_mba(time=stamp, mid_close=close_px))
    last = rows[-1]
    rows[-1] = last.model_copy(
        update={
            "time": CANDLE_OPEN,
            "mid_low": Decimal("1.26600"),
            "bid_low": Decimal("1.26598"),
            "ask_low": Decimal("1.26602"),
            "bid_close": last_bid_close,
            "ask_close": last_ask_close,
            "mid_close": (last_bid_close + last_ask_close) / Decimal("2"),
        }
    )
    return tuple(rows)


def _downtrend_h1(*, last_bid_close: Decimal, last_ask_close: Decimal) -> tuple[MbaCandle, ...]:
    rows: list[MbaCandle] = []
    origin = CANDLE_OPEN - timedelta(hours=59)
    for index in range(60):
        close_px = Decimal("1.28500") - (Decimal(index) * Decimal("0.00030"))
        stamp = origin + timedelta(hours=index)
        rows.append(_mba(time=stamp, mid_close=close_px))
    last = rows[-1]
    rows[-1] = last.model_copy(
        update={
            "time": CANDLE_OPEN,
            "mid_high": Decimal("1.26940"),
            "bid_high": Decimal("1.26938"),
            "ask_high": Decimal("1.26942"),
            "bid_close": last_bid_close,
            "ask_close": last_ask_close,
            "mid_close": (last_bid_close + last_ask_close) / Decimal("2"),
        }
    )
    return tuple(rows)


def _h4_series() -> tuple[MbaCandle, ...]:
    origin = datetime(2026, 12, 21, 8, 0, tzinfo=timezone.utc)
    rows = []
    for index in range(60):
        close_px = Decimal("1.25000") + (Decimal(index) * Decimal("0.00020"))
        rows.append(
            _mba(
                time=origin + timedelta(hours=4 * index),
                mid_close=close_px,
                granularity="H4",
            )
        )
    return tuple(rows)


def _payload(rows: tuple[MbaCandle, ...]) -> list[dict]:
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


def _transport(
    h1: tuple[MbaCandle, ...],
    h4: tuple[MbaCandle, ...],
    *,
    bid: str = "1.26661",
    ask: str = "1.26669",
) -> httpx.MockTransport:
    h1_rows = _payload(h1)
    h4_rows = _payload(h4)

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
                            "bids": [{"price": bid}],
                            "asks": [{"price": ask}],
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


def _shadow(**overrides) -> ShadowTrade:
    payload = dict(
        trade_id="shadow-live-1",
        idempotency_key="h1_trend_pullback|20261231T070000Z",
        strategy_name="h1_trend_pullback",
        strategy_version=SHADOW_STRATEGY_VERSION,
        instrument="GBP_USD",
        timeframe="H1",
        candle_open_time=CANDLE_OPEN,
        decision_time=NOW,
        side=Side.SELL,
        status=ShadowTradeStatus.OPEN,
        entry_time=NOW,
        entry_price=LIVE_BID,
        entry_bid=LIVE_BID,
        entry_ask=LIVE_ASK,
        stop_price=Decimal("1.26761"),
        target_price=Decimal("1.26461"),
        stop_pips=Decimal("10"),
        spread_pips=Decimal("0.8"),
        spread_cost_r=Decimal("0.0800"),
        virtual_equity=Decimal("100"),
        risk_fraction=Decimal("0.01"),
        units=500,
    )
    payload.update(overrides)
    return ShadowTrade(**payload)


def _feature(**overrides) -> CandleFeature:
    payload = dict(
        feature_id="demo-feat-1",
        idempotency_key="demo-feat-key-1",
        instrument="GBP_USD",
        timeframe="H1",
        candle_open_time=CANDLE_OPEN,
        decision_time=NOW,
        strategy_name="candle-baseline",
        strategy_version="1.0.0",
        feature_version="v1",
        side=Side.SELL,
        source=FeatureSource.DEMO,
        features={"direction": -1},
        entry_bid=LIVE_BID,
        entry_ask=LIVE_ASK,
        stop_price=Decimal("1.26761"),
        target_price=Decimal("1.26461"),
        stop_pips=Decimal("10"),
    )
    payload.update(overrides)
    return CandleFeature(**payload)


def test_shadow_cycle_fills_at_live_quote_not_stale_candle_close(tmp_path: Path) -> None:
    h1 = _uptrend_h1(last_bid_close=STALE_BID_CLOSE, last_ask_close=STALE_ASK_CLOSE)
    store = SqliteResearchStore(tmp_path / "research.sqlite")
    adapter = OandaPracticeAdapter(
        account_id=DEMO_ACCOUNT_ID,
        api_token=DEMO_TOKEN,
        transport=_transport(h1, _h4_series()),
    )
    try:
        opened = run_shadow_cycle(
            broker=adapter,
            store=store,
            now=NOW,
            virtual_equity=Decimal("100"),
        )
        assert opened
        sells = [trade for trade in opened if trade.side is Side.SELL]
        buys = [trade for trade in opened if trade.side is Side.BUY]
        live_spread = (LIVE_ASK - LIVE_BID) / PIP
        stale_spread = (STALE_ASK_CLOSE - STALE_BID_CLOSE) / PIP
        assert live_spread != stale_spread
        for trade in opened:
            assert trade.strategy_version == "1.1.0"
            assert trade.entry_time == NOW
            assert trade.decision_time == NOW
            assert trade.entry_bid == LIVE_BID
            assert trade.entry_ask == LIVE_ASK
            assert trade.spread_pips == live_spread
            assert trade.entry_price != STALE_BID_CLOSE
            assert trade.entry_price != STALE_ASK_CLOSE
        for trade in sells:
            assert trade.entry_price == LIVE_BID
        for trade in buys:
            assert trade.entry_price == LIVE_ASK
    finally:
        adapter.close()
        store.close()


def test_shadow_sell_fills_at_live_bid_not_stale_close(tmp_path: Path) -> None:
    h1 = _downtrend_h1(last_bid_close=STALE_BID_CLOSE, last_ask_close=STALE_ASK_CLOSE)
    store = SqliteResearchStore(tmp_path / "research.sqlite")
    adapter = OandaPracticeAdapter(
        account_id=DEMO_ACCOUNT_ID,
        api_token=DEMO_TOKEN,
        transport=_transport(h1, _h4_series()),
    )
    try:
        opened = run_shadow_cycle(
            broker=adapter,
            store=store,
            now=NOW,
            virtual_equity=Decimal("100"),
        )
        sells = [trade for trade in opened if trade.side is Side.SELL]
        assert sells
        for trade in sells:
            assert trade.entry_price == LIVE_BID
            assert trade.entry_price != STALE_BID_CLOSE
            assert trade.entry_time == NOW
            assert trade.spread_pips == (LIVE_ASK - LIVE_BID) / PIP
    finally:
        adapter.close()
        store.close()


def test_partial_entry_bar_cannot_stop_the_trade_out() -> None:
    trade = _shadow()
    partial = _mba(
        time=datetime(2026, 12, 31, 8, 0, tzinfo=timezone.utc),
        mid_close=Decimal("1.26670"),
        ask_high=Decimal("1.26800"),
        bid_low=Decimal("1.26600"),
    )
    later = _mba(
        time=datetime(2026, 12, 31, 9, 0, tzinfo=timezone.utc),
        mid_close=Decimal("1.26650"),
        ask_high=Decimal("1.26680"),
        bid_low=Decimal("1.26620"),
    )
    ignored = reconcile_shadow_trade(trade, (partial, later))
    assert ignored is None
    stopped = reconcile_shadow_trade(
        trade,
        (
            partial,
            later.model_copy(update={"ask_high": Decimal("1.26800")}),
        ),
    )
    assert stopped is not None
    assert stopped.status is ShadowTradeStatus.SL


def test_store_refuses_current_rows_that_fill_before_decision() -> None:
    store = SqliteResearchStore(":memory:")
    try:
        with pytest.raises(ValueError, match="invariants"):
            store.record_shadow_trade(
                _shadow(
                    entry_time=datetime(2026, 12, 31, 8, 0, tzinfo=timezone.utc),
                )
            )
        stored = store.record_shadow_trade(
            _shadow(
                strategy_version="1.0.0",
                entry_time=datetime(2026, 12, 31, 8, 0, tzinfo=timezone.utc),
                entry_price=STALE_BID_CLOSE,
                entry_bid=STALE_BID_CLOSE,
                entry_ask=STALE_ASK_CLOSE,
                spread_pips=Decimal("0.3"),
            )
        )
        assert stored.strategy_version == "1.0.0"
        assert count_stored_shadow_violations(store) == 1
    finally:
        store.close()


def test_invariant_flags_spread_mismatch_against_demo_live_quote() -> None:
    trade = _shadow(
        strategy_version="1.0.0",
        spread_pips=Decimal("0.3"),
        entry_bid=STALE_BID_CLOSE,
        entry_ask=STALE_ASK_CLOSE,
        entry_price=STALE_BID_CLOSE,
        entry_time=datetime(2026, 12, 31, 8, 0, tzinfo=timezone.utc),
    )
    quote = Quote(instrument="GBP_USD", bid=LIVE_BID, ask=LIVE_ASK, time=NOW)
    reasons = shadow_invariant_violations(trade, live_quote=quote)
    assert any("decision_time" in reason for reason in reasons)
    assert any("live quote" in reason for reason in reasons)


def test_shadow_status_excludes_legacy_and_reports_violations(tmp_path: Path) -> None:
    research = tmp_path / "research.sqlite"
    store = SqliteResearchStore(research)
    try:
        store.record_shadow_trade(
            _shadow(
                trade_id="legacy-1",
                idempotency_key="legacy-1",
                strategy_version="1.0.0",
                status=ShadowTradeStatus.TP,
                entry_time=datetime(2026, 12, 31, 8, 0, tzinfo=timezone.utc),
                entry_price=STALE_BID_CLOSE,
                entry_bid=STALE_BID_CLOSE,
                entry_ask=STALE_ASK_CLOSE,
                spread_pips=Decimal("0.3"),
                exit_time=NOW + timedelta(hours=3),
                exit_price=Decimal("1.26461"),
                net_r=Decimal("2"),
            )
        )
        store.record_shadow_trade(
            _shadow(
                trade_id="live-1",
                idempotency_key="live-1",
                candle_open_time=CANDLE_OPEN - timedelta(hours=1),
                status=ShadowTradeStatus.SL,
                exit_time=NOW + timedelta(hours=4),
                exit_price=Decimal("1.26761"),
                net_r=Decimal("-1"),
            )
        )
        store.record_feature(_feature())
        default = collect_shadow_status(store, research_path=str(research))
        legacy = collect_shadow_status(store, research_path=str(research), include_legacy=True)
        pullback = next(row for row in default.strategies if row.strategy_name == "h1_trend_pullback")
        pullback_legacy = next(
            row for row in legacy.strategies if row.strategy_name == "h1_trend_pullback"
        )
        assert default.excluded_legacy_count == 1
        assert default.invariant_violations == 1
        assert pullback.closed_count == 1
        assert pullback.total_r == Decimal("-1")
        assert pullback_legacy.closed_count == 2
    finally:
        store.close()
    lines: list[str] = []
    assert run_shadow_status(research_file=str(research), out=lines.append) == 0
    text = "\n".join(lines)
    assert "Invariant violations : 1" in text
    assert "legacy 1.0.0 rows excluded" in text
    assert main(["shadow-status", "--research", str(research), "--include-legacy"]) == 0


def test_leverage_report_excludes_legacy_shadow_by_default(tmp_path: Path) -> None:
    path = tmp_path / "research.sqlite"
    store = SqliteResearchStore(str(path))
    try:
        store.record_shadow_trade(
            _shadow(
                trade_id="legacy-closed",
                idempotency_key="legacy-closed",
                strategy_version="1.0.0",
                status=ShadowTradeStatus.TP,
                entry_time=NOW,
                decision_time=NOW,
                exit_time=NOW + timedelta(hours=2),
                exit_price=Decimal("1.26461"),
                net_r=Decimal("2"),
            )
        )
        default_rows = collect_closed_sim_trades(store, now=NOW + timedelta(hours=3))
        legacy_rows = collect_closed_sim_trades(
            store,
            now=NOW + timedelta(hours=3),
            include_legacy=True,
        )
        assert default_rows == ()
        assert len(legacy_rows) == 1
    finally:
        store.close()
    lines: list[str] = []
    assert run_leverage_report(research_file=str(path), now=NOW + timedelta(hours=3), out=lines.append) == 0
    text = "\n".join(lines)
    assert "No closed shadow or labeled backfill trades" in text
    included: list[str] = []
    assert (
        run_leverage_report(
            research_file=str(path),
            now=NOW + timedelta(hours=3),
            include_legacy=True,
            out=included.append,
        )
        == 0
    )
    assert "h1_trend_pullback" in "\n".join(included)


def test_demo_labels_use_stored_live_fill_and_skip_partial_bar() -> None:
    feature = _feature()
    stale_next = _mba(
        time=datetime(2026, 12, 31, 8, 0, tzinfo=timezone.utc),
        mid_close=Decimal("1.26790"),
        bid_close=STALE_BID_CLOSE,
        ask_close=STALE_ASK_CLOSE,
        ask_high=Decimal("1.26810"),
        bid_low=Decimal("1.26750"),
    )
    later = _mba(
        time=datetime(2026, 12, 31, 9, 0, tzinfo=timezone.utc),
        mid_close=Decimal("1.26640"),
        bid_low=Decimal("1.26620"),
        ask_high=Decimal("1.26680"),
        ask_low=Decimal("1.26450"),
        bid_high=Decimal("1.26670"),
    )
    demo = label_demo_setup(feature=feature, future_candles=(stale_next, later))
    assert demo is not None
    assert demo.status is OutcomeStatus.TP
    backtest = label_setup(
        feature_id="backtest-1",
        side=Side.SELL,
        instrument="GBP_USD",
        stop_pips=Decimal("10"),
        future_candles=(stale_next, later),
    )
    assert backtest is not None
    # Backtest still fills at the next bar open, which is the historical convention.
    assert backtest.feature_id == "backtest-1"


def test_autotrade_demo_features_store_live_quote_not_candle_close(tmp_path: Path) -> None:
    from market_intel.autotrade import run_autotrade_cycle
    from market_intel.intel.calendar_port import StaticCalendar
    from market_intel.offline import oanda_practice_mock_transport

    origin = NOW - timedelta(hours=61)
    candles: list[dict] = []
    for index in range(60):
        close_px = Decimal("1.25000") + (Decimal(index) * Decimal("0.00030"))
        open_px = close_px - Decimal("0.00020")
        stamp = origin + timedelta(hours=index)
        candles.append(
            {
                "complete": True,
                "volume": 1000 + index,
                "time": stamp.isoformat().replace("+00:00", "Z"),
                "mid": {
                    "o": f"{open_px:.5f}",
                    "h": f"{close_px + Decimal('0.00015'):.5f}",
                    "l": f"{open_px - Decimal('0.00010'):.5f}",
                    "c": f"{close_px:.5f}",
                },
            }
        )
    candles[-1]["mid"]["l"] = "1.26600"
    candles[-1]["mid"]["c"] = "1.26790"
    candles.append(
        {
            "complete": False,
            "volume": 12,
            "time": (origin + timedelta(hours=60)).isoformat().replace("+00:00", "Z"),
            "mid": {
                "o": "1.26790",
                "h": "1.26810",
                "l": "1.26770",
                "c": "1.26795",
            },
        }
    )
    result = run_autotrade_cycle(
        journal_file=str(tmp_path / "journal.sqlite"),
        research_file=str(tmp_path / "research.sqlite"),
        api_token=DEMO_TOKEN,
        account_id=DEMO_ACCOUNT_ID,
        transport=oanda_practice_mock_transport(
            bid="1.26661",
            ask="1.26669",
            candles=candles,
        ),
        calendar=StaticCalendar(()),
        now=NOW,
        enabled=True,
        kill_switch_path=tmp_path / "STOP",
        out=lambda _line: None,
    )
    assert result.ok is True
    store = SqliteResearchStore(tmp_path / "research.sqlite")
    try:
        features = store.list_features(source="demo")
        if features:
            assert features[0].entry_bid == LIVE_BID
            assert features[0].entry_ask == LIVE_ASK
            assert features[0].decision_time == NOW
        shadows = store.list_shadow_trades()
        for trade in shadows:
            if trade.strategy_version == "1.1.0":
                assert trade.entry_bid == LIVE_BID
                assert trade.entry_ask == LIVE_ASK
                assert trade.entry_time == NOW
    finally:
        store.close()
