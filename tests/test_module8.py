"""Module 8: practice-only lab overrides, news tags, and leverage replay."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from market_intel.autotrade import (
    resolve_daily_loss_limit,
    resolve_max_trades_per_day,
    resolve_news_blackout_minutes,
    resolve_practice_spread_cap,
    resolve_weekly_loss_limit,
    run_autotrade_cycle,
)
from market_intel.cli import main
from market_intel.exceptions import LiveTradingDisabledError
from market_intel.intel.calendar import news_proximity
from market_intel.intel.calendar_port import StaticCalendar
from market_intel.journal.models import JournalTrade, TradeStatus
from market_intel.journal.sqlite import SqliteTradeJournal
from market_intel.leverage.engine import simulate_tier, size_levered_units
from market_intel.leverage.models import ClosedSimTrade
from market_intel.leverage.report import run_leverage_report
from market_intel.ml.models import CandleFeature, FeatureSource, OutcomeStatus, TradeOutcome
from market_intel.ml.sqlite import SqliteResearchStore
from market_intel.models import CalendarEvent, EventKind, Impact, Side
from market_intel.offline import DEMO_ACCOUNT_ID, DEMO_NOW, DEMO_TOKEN, oanda_practice_mock_transport
from market_intel.risk.guardrails import TradeProposal, enforce_safety_overlay
from market_intel.shadow.models import ShadowTrade, ShadowTradeStatus
from market_intel.shadow.status import collect_shadow_status

NOW = DEMO_NOW
BID = "1.27000"
ASK = "1.27020"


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


def _seed_closed(journal_file: str, *, pnl: Decimal, exit_at: datetime, key: str) -> None:
    journal = SqliteTradeJournal(journal_file)
    try:
        journal.record_trade_entry(
            JournalTrade(
                trade_id=str(uuid.uuid4()),
                run_id="seed",
                decision_id=None,
                idempotency_key=key,
                instrument="GBP_USD",
                side=Side.BUY,
                units=500,
                entry_price=Decimal("1.27020"),
                entry_at=exit_at - timedelta(hours=2),
                stop_pips=Decimal("25"),
                risk_amount=Decimal("1.00"),
                status=TradeStatus.OPEN,
            )
        )
        journal.close_trade(
            idempotency_key=key,
            exit_price=Decimal("1.26800"),
            exit_at=exit_at,
            pnl=pnl,
            r_multiple=pnl,
        )
    finally:
        journal.close()


def _cpi(*, minutes: int) -> CalendarEvent:
    return CalendarEvent(
        name="US CPI YoY",
        kind=EventKind.CPI,
        impact=Impact.HIGH,
        currencies=("USD",),
        scheduled_at=NOW + timedelta(minutes=minutes),
    )


def _feature(**overrides) -> CandleFeature:
    payload = dict(
        feature_id="feat-1",
        idempotency_key="feat-key-1",
        instrument="GBP_USD",
        timeframe="H1",
        candle_open_time=NOW - timedelta(hours=1),
        decision_time=NOW,
        strategy_name="candle-baseline",
        strategy_version="1.0.0",
        feature_version="v1",
        side=Side.BUY,
        source=FeatureSource.BACKTEST,
        features={"spread_pips": "2.0"},
        entry_bid=Decimal("1.27000"),
        entry_ask=Decimal("1.27020"),
        stop_price=Decimal("1.26770"),
        target_price=Decimal("1.27520"),
        stop_pips=Decimal("25"),
    )
    payload.update(overrides)
    return CandleFeature(**payload)


def _shadow(**overrides) -> ShadowTrade:
    payload = dict(
        trade_id="shadow-1",
        idempotency_key="h1_trend_pullback|20261230T120000Z",
        strategy_name="h1_trend_pullback",
        strategy_version="1.0.0",
        instrument="GBP_USD",
        timeframe="H1",
        candle_open_time=NOW - timedelta(hours=1),
        decision_time=NOW,
        side=Side.BUY,
        status=ShadowTradeStatus.TP,
        entry_time=NOW,
        entry_price=Decimal("1.27020"),
        entry_bid=Decimal("1.27000"),
        entry_ask=Decimal("1.27020"),
        stop_price=Decimal("1.26770"),
        target_price=Decimal("1.27520"),
        stop_pips=Decimal("25"),
        spread_pips=Decimal("2.0"),
        spread_cost_r=Decimal("0.08"),
        virtual_equity=Decimal("100"),
        risk_fraction=Decimal("0.01"),
        units=500,
        exit_time=NOW + timedelta(hours=3),
        exit_price=Decimal("1.27520"),
        net_r=Decimal("2"),
    )
    payload.update(overrides)
    return ShadowTrade(**payload)


def test_defaults_stay_strict_when_env_unset(monkeypatch) -> None:
    for name in (
        "AUTOTRADE_DAILY_LOSS_LIMIT_FRACTION",
        "AUTOTRADE_MAX_TRADES_PER_DAY",
        "AUTOTRADE_NEWS_BLACKOUT_MINUTES",
        "MARKET_INTEL_MAX_SPREAD_PIPS",
        "AUTOTRADE_WEEKLY_LOSS_LIMIT_FRACTION",
    ):
        monkeypatch.delenv(name, raising=False)
    assert resolve_daily_loss_limit() == Decimal("0.03")
    assert resolve_max_trades_per_day() == 3
    assert resolve_news_blackout_minutes() == 30
    assert resolve_practice_spread_cap() == Decimal("3.0")
    assert resolve_weekly_loss_limit() == Decimal("0.05")


@pytest.mark.parametrize("raw", ["0", "disabled", "none"])
def test_practice_overrides_can_disable(monkeypatch, raw: str) -> None:
    monkeypatch.setenv("AUTOTRADE_DAILY_LOSS_LIMIT_FRACTION", raw)
    monkeypatch.setenv("AUTOTRADE_MAX_TRADES_PER_DAY", raw)
    monkeypatch.setenv("AUTOTRADE_NEWS_BLACKOUT_MINUTES", raw)
    monkeypatch.setenv("MARKET_INTEL_MAX_SPREAD_PIPS", raw)
    assert resolve_daily_loss_limit() is None
    assert resolve_max_trades_per_day() is None
    assert resolve_news_blackout_minutes() is None
    assert resolve_practice_spread_cap() is None


def test_overrides_reject_live_host() -> None:
    live = "https://api-fxtrade.oanda.com"
    with pytest.raises(LiveTradingDisabledError):
        resolve_daily_loss_limit("disabled", base_url=live)
    with pytest.raises(LiveTradingDisabledError):
        resolve_max_trades_per_day("disabled", base_url=live)
    with pytest.raises(LiveTradingDisabledError):
        resolve_news_blackout_minutes("disabled", base_url=live)
    with pytest.raises(LiveTradingDisabledError):
        resolve_practice_spread_cap("disabled", base_url=live)


def test_default_daily_stop_still_blocks(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("AUTOTRADE_DAILY_LOSS_LIMIT_FRACTION", raising=False)
    journal = str(tmp_path / "journal.sqlite")
    _seed_closed(journal, pnl=Decimal("-3.00"), exit_at=NOW, key="day-loss")
    result, captured = _run(tmp_path, journal_file=journal)
    assert result.decision == "BLOCKED"
    assert "Daily loss stop" in result.reason
    assert captured == []


def test_disabled_daily_stop_allows_practice_entry(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AUTOTRADE_DAILY_LOSS_LIMIT_FRACTION", "disabled")
    journal = str(tmp_path / "journal.sqlite")
    _seed_closed(journal, pnl=Decimal("-3.00"), exit_at=NOW, key="day-loss")
    result, captured = _run(tmp_path, journal_file=journal)
    assert result.decision == "TRADE", result.reason
    assert captured


def _seed_open_entry(journal_file: str, *, entry_at: datetime, key: str) -> None:
    journal = SqliteTradeJournal(journal_file)
    try:
        journal.record_trade_entry(
            JournalTrade(
                trade_id=str(uuid.uuid4()),
                run_id="seed",
                decision_id=None,
                idempotency_key=key,
                instrument="GBP_USD",
                side=Side.BUY,
                units=500,
                entry_price=Decimal("1.27020"),
                entry_at=entry_at,
                stop_pips=Decimal("25"),
                risk_amount=Decimal("1.00"),
                status=TradeStatus.OPEN,
            )
        )
        journal.close_trade(
            idempotency_key=key,
            exit_price=Decimal("1.27100"),
            exit_at=entry_at + timedelta(minutes=30),
            pnl=Decimal("0.40"),
            r_multiple=Decimal("0.40"),
        )
    finally:
        journal.close()


def test_default_max_trades_still_blocks(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("AUTOTRADE_MAX_TRADES_PER_DAY", raising=False)
    journal = str(tmp_path / "journal.sqlite")
    for index in range(3):
        _seed_open_entry(journal, entry_at=NOW - timedelta(hours=index + 1), key=f"day-{index}")
    result, captured = _run(tmp_path, journal_file=journal)
    assert result.decision == "BLOCKED"
    assert "Daily trade cap" in result.reason
    assert captured == []


def test_disabled_max_trades_allows_practice_entry(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AUTOTRADE_MAX_TRADES_PER_DAY", "disabled")
    journal = str(tmp_path / "journal.sqlite")
    for index in range(3):
        _seed_open_entry(journal, entry_at=NOW - timedelta(hours=index + 1), key=f"day-{index}")
    result, captured = _run(tmp_path, journal_file=journal)
    assert result.decision == "TRADE", result.reason
    assert captured


def test_default_spread_still_blocks(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("MARKET_INTEL_MAX_SPREAD_PIPS", raising=False)
    result, captured = _run(tmp_path, transport_kwargs={"bid": "1.27000", "ask": "1.27132"})
    assert result.decision == "BLOCKED"
    assert "spread" in result.reason.lower()
    assert captured == []


def test_disabled_spread_still_logs_real_spread(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MARKET_INTEL_MAX_SPREAD_PIPS", "disabled")
    result, captured = _run(tmp_path, transport_kwargs={"bid": "1.27000", "ask": "1.27132"})
    assert result.decision == "TRADE", result.reason
    assert captured
    store = SqliteResearchStore(str(tmp_path / "research.sqlite"))
    try:
        features = store.list_features(source="demo")
        shadows = store.list_shadow_trades()
        assert features
        assert Decimal(str(features[0].features["spread_stop_ratio"])) > 0
        assert shadows
        assert any(trade.spread_pips > Decimal("3") for trade in shadows)
    finally:
        store.close()


def test_default_news_blackout_still_fail_closed(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("AUTOTRADE_NEWS_BLACKOUT_MINUTES", raising=False)
    result, captured = _run(
        tmp_path,
        calendar=StaticCalendar(fail_closed=True, reason="Calendar feed unavailable; fail closed to HOLD."),
    )
    assert result.decision == "BLOCKED"
    assert "fail closed" in result.reason.lower() or "unavailable" in result.reason.lower()
    assert captured == []


def test_disabled_news_blackout_does_not_fail_closed(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AUTOTRADE_NEWS_BLACKOUT_MINUTES", "disabled")
    result, captured = _run(
        tmp_path,
        calendar=StaticCalendar(fail_closed=True, reason="Calendar feed unavailable; fail closed to HOLD."),
    )
    assert result.decision == "TRADE", result.reason
    assert captured


def test_disabled_news_blackout_allows_trade_inside_thirty_minutes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AUTOTRADE_NEWS_BLACKOUT_MINUTES", "disabled")
    result, captured = _run(tmp_path, calendar=StaticCalendar((_cpi(minutes=10),)))
    assert result.decision == "TRADE", result.reason
    assert captured
    store = SqliteResearchStore(str(tmp_path / "research.sqlite"))
    try:
        features = store.list_features(source="demo")
        assert features
        assert features[0].in_news_blackout_30m is True
        assert features[0].in_news_blackout_15m is True
        assert features[0].minutes_to_nearest_news == Decimal("10.00")
    finally:
        store.close()


def test_default_news_blackout_still_blocks_cpi(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("AUTOTRADE_NEWS_BLACKOUT_MINUTES", raising=False)
    result, captured = _run(tmp_path, calendar=StaticCalendar((_cpi(minutes=10),)))
    assert result.decision == "BLOCKED"
    assert "blackout" in result.reason.lower()
    assert captured == []


def test_overlay_default_blackout_message_unchanged() -> None:
    decision = enforce_safety_overlay(
        TradeProposal(
            instrument="GBP_USD",
            action=Side.BUY,
            stop_pips=Decimal("25"),
        ),
        equity=Decimal("100"),
        week_start_equity=Decimal("100"),
        now=NOW,
        events=(_cpi(minutes=10),),
        pip_value_per_1000_units=Decimal("0.08"),
    )
    assert decision.allowed is False
    assert any("±30-minute" in reason for reason in decision.reasons)


def test_news_proximity_tags_fifteen_and_thirty() -> None:
    near = news_proximity((_cpi(minutes=10),), "GBP_USD", NOW)
    mid = news_proximity((_cpi(minutes=20),), "GBP_USD", NOW)
    far = news_proximity((_cpi(minutes=90),), "GBP_USD", NOW)
    assert near.in_news_blackout_15m is True and near.in_news_blackout_30m is True
    assert mid.in_news_blackout_15m is False and mid.in_news_blackout_30m is True
    assert far.in_news_blackout_15m is False and far.in_news_blackout_30m is False
    assert far.minutes_to_nearest_news == Decimal("90.00")


def test_research_schema_migrates_existing_rows(tmp_path: Path) -> None:
    path = tmp_path / "legacy.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE candle_features (
            feature_id TEXT PRIMARY KEY,
            idempotency_key TEXT NOT NULL UNIQUE,
            instrument TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            candle_open_time TEXT NOT NULL,
            decision_time TEXT NOT NULL,
            strategy_name TEXT NOT NULL,
            strategy_version TEXT NOT NULL,
            feature_version TEXT NOT NULL,
            side TEXT NOT NULL,
            source TEXT NOT NULL,
            features_json TEXT NOT NULL,
            entry_bid TEXT NOT NULL,
            entry_ask TEXT NOT NULL,
            stop_price TEXT NOT NULL,
            target_price TEXT NOT NULL,
            stop_pips TEXT NOT NULL,
            decision_id TEXT,
            trade_id TEXT,
            paper INTEGER NOT NULL DEFAULT 1
        );
        CREATE TABLE shadow_trades (
            trade_id TEXT PRIMARY KEY,
            idempotency_key TEXT NOT NULL UNIQUE,
            strategy_name TEXT NOT NULL,
            strategy_version TEXT NOT NULL,
            instrument TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            candle_open_time TEXT NOT NULL,
            decision_time TEXT NOT NULL,
            side TEXT NOT NULL,
            status TEXT NOT NULL,
            entry_time TEXT NOT NULL,
            entry_price TEXT NOT NULL,
            entry_bid TEXT NOT NULL,
            entry_ask TEXT NOT NULL,
            stop_price TEXT NOT NULL,
            target_price TEXT NOT NULL,
            stop_pips TEXT NOT NULL,
            spread_pips TEXT NOT NULL,
            spread_cost_r TEXT NOT NULL,
            virtual_equity TEXT NOT NULL,
            risk_fraction TEXT NOT NULL,
            units INTEGER NOT NULL,
            exit_time TEXT,
            exit_price TEXT,
            net_r TEXT,
            paper INTEGER NOT NULL DEFAULT 1
        );
        """
    )
    stamp = NOW.isoformat()
    conn.execute(
        """
        INSERT INTO candle_features (
            feature_id, idempotency_key, instrument, timeframe, candle_open_time,
            decision_time, strategy_name, strategy_version, feature_version, side,
            source, features_json, entry_bid, entry_ask, stop_price, target_price,
            stop_pips, paper
        ) VALUES (?, ?, 'GBP_USD', 'H1', ?, ?, 'candle-baseline', '1.0.0', 'v1',
                  'BUY', 'backtest', '{}', '1.27', '1.2702', '1.267', '1.275', '25', 1)
        """,
        ("legacy-feat", "legacy-key", stamp, stamp),
    )
    conn.commit()
    conn.close()

    store = SqliteResearchStore(str(path))
    try:
        loaded = store.get_feature("legacy-feat")
        assert loaded is not None
        assert loaded.idempotency_key == "legacy-key"
        assert loaded.minutes_to_nearest_news is None
        columns = {row[1] for row in store._conn.execute("PRAGMA table_info(candle_features)")}
        assert "minutes_to_nearest_news" in columns
        assert "in_news_blackout_30m" in columns
        assert "in_news_blackout_15m" in columns
        store.record_feature(_feature(feature_id="new-feat", idempotency_key="new-key"))
        assert store.get_feature("new-feat") is not None
        assert store.get_feature("legacy-feat") is not None
    finally:
        store.close()


def test_shadow_status_breaks_down_news_windows(tmp_path: Path) -> None:
    store = SqliteResearchStore(str(tmp_path / "research.sqlite"))
    try:
        store.record_shadow_trade(
            _shadow(
                trade_id="in-30",
                idempotency_key="in-30",
                in_news_blackout_30m=True,
                in_news_blackout_15m=True,
                minutes_to_nearest_news=Decimal("10"),
                net_r=Decimal("-1"),
                status=ShadowTradeStatus.SL,
            )
        )
        store.record_shadow_trade(
            _shadow(
                trade_id="out-30",
                idempotency_key="out-30",
                candle_open_time=NOW - timedelta(hours=5),
                in_news_blackout_30m=False,
                in_news_blackout_15m=False,
                minutes_to_nearest_news=Decimal("90"),
                net_r=Decimal("2"),
            )
        )
        status = collect_shadow_status(store, research_path=str(tmp_path / "research.sqlite"))
        labels = {row.label: row for row in status.news_windows}
        assert labels["inside ±30m"].closed_count == 1
        assert labels["outside ±30m"].closed_count == 1
        assert labels["inside ±15m"].closed_count == 1
        assert labels["outside ±15m"].total_r == Decimal("2")
    finally:
        store.close()


def test_leverage_cap_and_blowup_are_honest() -> None:
    units, notional, leverage, margin = size_levered_units(
        equity=Decimal("100"),
        risk_fraction=Decimal("0.10"),
        stop_pips=Decimal("10"),
        mid_price=Decimal("1.27010"),
    )
    assert notional <= Decimal("3000")
    assert leverage <= Decimal("30")
    assert margin == notional / Decimal("30")

    losers = tuple(
        ClosedSimTrade(
            source="shadow",
            strategy_name="h1_trend_pullback",
            source_trade_id=f"loss-{index}",
            entry_time=NOW + timedelta(hours=index),
            net_r=Decimal("-1"),
            stop_pips=Decimal("10"),
            mid_price=Decimal("1.27010"),
        )
        for index in range(12)
    )
    rows, summary = simulate_tier(losers, tier="10pct", risk_fraction=Decimal("0.10"))
    assert any(row.pnl_gbp < 0 for row in rows)
    assert summary.blown_up is True or summary.final_equity < Decimal("100")
    winners = (
        ClosedSimTrade(
            source="shadow",
            strategy_name="h1_trend_pullback",
            source_trade_id="win-1",
            entry_time=NOW,
            net_r=Decimal("2"),
            stop_pips=Decimal("25"),
            mid_price=Decimal("1.27010"),
        ),
    )
    win_rows, win_summary = simulate_tier(winners, tier="1pct", risk_fraction=Decimal("0.01"))
    assert win_rows[0].pnl_gbp > 0
    assert win_summary.survived is True
    assert win_summary.final_equity > Decimal("100")


def test_leverage_report_persists_and_prints_news(tmp_path: Path, capsys) -> None:
    path = tmp_path / "research.sqlite"
    store = SqliteResearchStore(str(path))
    try:
        feature = store.record_feature(
            _feature(
                minutes_to_nearest_news=Decimal("12"),
                in_news_blackout_30m=True,
                in_news_blackout_15m=True,
            )
        )
        store.record_outcome(
            TradeOutcome(
                feature_id=feature.feature_id,
                label_version="v1",
                status=OutcomeStatus.TP,
                label=1,
                exit_time=NOW + timedelta(hours=4),
                exit_price=Decimal("1.27520"),
                net_r=Decimal("2"),
            )
        )
        store.record_shadow_trade(
            _shadow(
                in_news_blackout_30m=False,
                in_news_blackout_15m=False,
                minutes_to_nearest_news=Decimal("80"),
            )
        )
    finally:
        store.close()

    lines: list[str] = []
    assert run_leverage_report(research_file=str(path), days=30, now=NOW + timedelta(hours=5), out=lines.append) == 0
    text = "\n".join(lines)
    assert "PAPER/PRACTICE ONLY" in text
    assert "30:1" in text
    assert "News windows" in text
    store = SqliteResearchStore(str(path))
    try:
        rows = store.list_leverage_simulations()
        assert rows
        assert {row.tier for row in rows} == {"1pct", "2pct", "5pct", "10pct"}
        assert any(row.pnl_gbp > 0 for row in rows)
    finally:
        store.close()
    assert main(["leverage-report", "--research", str(path), "--json"]) == 0
    captured = capsys.readouterr().out
    assert "summaries" in captured


def test_live_autotrade_url_still_rejected(tmp_path: Path) -> None:
    result, captured = _run(tmp_path, base_url="https://api-fxtrade.oanda.com")
    assert result.ok is False
    assert result.exit_code == 1
    assert captured == []
