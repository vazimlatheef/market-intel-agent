"""Module 5: paper autotrade cycle, gates, reconcile math, and CLI."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from market_intel.adapters.oanda import CLIENT_TAG, OandaPracticeAdapter
from market_intel.autotrade import (
    gbp_pip_value_per_1000,
    order_idempotency_key,
    run_autotrade_cycle,
    run_autotrade_status,
)
from market_intel.cli import main
from market_intel.exceptions import LiveTradingDisabledError
from market_intel.intel.calendar_port import StaticCalendar
from market_intel.journal.models import JournalTrade, TradeStatus
from market_intel.journal.sqlite import SqliteTradeJournal
from market_intel.models import Candle, Quote, Side, completed_candles
from market_intel.offline import DEMO_ACCOUNT_ID, DEMO_NOW, DEMO_TOKEN, demo_h1_candles
from market_intel.risk.sizing import size_position
from market_intel.signals.candles import baseline_candle_signal, in_london_ny_session

NOW = DEMO_NOW
BID = "1.27000"
ASK = "1.27020"


def pullback_h1_candles(*, now: datetime = NOW, count: int = 60) -> list[dict]:
    """Completed uptrend whose last bar pulls back to SMA8, plus a forming bar."""

    origin = now - timedelta(hours=count + 1)
    rows: list[dict] = []
    completed = count
    for index in range(completed):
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
    # Pull the last completed low through SMA8 so the baseline emits BUY.
    last = rows[-1]
    last["mid"]["l"] = "1.26600"
    forming_time = origin + timedelta(hours=completed)
    last_close = Decimal(last["mid"]["c"])
    rows.append(
        {
            "complete": False,
            "volume": 12,
            "time": forming_time.isoformat().replace("+00:00", "Z"),
            "mid": {
                "o": f"{last_close:.5f}",
                "h": f"{last_close + Decimal('0.01000'):.5f}",
                "l": f"{last_close - Decimal('0.01000'):.5f}",
                "c": f"{last_close + Decimal('0.00900'):.5f}",
            },
        }
    )
    return rows


def _candles_from_rows(rows: list[dict]) -> tuple[Candle, ...]:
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
    return tuple(candles)


def _transport(**overrides):
    payload = {
        "equity": Decimal("100000.00"),
        "bid": BID,
        "ask": ASK,
        "candles": pullback_h1_candles(),
        "captured_orders": overrides.pop("captured_orders", None),
        "open_trades": overrides.pop("open_trades", None),
        "closed_trades": overrides.pop("closed_trades", None),
        "tradeable": overrides.pop("tradeable", True),
    }
    payload.update(overrides)
    from market_intel.offline import oanda_practice_mock_transport

    return oanda_practice_mock_transport(**payload)


def _run(tmp_path: Path, **kwargs):
    captured = kwargs.pop("captured_orders", [])
    transport = kwargs.pop("transport", None)
    transport_kwargs = kwargs.pop("transport_kwargs", {})
    if transport is None:
        transport = _transport(captured_orders=captured, **transport_kwargs)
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
    finally:
        journal.close()


def test_pullback_fixture_emits_buy_and_ignores_forming_bar() -> None:
    candles = _candles_from_rows(pullback_h1_candles())
    proposal = baseline_candle_signal(candles, instrument="GBP_USD", now=NOW)
    assert proposal.action is Side.BUY
    assert candles[-1].complete is False
    assert all(candle.complete for candle in completed_candles(candles))


def test_session_is_timezone_aware_for_bst() -> None:
    assert in_london_ny_session(datetime(2026, 7, 15, 7, 0, tzinfo=timezone.utc)) is True
    assert in_london_ny_session(datetime(2026, 7, 15, 6, 59, tzinfo=timezone.utc)) is False
    assert in_london_ny_session(datetime(2026, 7, 15, 18, 59, tzinfo=timezone.utc)) is True
    assert in_london_ny_session(datetime(2026, 7, 15, 19, 0, tzinfo=timezone.utc)) is False
    assert in_london_ny_session(datetime(2026, 7, 15, 19, 59, tzinfo=timezone.utc)) is False
    assert in_london_ny_session(datetime(2026, 7, 15, 20, 0, tzinfo=timezone.utc)) is False
    # Naive UTC hour 7 would have blocked; London is already 08:00 BST.
    winter = datetime(2026, 3, 12, 8, 0, tzinfo=timezone.utc)
    assert in_london_ny_session(winter) is True


def test_bst_session_boundary_blocks_cycle(tmp_path: Path) -> None:
    before_open, captured = _run(
        tmp_path,
        now=datetime(2026, 7, 15, 6, 59, tzinfo=timezone.utc),
        transport_kwargs={"candles": pullback_h1_candles(now=datetime(2026, 7, 15, 7, 0, tzinfo=timezone.utc))},
    )
    assert before_open.decision == "BLOCKED"
    assert "Session gate" in before_open.reason
    assert captured == []

    after_close, captured_close = _run(
        tmp_path,
        now=datetime(2026, 7, 15, 20, 0, tzinfo=timezone.utc),
        journal_file=str(tmp_path / "journal-close.sqlite"),
        transport_kwargs={"candles": pullback_h1_candles(now=datetime(2026, 7, 15, 20, 0, tzinfo=timezone.utc))},
    )
    assert after_close.decision == "BLOCKED"
    assert "Session gate" in after_close.reason
    assert captured_close == []

    allowed, captured_ok = _run(
        tmp_path,
        now=datetime(2026, 7, 15, 7, 0, tzinfo=timezone.utc),
        journal_file=str(tmp_path / "journal-open.sqlite"),
        transport_kwargs={"candles": pullback_h1_candles(now=datetime(2026, 7, 15, 7, 0, tzinfo=timezone.utc))},
    )
    assert allowed.decision == "TRADE"
    assert captured_ok


def test_sizing_uses_live_gbpusd_and_floors_units() -> None:
    quote = Quote(
        instrument="GBP_USD",
        bid=Decimal("1.27000"),
        ask=Decimal("1.27020"),
        time=NOW,
    )
    pip_value = gbp_pip_value_per_1000(quote)
    assert pip_value == (Decimal("0.10") / quote.mid)
    sized = size_position(
        equity=Decimal("100"),
        stop_pips=Decimal("10"),
        pip_value_per_1000_units=pip_value,
        risk_fraction=Decimal("0.01"),
    )
    raw = (Decimal("1.00") / (Decimal("10") * pip_value)) * Decimal("1000")
    assert sized.units == int(raw.to_integral_value(rounding="ROUND_DOWN"))
    assert sized.max_loss_if_stopped <= sized.risk_amount
    assert sized.risk_amount == Decimal("1.00")


def test_cycle_places_paper_bracket_order(tmp_path: Path) -> None:
    result, captured = _run(tmp_path)
    assert result.exit_code == 0
    assert result.decision == "TRADE"
    assert result.units > 0
    assert result.planned_risk == "1.00"
    assert captured
    order = captured[0]["order"]
    assert order["stopLossOnFill"]["price"] == result.stop_loss
    assert order["takeProfitOnFill"]["price"] == result.take_profit
    assert order["clientExtensions"]["tag"] == CLIENT_TAG
    assert order["clientExtensions"]["id"] == result.idempotency_key
    journal = SqliteTradeJournal(tmp_path / "journal.sqlite")
    try:
        decisions = journal.list_decisions()
        trades = journal.list_open_trades()
        assert decisions
        assert decisions[-1].allowed is True
        assert len(trades) == 1
        assert trades[0].risk_amount == Decimal("1.00")
    finally:
        journal.close()


def test_idempotent_rerun_does_not_place_second_order(tmp_path: Path) -> None:
    journal = str(tmp_path / "journal.sqlite")
    first, captured = _run(tmp_path, journal_file=journal)
    assert first.decision == "TRADE"
    assert len(captured) == 1
    # Broker book is empty on the second transport, so the max-open gate is
    # clear; the candle+side idempotency key must still block a second order.
    second, captured_again = _run(
        tmp_path,
        journal_file=journal,
        transport_kwargs={"open_trades": []},
    )
    assert second.exit_code == 0
    assert second.decision == "BLOCKED"
    assert second.skipped_duplicate is True
    assert captured_again == []
    journal_db = SqliteTradeJournal(journal)
    try:
        assert len(journal_db.list_trades()) == 1
    finally:
        journal_db.close()


def test_max_open_position_blocks(tmp_path: Path) -> None:
    open_trades = [
        {
            "id": "77",
            "instrument": "GBP_USD",
            "price": "1.27020",
            "openTime": "2026-03-12T10:00:00Z",
            "initialUnits": "500",
            "currentUnits": "500",
            "state": "OPEN",
            "realizedPL": "0",
            "clientExtensions": {"id": "already-open", "tag": CLIENT_TAG, "comment": ""},
        }
    ]
    result, captured = _run(tmp_path, transport_kwargs={"open_trades": open_trades})
    assert result.decision == "BLOCKED"
    assert "Max open" in result.reason
    assert captured == []


def test_daily_trade_cap_blocks(tmp_path: Path) -> None:
    journal = str(tmp_path / "journal.sqlite")
    for index in range(3):
        _seed_open_entry(journal, entry_at=NOW - timedelta(hours=index + 1), key=f"day-{index}")
        # Close them so max-open does not fire first; daily count still uses entries.
        db = SqliteTradeJournal(journal)
        try:
            db.close_trade(
                idempotency_key=f"day-{index}",
                exit_price=Decimal("1.27100"),
                exit_at=NOW - timedelta(minutes=10),
                pnl=Decimal("0.10"),
                r_multiple=Decimal("0.10"),
            )
        finally:
            db.close()
    result, captured = _run(tmp_path, journal_file=journal)
    assert result.decision == "BLOCKED"
    assert "Daily trade cap" in result.reason
    assert captured == []


def test_weekly_five_percent_stop_blocks(tmp_path: Path) -> None:
    journal = str(tmp_path / "journal.sqlite")
    _seed_closed(journal, pnl=Decimal("-5.00"), exit_at=NOW, key="week-loss")
    result, captured = _run(tmp_path, journal_file=journal)
    assert result.decision == "BLOCKED"
    assert "Weekly drawdown stop" in result.reason
    assert captured == []


def test_daily_three_percent_stop_blocks(tmp_path: Path) -> None:
    journal = str(tmp_path / "journal.sqlite")
    _seed_closed(journal, pnl=Decimal("-3.00"), exit_at=NOW, key="day-loss")
    result, captured = _run(tmp_path, journal_file=journal)
    assert result.decision == "BLOCKED"
    assert "Daily loss stop" in result.reason
    assert captured == []


def test_calendar_fail_closed_blocks(tmp_path: Path) -> None:
    result, captured = _run(
        tmp_path,
        calendar=StaticCalendar(fail_closed=True, reason="Calendar feed unavailable; fail closed to HOLD."),
    )
    assert result.decision == "BLOCKED"
    assert "fail closed" in result.reason.lower() or "unavailable" in result.reason.lower()
    assert captured == []


def test_missing_calendar_url_fail_closed(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("MARKET_INTEL_CALENDAR_URL", raising=False)

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(503, json={"error": "unavailable"})

    result, captured = _run(
        tmp_path,
        calendar=None,
        calendar_transport=httpx.MockTransport(handler),
        calendar_cache_path=tmp_path / "missing-ff.json",
    )
    assert result.decision == "BLOCKED"
    assert "Fail closed" in result.reason or "fail closed" in result.reason.lower()
    assert captured == []


def test_spread_block(tmp_path: Path) -> None:
    result, captured = _run(tmp_path, transport_kwargs={"bid": "1.27000", "ask": "1.27132"})
    assert result.decision == "BLOCKED"
    assert "spread" in result.reason.lower()
    assert captured == []


def test_non_tradeable_block(tmp_path: Path) -> None:
    result, captured = _run(tmp_path, transport_kwargs={"tradeable": False})
    assert result.decision == "BLOCKED"
    assert "not tradeable" in result.reason
    assert captured == []


def test_kill_switch_blocks(tmp_path: Path) -> None:
    stop = tmp_path / "STOP"
    stop.write_text("halt\n", encoding="utf-8")
    result, captured = _run(tmp_path, kill_switch_path=stop)
    assert result.exit_code == 0
    assert result.decision == "BLOCKED"
    assert "Kill-switch" in result.reason
    assert captured == []


def test_disabled_flag_blocks(tmp_path: Path) -> None:
    result, captured = _run(tmp_path, enabled=False)
    assert result.exit_code == 0
    assert result.decision == "BLOCKED"
    assert "AUTOTRADE_ENABLED" in result.reason
    assert captured == []


def test_live_url_rejected(tmp_path: Path) -> None:
    result, captured = _run(tmp_path, base_url="https://api-fxtrade.oanda.com")
    assert result.exit_code == 1
    assert result.decision == "ERROR"
    assert captured == []
    with pytest.raises(LiveTradingDisabledError):
        OandaPracticeAdapter(
            account_id=DEMO_ACCOUNT_ID,
            api_token=DEMO_TOKEN,
            base_url="https://api-fxtrade.oanda.com",
            transport=_transport(),
        )


def test_reconcile_writes_r_multiple_once(tmp_path: Path) -> None:
    journal_file = str(tmp_path / "journal.sqlite")
    client_id = "GBP_USD-20260312T100000Z-BUY"
    journal = SqliteTradeJournal(journal_file)
    try:
        journal.record_trade_entry(
            JournalTrade(
                trade_id="2001",
                run_id="seed",
                decision_id=None,
                idempotency_key=client_id,
                instrument="GBP_USD",
                side=Side.BUY,
                units=500,
                entry_price=Decimal("1.27020"),
                entry_at=NOW - timedelta(hours=3),
                stop_pips=Decimal("25"),
                risk_amount=Decimal("1.00"),
                status=TradeStatus.OPEN,
            )
        )
    finally:
        journal.close()

    closed = [
        {
            "id": "2001",
            "instrument": "GBP_USD",
            "price": "1.27020",
            "openTime": "2026-03-12T09:00:00Z",
            "closeTime": "2026-03-12T11:30:00Z",
            "initialUnits": "500",
            "currentUnits": "0",
            "state": "CLOSED",
            "realizedPL": "2.00",
            "averageClosePrice": "1.27420",
            "clientExtensions": {"id": client_id, "tag": CLIENT_TAG, "comment": ""},
        }
    ]
    first, _ = _run(
        tmp_path,
        journal_file=journal_file,
        transport_kwargs={"closed_trades": closed, "candles": demo_h1_candles()},
    )
    assert first.reconciled_closed == 1
    db = SqliteTradeJournal(journal_file)
    try:
        trade = db.get_trade(client_id)
        assert trade is not None
        assert trade.status is TradeStatus.CLOSED
        assert trade.pnl == Decimal("2.00")
        assert trade.r_multiple == Decimal("2")
        assert trade.entry_price == Decimal("1.27020")
        assert trade.exit_price == Decimal("1.27420")
        closed_count = len(db.list_closed_trades())
    finally:
        db.close()

    second, _ = _run(
        tmp_path,
        journal_file=journal_file,
        transport_kwargs={"closed_trades": closed, "candles": demo_h1_candles()},
    )
    assert second.reconciled_closed == 0
    db = SqliteTradeJournal(journal_file)
    try:
        assert len(db.list_closed_trades()) == closed_count
        assert db.get_trade(client_id).r_multiple == Decimal("2")
    finally:
        db.close()


def test_token_never_printed(tmp_path: Path, capsys) -> None:
    secret = "super-secret-oanda-token-ABCDEF123456"
    lines: list[str] = []
    result = run_autotrade_cycle(
        journal_file=str(tmp_path / "journal.sqlite"),
        research_file=str(tmp_path / "research.sqlite"),
        api_token=secret,
        account_id=DEMO_ACCOUNT_ID,
        transport=_transport(),
        calendar=StaticCalendar(()),
        now=NOW,
        enabled=True,
        kill_switch_path=tmp_path / "STOP",
        out=lines.append,
        emit_json=True,
    )
    blob = "\n".join(lines)
    assert secret not in blob
    assert result.decision in {"TRADE", "BLOCKED", "HOLD"}


def test_autotrade_status_reports_metrics(tmp_path: Path) -> None:
    journal = str(tmp_path / "journal.sqlite")
    _seed_closed(journal, pnl=Decimal("2.00"), key="win")
    _seed_closed(journal, pnl=Decimal("-1.00"), key="loss")
    lines: list[str] = []
    code = run_autotrade_status(
        journal_file=journal,
        api_token=DEMO_TOKEN,
        account_id=DEMO_ACCOUNT_ID,
        transport=_transport(open_trades=[]),
        now=NOW,
        out=lines.append,
    )
    text = "\n".join(lines)
    assert code == 0
    assert "Win rate" in text
    assert "Expectancy R" in text
    assert "toward the sample" in text
    assert "Weekly stop" in text
    assert DEMO_TOKEN not in text


def test_cli_autotrade_requires_once(capsys) -> None:
    assert main(["autotrade"]) == 1
    assert "--once" in capsys.readouterr().out


def test_cli_help_lists_autotrade() -> None:
    from market_intel.cli import build_parser

    parsed = build_parser().parse_args(["autotrade", "--once", "--json"])
    assert parsed.once is True
    assert parsed.json is True


def test_order_idempotency_key_uses_completed_candle() -> None:
    stamp = datetime(2026, 3, 12, 10, 0, tzinfo=timezone.utc)
    key = order_idempotency_key("GBP_USD", stamp, Side.BUY)
    assert key == "GBP_USD-20260312T100000Z-BUY"


def test_hold_exit_code_is_zero(tmp_path: Path) -> None:
    result, _ = _run(tmp_path, transport_kwargs={"candles": demo_h1_candles()})
    assert result.exit_code == 0
    assert result.decision == "BLOCKED"


def test_adapter_filters_trades_by_tag() -> None:
    adapter = OandaPracticeAdapter(
        account_id=DEMO_ACCOUNT_ID,
        api_token=DEMO_TOKEN,
        transport=_transport(
            open_trades=[
                {
                    "id": "1",
                    "instrument": "GBP_USD",
                    "price": "1.27",
                    "openTime": "2026-03-12T10:00:00Z",
                    "initialUnits": "100",
                    "currentUnits": "100",
                    "state": "OPEN",
                    "clientExtensions": {"id": "ours", "tag": CLIENT_TAG},
                },
                {
                    "id": "2",
                    "instrument": "GBP_USD",
                    "price": "1.27",
                    "openTime": "2026-03-12T10:00:00Z",
                    "initialUnits": "100",
                    "currentUnits": "100",
                    "state": "OPEN",
                    "clientExtensions": {"id": "theirs", "tag": "someone-else"},
                },
            ]
        ),
    )
    try:
        ours = adapter.list_open_trades(tag=CLIENT_TAG)
    finally:
        adapter.close()
    assert len(ours) == 1
    assert ours[0].client_id == "ours"
