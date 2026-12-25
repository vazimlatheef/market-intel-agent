"""Deterministic expectancy metrics and weekly drawdown integration."""

from datetime import datetime, timezone
from decimal import Decimal

from market_intel.journal.metrics import compute_expectancy_metrics
from market_intel.journal.models import JournalTrade, TradeStatus
from market_intel.models import Side
from market_intel.risk.guardrails import WEEKLY_DRAWDOWN_LIMIT

NOW = datetime(2026, 3, 12, 12, 0, tzinfo=timezone.utc)


def _closed(key: str, pnl: str, r_multiple: str) -> JournalTrade:
    return JournalTrade(
        trade_id=key,
        run_id="run",
        decision_id=None,
        idempotency_key=key,
        instrument="GBP_USD",
        side=Side.BUY,
        units=500,
        entry_price=Decimal("1.27020"),
        exit_price=Decimal("1.27100"),
        entry_at=NOW,
        exit_at=NOW,
        stop_pips=Decimal("25"),
        risk_amount=Decimal("1.00"),
        pnl=Decimal(pnl),
        r_multiple=Decimal(r_multiple),
        status=TradeStatus.CLOSED,
    )


def test_expectancy_metrics_match_hand_calculated_sample() -> None:
    trades = (
        _closed("w1", "1.50", "1.50"),
        _closed("l1", "-1.00", "-1.00"),
        _closed("w2", "2.00", "2.00"),
    )
    metrics = compute_expectancy_metrics(
        trades,
        week_start_equity=Decimal("100"),
        current_equity=Decimal("102.50"),
        starting_equity=Decimal("100"),
    )
    assert metrics.total_trades == 3
    assert metrics.wins == 2
    assert metrics.losses == 1
    assert metrics.win_rate == Decimal("2") / Decimal("3")
    assert metrics.average_win_r == Decimal("1.75")
    assert metrics.average_loss_r == Decimal("1.00")
    assert metrics.profit_factor == Decimal("3.50") / Decimal("1.00")
    assert metrics.expectancy_r == Decimal("2.50") / Decimal("3")
    assert metrics.expectancy_currency == Decimal("2.50") / Decimal("3")
    assert metrics.weekly_circuit_breaker_tripped is False
    assert metrics.weekly_drawdown_limit == WEEKLY_DRAWDOWN_LIMIT


def test_max_drawdown_uses_equity_curve() -> None:
    trades = (
        _closed("w1", "10.00", "1.00"),
        _closed("l1", "-20.00", "-2.00"),
        _closed("w2", "5.00", "0.50"),
    )
    metrics = compute_expectancy_metrics(
        trades,
        starting_equity=Decimal("100"),
        week_start_equity=Decimal("100"),
        current_equity=Decimal("95"),
    )
    # Curve: 100 -> 110 -> 90 -> 95. Peak 110, trough 90 => 20/110.
    assert metrics.max_drawdown == Decimal("20") / Decimal("110")
    assert metrics.current_weekly_drawdown == Decimal("0.05")
    assert metrics.weekly_circuit_breaker_tripped is True


def test_empty_journal_returns_zero_metrics() -> None:
    metrics = compute_expectancy_metrics(())
    assert metrics.total_trades == 0
    assert metrics.win_rate == Decimal("0")
    assert metrics.expectancy_r == Decimal("0")
    assert metrics.profit_factor is None
    assert metrics.weekly_circuit_breaker_tripped is False
