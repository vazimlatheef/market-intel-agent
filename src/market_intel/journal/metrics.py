"""Deterministic expectancy metrics over closed paper trades.

All arithmetic uses Decimal. Weekly drawdown reuses the same 5% circuit-breaker
definition as `enforce_safety_overlay`.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Sequence

from market_intel.journal.models import JournalTrade
from market_intel.models import FrozenModel
from market_intel.risk.guardrails import (
    WEEKLY_DRAWDOWN_LIMIT,
    weekly_circuit_breaker_tripped,
    weekly_drawdown_fraction,
)

ZERO = Decimal("0")


class ExpectancyMetrics(FrozenModel):
    total_trades: int
    wins: int
    losses: int
    scratches: int
    win_rate: Decimal
    average_win_r: Decimal
    average_loss_r: Decimal
    profit_factor: Decimal | None
    expectancy_r: Decimal
    expectancy_currency: Decimal
    max_drawdown: Decimal
    current_weekly_drawdown: Decimal
    weekly_circuit_breaker_tripped: bool
    weekly_drawdown_limit: Decimal = WEEKLY_DRAWDOWN_LIMIT


def _mean(values: Sequence[Decimal]) -> Decimal:
    if not values:
        return ZERO
    return sum(values, ZERO) / Decimal(len(values))


def _max_drawdown(pnls: Sequence[Decimal], *, starting_equity: Decimal) -> Decimal:
    """Peak-to-trough decline of the equity curve as a fraction of the peak."""

    equity = starting_equity
    peak = starting_equity
    max_dd = ZERO
    if starting_equity <= 0:
        return ZERO
    for pnl in pnls:
        equity += pnl
        if equity > peak:
            peak = equity
        if peak > 0:
            drawdown = (peak - equity) / peak
            if drawdown > max_dd:
                max_dd = drawdown
    return max_dd


def compute_expectancy_metrics(
    trades: Sequence[JournalTrade],
    *,
    week_start_equity: Decimal | None = None,
    current_equity: Decimal | None = None,
    starting_equity: Decimal | None = None,
) -> ExpectancyMetrics:
    """Score closed trades. Open trades are ignored."""

    closed = [trade for trade in trades if trade.pnl is not None and trade.r_multiple is not None]
    pnls = [Decimal(trade.pnl) for trade in closed]  # type: ignore[arg-type]
    r_multiples = [Decimal(trade.r_multiple) for trade in closed]  # type: ignore[arg-type]

    wins = [r for r, pnl in zip(r_multiples, pnls, strict=True) if pnl > 0]
    losses = [r for r, pnl in zip(r_multiples, pnls, strict=True) if pnl < 0]
    scratches = len(closed) - len(wins) - len(losses)

    total = len(closed)
    win_rate = (Decimal(len(wins)) / Decimal(total)) if total else ZERO
    average_win_r = _mean(wins)
    average_loss_r = _mean([abs(value) for value in losses])

    gross_profit = sum((pnl for pnl in pnls if pnl > 0), ZERO)
    gross_loss = abs(sum((pnl for pnl in pnls if pnl < 0), ZERO))
    profit_factor = None if gross_loss == 0 else gross_profit / gross_loss

    expectancy_r = _mean(r_multiples)
    expectancy_currency = _mean(pnls)

    curve_start = starting_equity
    if curve_start is None:
        curve_start = week_start_equity if week_start_equity is not None else Decimal("100")
    max_drawdown = _max_drawdown(pnls, starting_equity=curve_start)

    if week_start_equity is None or current_equity is None:
        weekly_dd = ZERO
        tripped = False
    else:
        weekly_dd = weekly_drawdown_fraction(week_start_equity, current_equity)
        tripped = weekly_circuit_breaker_tripped(week_start_equity, current_equity)

    return ExpectancyMetrics(
        total_trades=total,
        wins=len(wins),
        losses=len(losses),
        scratches=scratches,
        win_rate=win_rate,
        average_win_r=average_win_r,
        average_loss_r=average_loss_r,
        profit_factor=profit_factor,
        expectancy_r=expectancy_r,
        expectancy_currency=expectancy_currency,
        max_drawdown=max_drawdown,
        current_weekly_drawdown=weekly_dd,
        weekly_circuit_breaker_tripped=tripped,
    )
