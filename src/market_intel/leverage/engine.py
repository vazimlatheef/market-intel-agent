"""Replay closed research trades on a virtual £100 account with a 30:1 cap."""

from __future__ import annotations

from decimal import ROUND_DOWN, Decimal
from uuid import uuid4

from market_intel.leverage.models import (
    FCA_MAX_LEVERAGE,
    LEVERAGE_TIERS,
    MARGIN_FLOOR_FRACTION,
    STARTING_EQUITY,
    ClosedSimTrade,
    LeverageNewsComparison,
    LeverageTierSummary,
    LeverageTradeSim,
)
from market_intel.models import pip_size_for

PIP_VALUE_LOT = Decimal("1000")
GBP_USD_PIP = pip_size_for("GBP_USD")


def gbp_pip_value_per_1000(mid: Decimal) -> Decimal:
    if mid <= 0:
        raise ValueError("GBP/USD mid must be positive to convert pip value.")
    return (PIP_VALUE_LOT * GBP_USD_PIP) / mid


def _floor_units(value: Decimal) -> int:
    if value <= 0:
        return 0
    return int(value.to_integral_value(rounding=ROUND_DOWN))


def size_levered_units(
    *,
    equity: Decimal,
    risk_fraction: Decimal,
    stop_pips: Decimal,
    mid_price: Decimal,
) -> tuple[int, Decimal, Decimal, Decimal]:
    """Return units, notional GBP, leverage, and required margin.

    Units are first sized so a stop-out risks `risk_fraction` of equity, then
    capped so notional GBP never exceeds 30× current virtual equity.
    """

    if equity <= 0 or stop_pips <= 0 or risk_fraction <= 0:
        return 0, Decimal("0"), Decimal("0"), Decimal("0")
    pip_value = gbp_pip_value_per_1000(mid_price)
    risk_cash = equity * risk_fraction
    loss_per_1000 = stop_pips * pip_value
    raw_units = (risk_cash / loss_per_1000) * PIP_VALUE_LOT
    units = _floor_units(raw_units)
    max_units = _floor_units(equity * FCA_MAX_LEVERAGE)
    if units > max_units:
        units = max_units
    notional = Decimal(units)
    leverage = (notional / equity) if equity > 0 else Decimal("0")
    margin = (notional / FCA_MAX_LEVERAGE) if FCA_MAX_LEVERAGE > 0 else Decimal("0")
    return units, notional, leverage, margin


def simulate_tier(
    trades: tuple[ClosedSimTrade, ...],
    *,
    tier: str,
    risk_fraction: Decimal,
    starting_equity: Decimal = STARTING_EQUITY,
) -> tuple[tuple[LeverageTradeSim, ...], LeverageTierSummary]:
    """Compound one strategy at one risk tier. Wins and losses both count."""

    equity = Decimal(starting_equity)
    peak = equity
    max_dd = Decimal("0")
    blown = False
    rows: list[LeverageTradeSim] = []
    leverages: list[Decimal] = []
    strategy = trades[0].strategy_name if trades else ""
    source = trades[0].source if trades else ""

    for trade in trades:
        if blown or equity <= 0:
            blown = True
            rows.append(
                LeverageTradeSim(
                    sim_id=str(uuid4()),
                    source=trade.source,
                    strategy_name=trade.strategy_name,
                    source_trade_id=trade.source_trade_id,
                    tier=tier,
                    entry_time=trade.entry_time,
                    exit_time=trade.exit_time,
                    net_r=trade.net_r,
                    equity_before=equity,
                    equity_after=equity,
                    pnl_gbp=Decimal("0"),
                    risk_fraction=risk_fraction,
                    units=0,
                    notional_gbp=Decimal("0"),
                    leverage_used=Decimal("0"),
                    margin_required=Decimal("0"),
                    stop_pips=trade.stop_pips,
                    margin_call=True,
                    blown_up=True,
                    minutes_to_nearest_news=trade.minutes_to_nearest_news,
                    in_news_blackout_30m=trade.in_news_blackout_30m,
                    in_news_blackout_15m=trade.in_news_blackout_15m,
                )
            )
            continue

        units, notional, leverage, margin = size_levered_units(
            equity=equity,
            risk_fraction=risk_fraction,
            stop_pips=trade.stop_pips,
            mid_price=trade.mid_price,
        )
        pip_value_per_unit = gbp_pip_value_per_1000(trade.mid_price) / PIP_VALUE_LOT
        actual_risk = Decimal(units) * trade.stop_pips * pip_value_per_unit
        pnl = (trade.net_r * actual_risk).quantize(Decimal("0.0001"))
        equity_after = equity + pnl
        floor = margin * MARGIN_FLOOR_FRACTION
        margin_call = equity_after <= 0 or (margin > 0 and equity_after <= floor)
        blown_now = equity_after <= 0 or margin_call
        if equity_after > peak:
            peak = equity_after
        if peak > 0:
            drawdown = (peak - equity_after) / peak
            if drawdown > max_dd:
                max_dd = drawdown
        leverages.append(leverage)
        rows.append(
            LeverageTradeSim(
                sim_id=str(uuid4()),
                source=trade.source,
                strategy_name=trade.strategy_name,
                source_trade_id=trade.source_trade_id,
                tier=tier,
                entry_time=trade.entry_time,
                exit_time=trade.exit_time,
                net_r=trade.net_r,
                equity_before=equity,
                equity_after=equity_after,
                pnl_gbp=pnl,
                risk_fraction=risk_fraction,
                units=units,
                notional_gbp=notional,
                leverage_used=leverage.quantize(Decimal("0.0001")),
                margin_required=margin.quantize(Decimal("0.0001")),
                stop_pips=trade.stop_pips,
                margin_call=margin_call,
                blown_up=blown_now,
                minutes_to_nearest_news=trade.minutes_to_nearest_news,
                in_news_blackout_30m=trade.in_news_blackout_30m,
                in_news_blackout_15m=trade.in_news_blackout_15m,
            )
        )
        equity = equity_after
        if blown_now:
            blown = True
            equity = equity_after if equity_after > 0 else Decimal("0")

    avg_lev = (
        (sum(leverages, Decimal("0")) / Decimal(len(leverages))) if leverages else Decimal("0")
    )
    summary = LeverageTierSummary(
        strategy_name=strategy,
        source=source,
        tier=tier,
        risk_fraction=risk_fraction,
        trades=len(trades),
        final_equity=equity,
        net_pnl=equity - Decimal(starting_equity),
        max_drawdown=max_dd,
        average_leverage=avg_lev.quantize(Decimal("0.0001")),
        survived=not blown and equity > 0,
        blown_up=blown or equity <= 0,
    )
    return tuple(rows), summary


def simulate_all_tiers(
    trades: tuple[ClosedSimTrade, ...],
) -> tuple[tuple[LeverageTradeSim, ...], tuple[LeverageTierSummary, ...]]:
    rows: list[LeverageTradeSim] = []
    summaries: list[LeverageTierSummary] = []
    ordered = tuple(sorted(trades, key=lambda item: (item.entry_time, item.source_trade_id)))
    for tier, fraction in LEVERAGE_TIERS:
        tier_rows, summary = simulate_tier(ordered, tier=tier, risk_fraction=fraction)
        rows.extend(tier_rows)
        summaries.append(summary)
    return tuple(rows), tuple(summaries)


def news_window_stats(trades: tuple[ClosedSimTrade, ...]) -> tuple[LeverageNewsComparison, ...]:
    tagged = tuple(
        trade
        for trade in trades
        if trade.in_news_blackout_30m is not None or trade.in_news_blackout_15m is not None
    )
    if not tagged:
        return ()

    def _stats(label: str, subset: tuple[ClosedSimTrade, ...]) -> LeverageNewsComparison:
        wins = sum(1 for trade in subset if trade.net_r > 0)
        total_r = sum((trade.net_r for trade in subset), Decimal("0"))
        count = len(subset)
        win_rate = (Decimal(wins) / Decimal(count)) if count else Decimal("0")
        expectancy = (total_r / Decimal(count)) if count else Decimal("0")
        return LeverageNewsComparison(
            label=label,
            trades=count,
            win_rate=win_rate,
            total_r=total_r,
            expectancy_r=expectancy,
        )

    return (
        _stats("no blackout (all tagged)", tagged),
        _stats("inside ±30m", tuple(trade for trade in tagged if trade.in_news_blackout_30m)),
        _stats("outside ±30m", tuple(trade for trade in tagged if trade.in_news_blackout_30m is False)),
        _stats("inside ±15m", tuple(trade for trade in tagged if trade.in_news_blackout_15m)),
        _stats("outside ±15m", tuple(trade for trade in tagged if trade.in_news_blackout_15m is False)),
    )
