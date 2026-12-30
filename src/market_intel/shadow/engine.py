"""Evaluate and reconcile virtual shadow trades on completed MBA candles."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Sequence

from market_intel.adapters.oanda import OandaPracticeAdapter, bracket_prices
from market_intel.ml.sqlite import SqliteResearchStore
from market_intel.models import MbaCandle, Quote, Side, pip_size_for
from market_intel.risk.sizing import size_position
from market_intel.shadow.models import (
    SHADOW_RISK_FRACTION,
    SHADOW_STRATEGIES,
    SHADOW_STRATEGY_VERSION,
    SHADOW_TAKE_PROFIT_R,
    SHADOW_TIMEOUT_HOURS,
    ShadowTrade,
    ShadowTradeStatus,
)
from market_intel.shadow.strategies import (
    STRATEGY_EVALUATORS,
    bar_duration,
    completed_mba,
    mba_to_mid_candles,
)

SHADOW_INSTRUMENT = "GBP_USD"
H1_LOOKBACK = timedelta(days=14)
H4_LOOKBACK = timedelta(days=40)
TIMEOUT = timedelta(hours=SHADOW_TIMEOUT_HOURS)


def shadow_idempotency_key(strategy_name: str, candle_time: datetime) -> str:
    stamp = candle_time.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{strategy_name}|{stamp}"


def _spread_pips(bar: MbaCandle) -> Decimal:
    width = bar.ask_close - bar.bid_close
    if width < 0:
        width = Decimal("0")
    return width / pip_size_for(bar.instrument)


def _pip_value_per_1000(quote: Quote) -> Decimal:
    mid = Decimal(quote.mid)
    if mid <= 0:
        raise ValueError("GBP/USD mid must be positive to convert pip value.")
    return (Decimal("1000") * pip_size_for(quote.instrument)) / mid


def _bar_exit(
    *,
    side: Side,
    bar: MbaCandle,
    stop: Decimal,
    target: Decimal,
) -> tuple[ShadowTradeStatus, Decimal] | None:
    if side is Side.BUY:
        if bar.bid_low <= stop:
            return ShadowTradeStatus.SL, stop
        if bar.bid_high >= target:
            return ShadowTradeStatus.TP, target
        return None
    if bar.ask_high >= stop:
        return ShadowTradeStatus.SL, stop
    if bar.ask_low <= target:
        return ShadowTradeStatus.TP, target
    return None


def reconcile_shadow_trade(
    trade: ShadowTrade,
    candles: Sequence[MbaCandle],
) -> ShadowTrade | None:
    """Close an open shadow trade on later completed bid/ask bars.

    Conservative rule: if stop and target both print in the same candle,
    the stop wins. After 48 hours the trade times out at mark-to-market.
    """

    if trade.status is not ShadowTradeStatus.OPEN:
        return None
    duration = bar_duration(trade.timeframe)
    done = completed_mba(candles)
    deadline = trade.entry_time + TIMEOUT
    last_seen: MbaCandle | None = None
    for bar in done:
        if bar.time <= trade.candle_open_time:
            continue
        if bar.time >= deadline:
            break
        last_seen = bar
        hit = _bar_exit(
            side=trade.side,
            bar=bar,
            stop=trade.stop_price,
            target=trade.target_price,
        )
        if hit is None:
            continue
        status, exit_price = hit
        net_r = SHADOW_TAKE_PROFIT_R if status is ShadowTradeStatus.TP else Decimal("-1")
        return trade.model_copy(
            update={
                "status": status,
                "exit_time": bar.time + duration,
                "exit_price": exit_price,
                "net_r": net_r,
            }
        )

    if last_seen is None:
        return None
    if last_seen.time + duration < deadline:
        return None
    risk = trade.stop_pips * pip_size_for(trade.instrument)
    if risk <= 0:
        return None
    if trade.side is Side.BUY:
        exit_price = last_seen.bid_close
        net_r = (exit_price - trade.entry_price) / risk
    else:
        exit_price = last_seen.ask_close
        net_r = (trade.entry_price - exit_price) / risk
    return trade.model_copy(
        update={
            "status": ShadowTradeStatus.TIMEOUT,
            "exit_time": last_seen.time + duration,
            "exit_price": exit_price,
            "net_r": net_r.quantize(Decimal("0.0001")),
        }
    )


def _open_shadow_trade(
    *,
    strategy_name: str,
    timeframe: str,
    bar: MbaCandle,
    side: Side,
    stop_pips: Decimal,
    decision_time: datetime,
    virtual_equity: Decimal,
    take_profit_r: Decimal,
    quote: Quote,
    minutes_to_nearest_news: Decimal | None = None,
    in_news_blackout_30m: bool | None = None,
    in_news_blackout_15m: bool | None = None,
) -> ShadowTrade:
    spread = _spread_pips(bar)
    stop = max(Decimal(stop_pips), Decimal("10"))
    signed = 1 if side is Side.BUY else -1
    take_profit_pips = (stop * Decimal(take_profit_r)).quantize(Decimal("0.1"))
    stop_price, target_price = bracket_prices(
        instrument=bar.instrument,
        units=signed,
        bid=bar.bid_close,
        ask=bar.ask_close,
        stop_pips=stop,
        take_profit_pips=take_profit_pips,
    )
    entry_price = bar.ask_close if side is Side.BUY else bar.bid_close
    sized = size_position(
        equity=virtual_equity,
        stop_pips=stop,
        pip_value_per_1000_units=_pip_value_per_1000(quote),
        risk_fraction=SHADOW_RISK_FRACTION,
    )
    duration = bar_duration(timeframe)
    spread_cost_r = (spread / stop) if stop > 0 else Decimal("0")
    return ShadowTrade(
        trade_id=str(uuid.uuid4()),
        idempotency_key=shadow_idempotency_key(strategy_name, bar.time),
        strategy_name=strategy_name,
        strategy_version=SHADOW_STRATEGY_VERSION,
        instrument=bar.instrument,
        timeframe=timeframe,
        candle_open_time=bar.time,
        decision_time=decision_time,
        side=side,
        status=ShadowTradeStatus.OPEN,
        entry_time=bar.time + duration,
        entry_price=entry_price,
        entry_bid=bar.bid_close,
        entry_ask=bar.ask_close,
        stop_price=Decimal(stop_price),
        target_price=Decimal(target_price),
        stop_pips=stop,
        spread_pips=spread,
        spread_cost_r=spread_cost_r.quantize(Decimal("0.0001")),
        virtual_equity=virtual_equity,
        risk_fraction=SHADOW_RISK_FRACTION,
        units=sized.units,
        minutes_to_nearest_news=minutes_to_nearest_news,
        in_news_blackout_30m=in_news_blackout_30m,
        in_news_blackout_15m=in_news_blackout_15m,
    )


def run_shadow_cycle(
    *,
    broker: OandaPracticeAdapter,
    store: SqliteResearchStore,
    now: datetime,
    virtual_equity: Decimal,
    take_profit_r: Decimal = SHADOW_TAKE_PROFIT_R,
    instrument: str = SHADOW_INSTRUMENT,
    minutes_to_nearest_news: Decimal | None = None,
    in_news_blackout_30m: bool | None = None,
    in_news_blackout_15m: bool | None = None,
) -> tuple[ShadowTrade, ...]:
    """Reconcile open shadow trades, then evaluate each strategy once."""

    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    quote = broker.get_quote(instrument)
    h1 = completed_mba(
        broker.get_mba_candles(
            instrument,
            "H1",
            start=now - H1_LOOKBACK,
            end=now,
            now=now,
        )
    )
    h4 = completed_mba(
        broker.get_mba_candles(
            instrument,
            "H4",
            start=now - H4_LOOKBACK,
            end=now,
            now=now,
        )
    )
    candles_by_tf = {"H1": h1, "H4": h4}

    for open_trade in store.list_open_shadow_trades():
        series = candles_by_tf.get(open_trade.timeframe, ())
        closed = reconcile_shadow_trade(open_trade, series)
        if closed is not None:
            store.close_shadow_trade(closed)

    opened: list[ShadowTrade] = []
    for strategy_name in SHADOW_STRATEGIES:
        timeframe, evaluator = STRATEGY_EVALUATORS[strategy_name]
        series = candles_by_tf[timeframe]
        if not series:
            continue
        if store.list_open_shadow_trades(strategy_name=strategy_name):
            continue
        mids = mba_to_mid_candles(series)
        proposal = evaluator(mids, instrument=instrument, now=now)
        if proposal.action not in {Side.BUY, Side.SELL}:
            continue
        last = series[-1]
        key = shadow_idempotency_key(strategy_name, last.time)
        if store.get_shadow_trade_by_key(key) is not None:
            continue
        trade = _open_shadow_trade(
            strategy_name=strategy_name,
            timeframe=timeframe,
            bar=last,
            side=proposal.action,
            stop_pips=proposal.stop_pips,
            decision_time=now,
            virtual_equity=virtual_equity,
            take_profit_r=take_profit_r,
            quote=quote,
            minutes_to_nearest_news=minutes_to_nearest_news,
            in_news_blackout_30m=in_news_blackout_30m,
            in_news_blackout_15m=in_news_blackout_15m,
        )
        opened.append(store.record_shadow_trade(trade))
    return tuple(opened)
