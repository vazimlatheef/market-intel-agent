"""Five completed-candle GBP/USD shadow strategies.

Signals use mid OHLC from completed MBA bars. Entries later fill at the
live bid/ask fetched at decision time so spread is charged once, at the
executable quote rather than the stale candle close.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal
from typing import Sequence
from zoneinfo import ZoneInfo

from market_intel.models import Candle, MbaCandle, Side, pip_size_for
from market_intel.risk.guardrails import TradeProposal
from market_intel.risk.sizing import DEFAULT_RISK_FRACTION
from market_intel.signals.candles import (
    ATR_PERIOD,
    DEFAULT_STOP_PIPS,
    FAST_SMA,
    SLOW_SMA,
    _atr,
    _sma,
    _stop_pips,
    baseline_candle_signal,
    in_london_ny_session,
)

LONDON_TZ = ZoneInfo("Europe/London")
SMA_LONG = 50
DONCHIAN_LOOKBACK = 20
LONDON_RANGE_START_HOUR = 8
LONDON_RANGE_END_HOUR = 10
H1_DURATION = timedelta(hours=1)
H4_DURATION = timedelta(hours=4)


def mba_to_mid_candles(rows: Sequence[MbaCandle]) -> tuple[Candle, ...]:
    return tuple(
        Candle(
            instrument=row.instrument,
            granularity=row.granularity,
            time=row.time,
            open=row.mid_open,
            high=row.mid_high,
            low=row.mid_low,
            close=row.mid_close,
            volume=row.volume,
            complete=row.complete,
            price="M",
        )
        for row in rows
    )


def completed_mba(rows: Sequence[MbaCandle]) -> tuple[MbaCandle, ...]:
    return tuple(row for row in rows if row.complete is True)


def candle_confirms(side: Side, candle: Candle) -> bool:
    if side is Side.BUY:
        return candle.close > candle.open
    if side is Side.SELL:
        return candle.close < candle.open
    return False


def _hold(instrument: str, rationale: str, source: str) -> TradeProposal:
    return TradeProposal(
        instrument=instrument,
        action=Side.HOLD,
        risk_fraction=DEFAULT_RISK_FRACTION,
        stop_pips=DEFAULT_STOP_PIPS,
        rationale=rationale,
        source=source,
    )


def _atr_stop(instrument: str, candles: Sequence[Candle]) -> Decimal:
    return _stop_pips(instrument, _atr(candles, ATR_PERIOD))


def h1_trend_pullback(
    candles: Sequence[Candle],
    *,
    instrument: str,
    now: datetime,
) -> TradeProposal:
    proposal = baseline_candle_signal(candles, instrument=instrument, now=now)
    return proposal.model_copy(update={"source": "h1_trend_pullback"})


def h1_trend_pullback_confirmed(
    candles: Sequence[Candle],
    *,
    instrument: str,
    now: datetime,
) -> TradeProposal:
    proposal = h1_trend_pullback(candles, instrument=instrument, now=now)
    if proposal.action not in {Side.BUY, Side.SELL}:
        return proposal.model_copy(update={"source": "h1_trend_pullback_confirmed"})
    done = tuple(candle for candle in candles if candle.complete is True)
    if not done or not candle_confirms(proposal.action, done[-1]):
        return _hold(
            instrument,
            "H1 pullback lacked a confirming close in the trade direction.",
            "h1_trend_pullback_confirmed",
        )
    return proposal.model_copy(
        update={
            "source": "h1_trend_pullback_confirmed",
            "rationale": proposal.rationale + " Entry candle closed in the trade direction.",
        }
    )


def h4_confirmed_sma50(
    candles: Sequence[Candle],
    *,
    instrument: str,
    now: datetime,
) -> TradeProposal:
    source = "h4_confirmed_sma50"
    if not in_london_ny_session(now):
        return _hold(instrument, "Outside the London/NY session window.", source)
    done = tuple(candle for candle in candles if candle.complete is True)
    if len(done) < SMA_LONG:
        return _hold(
            instrument,
            f"Need {SMA_LONG} completed H4 candles for SMA50; got {len(done)}.",
            source,
        )
    closes = tuple(candle.close for candle in done)
    fast = _sma(closes, FAST_SMA)
    slow = _sma(closes, SLOW_SMA)
    long = _sma(closes, SMA_LONG)
    last = done[-1]
    stop = _atr_stop(instrument, done)
    pulled_back_long = last.low <= fast and last.close >= slow
    pulled_back_short = last.high >= fast and last.close <= slow
    if (
        last.close > slow
        and last.close > long
        and fast > slow
        and pulled_back_long
        and candle_confirms(Side.BUY, last)
    ):
        return TradeProposal(
            instrument=instrument,
            action=Side.BUY,
            risk_fraction=DEFAULT_RISK_FRACTION,
            stop_pips=stop,
            rationale=(
                f"H4 confirmed SMA50 BUY: close {last.close} above SMA21 {slow} "
                f"and SMA50 {long}, SMA8 {fast} above slow, confirming candle."
            ),
            source=source,
        )
    if (
        last.close < slow
        and last.close < long
        and fast < slow
        and pulled_back_short
        and candle_confirms(Side.SELL, last)
    ):
        return TradeProposal(
            instrument=instrument,
            action=Side.SELL,
            risk_fraction=DEFAULT_RISK_FRACTION,
            stop_pips=stop,
            rationale=(
                f"H4 confirmed SMA50 SELL: close {last.close} below SMA21 {slow} "
                f"and SMA50 {long}, SMA8 {fast} below slow, confirming candle."
            ),
            source=source,
        )
    return _hold(instrument, "No H4 confirmed SMA50 pullback.", source)


def h4_donchian_20(
    candles: Sequence[Candle],
    *,
    instrument: str,
    now: datetime,
) -> TradeProposal:
    source = "h4_donchian_20"
    if not in_london_ny_session(now):
        return _hold(instrument, "Outside the London/NY session window.", source)
    done = tuple(candle for candle in candles if candle.complete is True)
    if len(done) < DONCHIAN_LOOKBACK + 1:
        return _hold(
            instrument,
            f"Need {DONCHIAN_LOOKBACK + 1} completed H4 candles for Donchian 20.",
            source,
        )
    last = done[-1]
    prior = done[-(DONCHIAN_LOOKBACK + 1) : -1]
    channel_high = max(candle.high for candle in prior)
    channel_low = min(candle.low for candle in prior)
    stop = _atr_stop(instrument, done)
    if last.close > channel_high:
        return TradeProposal(
            instrument=instrument,
            action=Side.BUY,
            risk_fraction=DEFAULT_RISK_FRACTION,
            stop_pips=stop,
            rationale=(
                f"H4 Donchian 20 BUY: close {last.close} broke above prior "
                f"{DONCHIAN_LOOKBACK}-bar high {channel_high}."
            ),
            source=source,
        )
    if last.close < channel_low:
        return TradeProposal(
            instrument=instrument,
            action=Side.SELL,
            risk_fraction=DEFAULT_RISK_FRACTION,
            stop_pips=stop,
            rationale=(
                f"H4 Donchian 20 SELL: close {last.close} broke below prior "
                f"{DONCHIAN_LOOKBACK}-bar low {channel_low}."
            ),
            source=source,
        )
    return _hold(instrument, "H4 close stayed inside the Donchian 20 channel.", source)


def _london_hour(when: datetime) -> int:
    if when.tzinfo is None:
        raise ValueError("London range checks require a timezone-aware timestamp.")
    return when.astimezone(LONDON_TZ).hour


def _london_date(when: datetime):
    return when.astimezone(LONDON_TZ).date()


def london_opening_range(
    candles: Sequence[Candle],
    *,
    now: datetime,
) -> tuple[Decimal, Decimal] | None:
    """Return (high, low) of the 08:00–10:00 Europe/London H1 range, if complete."""

    session_date = _london_date(now)
    range_bars = [
        candle
        for candle in candles
        if candle.complete is True
        and _london_date(candle.time) == session_date
        and LONDON_RANGE_START_HOUR <= _london_hour(candle.time) < LONDON_RANGE_END_HOUR
    ]
    hours = {_london_hour(candle.time) for candle in range_bars}
    if hours != {8, 9}:
        return None
    high = max(candle.high for candle in range_bars)
    low = min(candle.low for candle in range_bars)
    if high <= low:
        return None
    return high, low


def h1_london_range_breakout(
    candles: Sequence[Candle],
    *,
    instrument: str,
    now: datetime,
) -> TradeProposal:
    source = "h1_london_range_breakout"
    if not in_london_ny_session(now):
        return _hold(instrument, "Outside the London/NY session window.", source)
    if _london_hour(now) < LONDON_RANGE_END_HOUR:
        return _hold(instrument, "London 08:00-10:00 range is still forming.", source)
    done = tuple(candle for candle in candles if candle.complete is True)
    if len(done) < ATR_PERIOD + 1:
        return _hold(instrument, "Need more completed H1 candles for the range breakout.", source)
    bounds = london_opening_range(done, now=now)
    if bounds is None:
        return _hold(instrument, "London opening range is incomplete.", source)
    range_high, range_low = bounds
    last = done[-1]
    if _london_date(last.time) != _london_date(now):
        return _hold(instrument, "Latest completed H1 bar is not from today's London session.", source)
    if _london_hour(last.time) < LONDON_RANGE_END_HOUR:
        return _hold(instrument, "Waiting for the first completed bar after the London range.", source)
    stop = _atr_stop(instrument, done)
    pip = pip_size_for(instrument)
    del pip
    if last.close > range_high:
        return TradeProposal(
            instrument=instrument,
            action=Side.BUY,
            risk_fraction=DEFAULT_RISK_FRACTION,
            stop_pips=stop,
            rationale=(
                f"London range breakout BUY: close {last.close} above "
                f"08:00-10:00 high {range_high}."
            ),
            source=source,
        )
    if last.close < range_low:
        return TradeProposal(
            instrument=instrument,
            action=Side.SELL,
            risk_fraction=DEFAULT_RISK_FRACTION,
            stop_pips=stop,
            rationale=(
                f"London range breakout SELL: close {last.close} below "
                f"08:00-10:00 low {range_low}."
            ),
            source=source,
        )
    return _hold(instrument, "H1 close stayed inside the London opening range.", source)


STRATEGY_EVALUATORS = {
    "h1_trend_pullback": ("H1", h1_trend_pullback),
    "h1_trend_pullback_confirmed": ("H1", h1_trend_pullback_confirmed),
    "h4_confirmed_sma50": ("H4", h4_confirmed_sma50),
    "h4_donchian_20": ("H4", h4_donchian_20),
    "h1_london_range_breakout": ("H1", h1_london_range_breakout),
}


def bar_duration(timeframe: str) -> timedelta:
    grain = timeframe.strip().upper()
    if grain == "H4":
        return H4_DURATION
    return H1_DURATION
