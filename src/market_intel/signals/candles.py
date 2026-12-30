"""Baseline completed-candle signal for the paper overlay pipeline.

Uses only `complete=True` candles so a still-forming bar cannot repaint the
decision. The rule is a London/NY session trend-pullback on SMA(8)/SMA(21)
with an ATR(14) stop. Output is a TradeProposal; sizing and the safety
overlay still decide whether a paper order is allowed.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Sequence
from zoneinfo import ZoneInfo

from market_intel.models import Candle, Side, completed_candles, normalize_instrument, pip_size_for
from market_intel.risk.guardrails import TradeProposal
from market_intel.risk.sizing import DEFAULT_RISK_FRACTION

FAST_SMA = 8
SLOW_SMA = 21
ATR_PERIOD = 14
MIN_COMPLETED = SLOW_SMA
LONDON_NY_START_HOUR = 8
LONDON_NY_END_HOUR = 20
LONDON_TZ = ZoneInfo("Europe/London")
DEFAULT_STOP_PIPS = Decimal("25")


def completed_only(candles: Sequence[Candle]) -> tuple[Candle, ...]:
    return completed_candles(tuple(candles))


def _sma(values: Sequence[Decimal], period: int) -> Decimal:
    window = values[-period:]
    return sum(window, Decimal("0")) / Decimal(period)


def _atr(candles: Sequence[Candle], period: int) -> Decimal:
    if len(candles) < period + 1:
        ranges = [candle.high - candle.low for candle in candles[-period:]]
        return sum(ranges, Decimal("0")) / Decimal(len(ranges))
    true_ranges: list[Decimal] = []
    for index in range(-period, 0):
        current = candles[index]
        previous = candles[index - 1]
        true_ranges.append(
            max(
                current.high - current.low,
                abs(current.high - previous.close),
                abs(current.low - previous.close),
            )
        )
    return sum(true_ranges, Decimal("0")) / Decimal(period)


def in_london_ny_session(when: datetime) -> bool:
    """True on weekdays from 08:00 inclusive to 20:00 exclusive Europe/London.

    The window covers the London morning through the US afternoon. The clock
    is converted with zoneinfo so British Summer Time stays aligned with the
    London open. Naive timestamps are rejected.
    """

    if when.tzinfo is None:
        raise ValueError("Session checks require a timezone-aware timestamp.")
    local = when.astimezone(LONDON_TZ)
    if local.weekday() >= 5:
        return False
    return LONDON_NY_START_HOUR <= local.hour < LONDON_NY_END_HOUR


def _in_london_ny_session(when: datetime) -> bool:
    return in_london_ny_session(when)


def _stop_pips(instrument: str, atr: Decimal) -> Decimal:
    pip = pip_size_for(instrument)
    raw = (atr * Decimal("1.5")) / pip
    if raw < Decimal("10"):
        return Decimal("10")
    return raw.quantize(Decimal("0.1"))


def baseline_candle_signal(
    candles: Sequence[Candle],
    *,
    instrument: str,
    now: datetime,
) -> TradeProposal:
    """Return a deterministic BUY/SELL/HOLD proposal from completed candles."""

    symbol = normalize_instrument(instrument)
    done = completed_only(candles)
    if not _in_london_ny_session(now):
        return TradeProposal(
            instrument=symbol,
            action=Side.HOLD,
            risk_fraction=DEFAULT_RISK_FRACTION,
            stop_pips=DEFAULT_STOP_PIPS,
            rationale="Outside the London/NY session window; candle signal is HOLD.",
            source="candle-baseline",
        )
    if len(done) < MIN_COMPLETED:
        return TradeProposal(
            instrument=symbol,
            action=Side.HOLD,
            risk_fraction=DEFAULT_RISK_FRACTION,
            stop_pips=DEFAULT_STOP_PIPS,
            rationale=(
                f"Need {MIN_COMPLETED} completed candles for the baseline signal; "
                f"got {len(done)}."
            ),
            source="candle-baseline",
        )

    closes = tuple(candle.close for candle in done)
    fast = _sma(closes, FAST_SMA)
    slow = _sma(closes, SLOW_SMA)
    last = done[-1]
    atr = _atr(done, ATR_PERIOD)
    stop = _stop_pips(symbol, atr)
    pulled_back_long = last.low <= fast and last.close >= slow
    pulled_back_short = last.high >= fast and last.close <= slow

    if last.close > slow and fast > slow and pulled_back_long:
        action = Side.BUY
        rationale = (
            f"London/NY trend-pullback BUY: close {last.close} above SMA{SLOW_SMA} "
            f"{slow}, SMA{FAST_SMA} {fast} above slow, last completed bar pulled back."
        )
    elif last.close < slow and fast < slow and pulled_back_short:
        action = Side.SELL
        rationale = (
            f"London/NY trend-pullback SELL: close {last.close} below SMA{SLOW_SMA} "
            f"{slow}, SMA{FAST_SMA} {fast} below slow, last completed bar pulled back."
        )
    else:
        action = Side.HOLD
        rationale = (
            f"No completed-candle trend-pullback: close={last.close} "
            f"SMA{FAST_SMA}={fast} SMA{SLOW_SMA}={slow}."
        )

    return TradeProposal(
        instrument=symbol,
        action=action,
        risk_fraction=DEFAULT_RISK_FRACTION,
        stop_pips=stop,
        rationale=rationale,
        source="candle-baseline",
    )
