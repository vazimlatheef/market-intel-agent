"""Pure, shared feature extraction for backfill and live autotrade.

Every value is computed from completed candles up to the decision bar.
Future bars are never read. SMA50 needs a longer live window, which is why
autotrade now requests at least 60 H1 candles.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any, Sequence
from zoneinfo import ZoneInfo

from market_intel.models import Candle, Side, completed_candles, pip_size_for
from market_intel.signals.candles import ATR_PERIOD, FAST_SMA, SLOW_SMA, _atr, _sma

FEATURE_VERSION = "v1"
SMA_LONG = 50
MIN_FEATURE_CANDLES = SMA_LONG
LONDON_TZ = ZoneInfo("Europe/London")
STRATEGY_NAME = "candle-baseline"
STRATEGY_VERSION = "1.0.0"


def completed_history(candles: Sequence[Candle]) -> tuple[Candle, ...]:
    """Drop forming bars so a still-open hour cannot leak into features."""

    return completed_candles(tuple(candles))


def london_hour(when: datetime) -> int:
    if when.tzinfo is None:
        raise ValueError("Feature timestamps must be timezone-aware.")
    return when.astimezone(LONDON_TZ).hour


def extract_setup_features(
    candles: Sequence[Candle],
    *,
    side: Side,
    spread_pips: Decimal,
    stop_pips: Decimal,
    decision_time: datetime,
) -> dict[str, Any]:
    """Return normalized features from completed candles through the decision bar.

    The caller must pass only history that was known at `decision_time`.
    This function itself never looks past the last completed candle it is given.
    """

    if side not in {Side.BUY, Side.SELL}:
        raise ValueError("Features are defined only for BUY or SELL candidates.")
    if decision_time.tzinfo is None:
        raise ValueError("Feature timestamps must be timezone-aware.")
    done = completed_history(candles)
    if len(done) < MIN_FEATURE_CANDLES:
        raise ValueError(
            f"Need {MIN_FEATURE_CANDLES} completed candles for SMA{SMA_LONG}; got {len(done)}."
        )
    if Decimal(stop_pips) <= 0:
        raise ValueError("stop_pips must be positive to compute spread/stop ratio.")

    closes = tuple(candle.close for candle in done)
    last = done[-1]
    atr = _atr(done, ATR_PERIOD)
    if atr <= 0:
        raise ValueError("ATR must be positive to normalize candle features.")
    sma_fast = _sma(closes, FAST_SMA)
    sma_slow = _sma(closes, SLOW_SMA)
    sma_long = _sma(closes, SMA_LONG)
    pip = pip_size_for(last.instrument)
    body = abs(last.close - last.open)
    direction = 1 if side is Side.BUY else -1
    return {
        "direction": direction,
        "body_atr": str((body / atr).quantize(Decimal("0.0001"))),
        "sma_spread_atr": str(((sma_fast - sma_slow) / atr).quantize(Decimal("0.0001"))),
        "close_sma21_atr": str(((last.close - sma_slow) / atr).quantize(Decimal("0.0001"))),
        "close_sma50_atr": str(((last.close - sma_long) / atr).quantize(Decimal("0.0001"))),
        "atr_pips": str((atr / pip).quantize(Decimal("0.1"))),
        "spread_stop_ratio": str(
            (Decimal(spread_pips) / Decimal(stop_pips)).quantize(Decimal("0.0001"))
        ),
        "london_hour": london_hour(decision_time),
    }


def extract_features_for_bar(
    candles: Sequence[Candle],
    *,
    bar_index: int,
    side: Side,
    spread_pips: Decimal,
    stop_pips: Decimal,
    decision_time: datetime,
) -> dict[str, Any]:
    """Extract features using only completed candles through `bar_index`."""

    done = completed_history(candles)
    if bar_index < 0 or bar_index >= len(done):
        raise IndexError("bar_index must point at a completed decision candle.")
    return extract_setup_features(
        done[: bar_index + 1],
        side=side,
        spread_pips=spread_pips,
        stop_pips=stop_pips,
        decision_time=decision_time,
    )


def feature_idempotency_key(
    *,
    instrument: str,
    timeframe: str,
    candle_open_time: datetime,
    strategy_name: str,
    strategy_version: str,
    feature_version: str,
    side: Side,
    source: str,
) -> str:
    stamp = candle_open_time.astimezone(tz=candle_open_time.tzinfo).isoformat()
    return "|".join(
        (
            instrument,
            timeframe,
            stamp,
            strategy_name,
            strategy_version,
            feature_version,
            side.value,
            source,
        )
    )
