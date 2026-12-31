"""Conservative forward labeler for candidate GBP/USD setups.

Backtest rows fill at the next completed bar's open, which is the
historical convention after a bar-close decision:
BUY fills at the next bar ask open and exits on the bid;
SELL fills at the next bar bid open and exits on the ask.

Demo rows were decided at a live quote during the hourly cycle, so they
fill at the stored decision-time bid/ask. Using the next bar open for a
demo row would reintroduce the same stale-price bias as filling a shadow
trade at the completed candle close.

If stop and target are both touched in one candle, the stop wins.
A 48-hour cap records TIMEOUT with mark-to-market net R.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal
from typing import Sequence

from market_intel.ml.models import CandleFeature, FeatureSource, OutcomeStatus, TradeOutcome
from market_intel.ml.sqlite import SqliteResearchStore
from market_intel.models import MbaCandle, Side, pip_size_for

LABEL_VERSION = "v1"
TAKE_PROFIT_R = Decimal("2")
TIMEOUT = timedelta(hours=48)
BAR_DURATION = timedelta(hours=1)


def _risk_distance(stop_pips: Decimal, instrument: str) -> Decimal:
    distance = Decimal(stop_pips) * pip_size_for(instrument)
    if distance <= 0:
        raise ValueError("Stop distance must be positive.")
    return distance


def label_setup(
    *,
    feature_id: str,
    side: Side,
    instrument: str,
    stop_pips: Decimal,
    future_candles: Sequence[MbaCandle],
    label_version: str = LABEL_VERSION,
) -> TradeOutcome | None:
    """Label one candidate. Returns None when the forward window is incomplete."""

    if side not in {Side.BUY, Side.SELL}:
        raise ValueError("Only BUY or SELL setups can be labeled.")
    done = tuple(candle for candle in future_candles if candle.complete is True)
    if not done:
        return None

    entry_bar = done[0]
    risk = _risk_distance(stop_pips, instrument)
    if side is Side.BUY:
        fill = entry_bar.ask_open
        stop = fill - risk
        target = fill + (risk * TAKE_PROFIT_R)
    else:
        fill = entry_bar.bid_open
        stop = fill + risk
        target = fill - (risk * TAKE_PROFIT_R)

    deadline = entry_bar.time + TIMEOUT
    last_seen: MbaCandle | None = None
    for bar in done:
        if bar.time >= deadline:
            break
        last_seen = bar
        hit = _bar_exit(side=side, bar=bar, stop=stop, target=target)
        if hit is None:
            continue
        status, exit_price = hit
        net_r = TAKE_PROFIT_R if status is OutcomeStatus.TP else Decimal("-1")
        return TradeOutcome(
            feature_id=feature_id,
            label_version=label_version,
            status=status,
            label=1 if status is OutcomeStatus.TP else 0,
            exit_time=bar.time,
            exit_price=exit_price,
            net_r=net_r,
        )

    if last_seen is None:
        return None
    window_complete = last_seen.time + BAR_DURATION >= deadline
    if not window_complete:
        return None

    if side is Side.BUY:
        exit_price = last_seen.bid_close
        net_r = (exit_price - fill) / risk
    else:
        exit_price = last_seen.ask_close
        net_r = (fill - exit_price) / risk
    return TradeOutcome(
        feature_id=feature_id,
        label_version=label_version,
        status=OutcomeStatus.TIMEOUT,
        label=0,
        exit_time=last_seen.time,
        exit_price=exit_price,
        net_r=net_r.quantize(Decimal("0.0001")),
    )


def _bar_exit(
    *,
    side: Side,
    bar: MbaCandle,
    stop: Decimal,
    target: Decimal,
) -> tuple[OutcomeStatus, Decimal] | None:
    if side is Side.BUY:
        if bar.bid_low <= stop:
            return OutcomeStatus.SL, stop
        if bar.bid_high >= target:
            return OutcomeStatus.TP, target
        return None
    if bar.ask_high >= stop:
        return OutcomeStatus.SL, stop
    if bar.ask_low <= target:
        return OutcomeStatus.TP, target
    return None


def label_demo_setup(
    *,
    feature: CandleFeature,
    future_candles: Sequence[MbaCandle],
    label_version: str = LABEL_VERSION,
) -> TradeOutcome | None:
    """Label a live demo candidate from its stored decision-time quote.

    BUY fills at `feature.entry_ask` and SELL fills at `feature.entry_bid`.
    Bars that opened before `decision_time` are skipped: their high/low may
    include pre-entry prices that OHLC cannot separate from post-entry
    action. Returns None when the forward window is incomplete.
    """

    if feature.source is not FeatureSource.DEMO:
        raise ValueError("label_demo_setup is only for source=demo feature rows.")
    if feature.side not in {Side.BUY, Side.SELL}:
        raise ValueError("Only BUY or SELL setups can be labeled.")
    done = tuple(candle for candle in future_candles if candle.complete is True)
    if not done:
        return None

    fill = feature.entry_ask if feature.side is Side.BUY else feature.entry_bid
    stop = Decimal(feature.stop_price)
    target = Decimal(feature.target_price)
    risk = abs(fill - stop)
    if risk <= 0:
        risk = _risk_distance(feature.stop_pips, feature.instrument)

    deadline = feature.decision_time + TIMEOUT
    last_seen: MbaCandle | None = None
    for bar in done:
        if bar.time < feature.decision_time:
            continue
        if bar.time >= deadline:
            break
        last_seen = bar
        hit = _bar_exit(side=feature.side, bar=bar, stop=stop, target=target)
        if hit is None:
            continue
        status, exit_price = hit
        net_r = TAKE_PROFIT_R if status is OutcomeStatus.TP else Decimal("-1")
        return TradeOutcome(
            feature_id=feature.feature_id,
            label_version=label_version,
            status=status,
            label=1 if status is OutcomeStatus.TP else 0,
            exit_time=bar.time,
            exit_price=exit_price,
            net_r=net_r,
        )

    if last_seen is None:
        return None
    window_complete = last_seen.time + BAR_DURATION >= deadline
    if not window_complete:
        return None

    if feature.side is Side.BUY:
        exit_price = last_seen.bid_close
        net_r = (exit_price - fill) / risk
    else:
        exit_price = last_seen.ask_close
        net_r = (fill - exit_price) / risk
    return TradeOutcome(
        feature_id=feature.feature_id,
        label_version=label_version,
        status=OutcomeStatus.TIMEOUT,
        label=0,
        exit_time=last_seen.time,
        exit_price=exit_price,
        net_r=net_r.quantize(Decimal("0.0001")),
    )


def label_pending_demo_features(
    store: SqliteResearchStore,
    *,
    candles: Sequence[MbaCandle],
    now: datetime,
    label_version: str = LABEL_VERSION,
) -> int:
    """Write conservative labels for unlabeled demo features. Idempotent."""

    del now
    written = 0
    done = tuple(candle for candle in candles if candle.complete is True)
    for feature in store.list_features(source=FeatureSource.DEMO.value):
        if store.get_outcome(feature.feature_id, label_version) is not None:
            continue
        future = tuple(bar for bar in done if bar.time >= feature.candle_open_time)
        outcome = label_demo_setup(
            feature=feature,
            future_candles=future,
            label_version=label_version,
        )
        if outcome is None:
            continue
        store.record_outcome(outcome)
        written += 1
    return written
