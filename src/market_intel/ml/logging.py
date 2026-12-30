"""Live demo feature logging. Failures never change the paper decision."""

from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal
from typing import Sequence

from market_intel.adapters.oanda import bracket_prices
from market_intel.ml.features import (
    FEATURE_VERSION,
    STRATEGY_NAME,
    STRATEGY_VERSION,
    extract_setup_features,
    feature_idempotency_key,
)
from market_intel.ml.models import CandleFeature, FeatureSource
from market_intel.ml.sqlite import SqliteResearchStore
from market_intel.models import Candle, Quote, Side, completed_candles, spread_in_pips

LIVE_TIMEFRAME = "H1"
TAKE_PROFIT_R = Decimal("2")


def log_live_candidate(
    store: SqliteResearchStore,
    *,
    candles: Sequence[Candle],
    quote: Quote,
    side: Side,
    stop_pips: Decimal,
    decision_time: datetime,
    decision_id: str | None = None,
    trade_id: str | None = None,
    take_profit_r: Decimal = TAKE_PROFIT_R,
    minutes_to_nearest_news: Decimal | None = None,
    in_news_blackout_30m: bool | None = None,
    in_news_blackout_15m: bool | None = None,
) -> CandleFeature | None:
    """Persist one demo candidate. Returns None when the signal is not BUY/SELL."""

    if side not in {Side.BUY, Side.SELL}:
        return None
    done = completed_candles(tuple(candles))
    if not done:
        return None
    last = done[-1]
    spread = spread_in_pips(quote)
    features = extract_setup_features(
        done,
        side=side,
        spread_pips=spread,
        stop_pips=stop_pips,
        decision_time=decision_time,
    )
    signed = 1 if side is Side.BUY else -1
    stop_price, target_price = bracket_prices(
        instrument=quote.instrument,
        units=signed,
        bid=quote.bid,
        ask=quote.ask,
        stop_pips=stop_pips,
        take_profit_pips=(Decimal(stop_pips) * Decimal(take_profit_r)).quantize(Decimal("0.1")),
    )
    key = feature_idempotency_key(
        instrument=quote.instrument,
        timeframe=LIVE_TIMEFRAME,
        candle_open_time=last.time,
        strategy_name=STRATEGY_NAME,
        strategy_version=STRATEGY_VERSION,
        feature_version=FEATURE_VERSION,
        side=side,
        source=FeatureSource.DEMO.value,
    )
    return store.record_feature(
        CandleFeature(
            feature_id=str(uuid.uuid4()),
            idempotency_key=key,
            instrument=quote.instrument,
            timeframe=LIVE_TIMEFRAME,
            candle_open_time=last.time,
            decision_time=decision_time,
            strategy_name=STRATEGY_NAME,
            strategy_version=STRATEGY_VERSION,
            feature_version=FEATURE_VERSION,
            side=side,
            source=FeatureSource.DEMO,
            features=features,
            entry_bid=quote.bid,
            entry_ask=quote.ask,
            stop_price=Decimal(stop_price),
            target_price=Decimal(target_price),
            stop_pips=Decimal(stop_pips),
            decision_id=decision_id,
            trade_id=trade_id,
            minutes_to_nearest_news=minutes_to_nearest_news,
            in_news_blackout_30m=in_news_blackout_30m,
            in_news_blackout_15m=in_news_blackout_15m,
        )
    )
