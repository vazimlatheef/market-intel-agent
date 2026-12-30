"""Research records for the SQLite ML feature store.

Features, outcomes, and predictions stay in separate tables. A training
job can join them later; the live logger never writes a label onto a
feature row.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Literal

from pydantic import Field, field_validator

from market_intel.models import FrozenModel, Side


class FeatureSource(str, Enum):
    BACKTEST = "backtest"
    DEMO = "demo"


class OutcomeStatus(str, Enum):
    TP = "TP"
    SL = "SL"
    TIMEOUT = "TIMEOUT"


class CandleFeature(FrozenModel):
    """One immutable candidate BUY/SELL setup, including blocked entries."""

    feature_id: str
    idempotency_key: str
    instrument: str
    timeframe: str
    candle_open_time: datetime
    decision_time: datetime
    strategy_name: str
    strategy_version: str
    feature_version: str
    side: Side
    source: FeatureSource
    features: dict[str, Any]
    entry_bid: Decimal
    entry_ask: Decimal
    stop_price: Decimal
    target_price: Decimal
    stop_pips: Decimal
    decision_id: str | None = None
    trade_id: str | None = None
    minutes_to_nearest_news: Decimal | None = None
    in_news_blackout_30m: bool | None = None
    in_news_blackout_15m: bool | None = None
    paper: Literal[True] = True

    @field_validator("candle_open_time", "decision_time")
    @classmethod
    def _aware_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("Research timestamps must be timezone-aware.")
        return value

    @field_validator("side")
    @classmethod
    def _candidate_side(cls, value: Side) -> Side:
        if value not in {Side.BUY, Side.SELL}:
            raise ValueError("Feature rows exist only for BUY or SELL candidates.")
        return value


class TradeOutcome(FrozenModel):
    """Forward label for one feature row. Never stored on the feature itself."""

    feature_id: str
    label_version: str
    status: OutcomeStatus
    label: Literal[0, 1]
    exit_time: datetime
    exit_price: Decimal
    net_r: Decimal
    paper: Literal[True] = True

    @field_validator("exit_time")
    @classmethod
    def _aware_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("Research timestamps must be timezone-aware.")
        return value


class ModelPrediction(FrozenModel):
    """Shadow-mode score for Step 2/3. Does not change the paper decision."""

    feature_id: str
    model_version: str
    predicted_at: datetime
    training_cutoff: datetime
    feature_version: str
    probability: Decimal
    threshold: Decimal
    would_take: bool
    paper: Literal[True] = True

    @field_validator("predicted_at", "training_cutoff")
    @classmethod
    def _aware_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("Research timestamps must be timezone-aware.")
        return value


class ResearchStatus(FrozenModel):
    """Counts printed by `ml-status`."""

    research_path: str
    features_total: int
    features_by_source: dict[str, int]
    labeled_outcomes: int
    tp: int
    sl: int
    timeout: int
    win_rate: Decimal
    unlabeled_features: int
    predictions: int
