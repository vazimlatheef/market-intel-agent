"""Pydantic records for virtual multi-strategy shadow trades."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Literal

from pydantic import field_validator

from market_intel.models import FrozenModel, Side

SHADOW_STRATEGY_VERSION = "1.1.0"
SHADOW_LEGACY_VERSION = "1.0.0"
SHADOW_STRATEGIES = (
    "h1_trend_pullback",
    "h1_trend_pullback_confirmed",
    "h4_confirmed_sma50",
    "h4_donchian_20",
    "h1_london_range_breakout",
)
SHADOW_RISK_FRACTION = Decimal("0.01")
SHADOW_TAKE_PROFIT_R = Decimal("2")
SHADOW_TIMEOUT_HOURS = 48
MIN_STOP_PIPS = Decimal("10")


class ShadowTradeStatus(str, Enum):
    OPEN = "OPEN"
    TP = "TP"
    SL = "SL"
    TIMEOUT = "TIMEOUT"


class ShadowTrade(FrozenModel):
    """One virtual strategy trade. Never submitted to OANDA."""

    trade_id: str
    idempotency_key: str
    strategy_name: str
    strategy_version: str
    instrument: str
    timeframe: str
    candle_open_time: datetime
    decision_time: datetime
    side: Side
    status: ShadowTradeStatus
    entry_time: datetime
    entry_price: Decimal
    entry_bid: Decimal
    entry_ask: Decimal
    stop_price: Decimal
    target_price: Decimal
    stop_pips: Decimal
    spread_pips: Decimal
    spread_cost_r: Decimal
    virtual_equity: Decimal
    risk_fraction: Decimal
    units: int
    exit_time: datetime | None = None
    exit_price: Decimal | None = None
    net_r: Decimal | None = None
    minutes_to_nearest_news: Decimal | None = None
    in_news_blackout_30m: bool | None = None
    in_news_blackout_15m: bool | None = None
    paper: Literal[True] = True

    @field_validator("candle_open_time", "decision_time", "entry_time", "exit_time")
    @classmethod
    def _aware_timestamp(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            raise ValueError("Shadow timestamps must be timezone-aware.")
        return value

    @field_validator("side")
    @classmethod
    def _trade_side(cls, value: Side) -> Side:
        if value not in {Side.BUY, Side.SELL}:
            raise ValueError("Shadow trades exist only for BUY or SELL.")
        return value


class ShadowStrategyStats(FrozenModel):
    strategy_name: str
    open_count: int
    closed_count: int
    win_rate: Decimal
    total_r: Decimal
    expectancy_r: Decimal
    average_spread_cost_r: Decimal


class ShadowNewsWindowStats(FrozenModel):
    label: str
    closed_count: int
    win_rate: Decimal
    total_r: Decimal
    expectancy_r: Decimal


class ShadowStatus(FrozenModel):
    research_path: str
    strategies: tuple[ShadowStrategyStats, ...]
    news_windows: tuple[ShadowNewsWindowStats, ...] = ()
    include_legacy: bool = False
    excluded_legacy_count: int = 0
    invariant_violations: int = 0
    paper: Literal[True] = True
