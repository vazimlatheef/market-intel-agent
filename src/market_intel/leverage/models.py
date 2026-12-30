"""Pydantic records for virtual leverage replay. Never submitted to OANDA."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import Field, field_validator

from market_intel.models import FrozenModel

STARTING_EQUITY = Decimal("100")
FCA_MAX_LEVERAGE = Decimal("30")
MARGIN_FLOOR_FRACTION = Decimal("0.50")
LEVERAGE_TIERS: tuple[tuple[str, Decimal], ...] = (
    ("1pct", Decimal("0.01")),
    ("2pct", Decimal("0.02")),
    ("5pct", Decimal("0.05")),
    ("10pct", Decimal("0.10")),
)


class ClosedSimTrade(FrozenModel):
    """One closed research trade that can be replayed at several risk tiers."""

    source: str
    strategy_name: str
    source_trade_id: str
    entry_time: datetime
    exit_time: datetime | None = None
    net_r: Decimal
    stop_pips: Decimal
    mid_price: Decimal
    minutes_to_nearest_news: Decimal | None = None
    in_news_blackout_30m: bool | None = None
    in_news_blackout_15m: bool | None = None

    @field_validator("entry_time", "exit_time")
    @classmethod
    def _aware_timestamp(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            raise ValueError("Leverage timestamps must be timezone-aware.")
        return value


class LeverageTradeSim(FrozenModel):
    """Per-trade leveraged £ P/L for one risk tier, including losses."""

    sim_id: str
    source: str
    strategy_name: str
    source_trade_id: str
    tier: str
    entry_time: datetime
    exit_time: datetime | None = None
    net_r: Decimal
    equity_before: Decimal
    equity_after: Decimal
    pnl_gbp: Decimal
    risk_fraction: Decimal
    units: int = Field(ge=0)
    notional_gbp: Decimal
    leverage_used: Decimal
    margin_required: Decimal
    stop_pips: Decimal
    margin_call: bool = False
    blown_up: bool = False
    minutes_to_nearest_news: Decimal | None = None
    in_news_blackout_30m: bool | None = None
    in_news_blackout_15m: bool | None = None
    paper: Literal[True] = True

    @field_validator("entry_time", "exit_time")
    @classmethod
    def _aware_timestamp(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            raise ValueError("Leverage timestamps must be timezone-aware.")
        return value


class LeverageTierSummary(FrozenModel):
    strategy_name: str
    source: str
    tier: str
    risk_fraction: Decimal
    trades: int
    final_equity: Decimal
    net_pnl: Decimal
    max_drawdown: Decimal
    average_leverage: Decimal
    survived: bool
    blown_up: bool
    news_filter: str = "all"


class LeverageNewsComparison(FrozenModel):
    label: str
    trades: int
    win_rate: Decimal
    total_r: Decimal
    expectancy_r: Decimal


class LeverageReport(FrozenModel):
    research_path: str
    days: int | None = None
    summaries: tuple[LeverageTierSummary, ...]
    news_windows: tuple[LeverageNewsComparison, ...] = ()
    paper: Literal[True] = True
