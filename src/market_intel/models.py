"""Shared domain types.

The core speaks these models. Adapters translate broker JSON into them so
OANDA (Module 1) and Alpaca (Phase 2) can change without touching risk logic.
Money and prices use Decimal so sizing stays exact.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FrozenModel(BaseModel):
    """Immutable, strictly validated value object."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class Impact(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class EventKind(str, Enum):
    CPI = "CPI"
    BOE = "BOE"
    FOMC = "FOMC"
    NFP = "NFP"
    OTHER = "OTHER"


class AccountSnapshot(FrozenModel):
    account_id: str
    currency: str
    balance: Decimal
    equity: Decimal
    unrealized_pnl: Decimal = Decimal("0")
    paper: bool = True

    @field_validator("paper")
    @classmethod
    def _paper_only(cls, value: bool) -> bool:
        if value is not True:
            raise ValueError("Account snapshots must be paper/practice mode.")
        return value


class Quote(FrozenModel):
    instrument: str
    bid: Decimal
    ask: Decimal
    time: datetime

    @property
    def mid(self) -> Decimal:
        return (self.bid + self.ask) / Decimal("2")


class CalendarEvent(FrozenModel):
    """A scheduled macro event. Title/text is untrusted external data."""

    name: str
    kind: EventKind
    impact: Impact
    currencies: tuple[str, ...]
    scheduled_at: datetime

    @field_validator("currencies")
    @classmethod
    def _uppercase_ccy(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("Calendar events must name at least one currency.")
        return tuple(code.upper() for code in value)

    @field_validator("scheduled_at")
    @classmethod
    def _aware_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("Calendar timestamps must be timezone-aware.")
        return value


class PaperOrderRequest(FrozenModel):
    """Intent to send a practice-account order. Live routing is forbidden."""

    instrument: str
    units: int = Field(description="Signed units: positive buys, negative sells.")
    stop_pips: Decimal = Field(gt=0)
    paper: Literal[True] = True


class PaperOrderResult(FrozenModel):
    order_id: str
    instrument: str
    units: int
    fill_price: Decimal | None
    paper: Literal[True] = True
    status: str


def normalize_instrument(instrument: str) -> str:
    """Accept GBP/USD, GBP-USD, or GBP_USD and return OANDA-style GBP_USD."""

    cleaned = instrument.strip().upper().replace("/", "_").replace("-", "_")
    parts = cleaned.split("_")
    if len(parts) != 2 or not all(part.isalpha() and len(part) == 3 for part in parts):
        raise ValueError(f"Unrecognised instrument: {instrument!r}")
    return f"{parts[0]}_{parts[1]}"


def instrument_currencies(instrument: str) -> frozenset[str]:
    base, quote = normalize_instrument(instrument).split("_")
    return frozenset({base, quote})
