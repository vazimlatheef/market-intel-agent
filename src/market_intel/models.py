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
    tradeable: bool = True

    @property
    def mid(self) -> Decimal:
        return (self.bid + self.ask) / Decimal("2")


class Candle(FrozenModel):
    """One OANDA v20 candle. Incomplete candles must never drive a signal."""

    instrument: str
    granularity: str
    time: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: int = Field(ge=0)
    complete: bool
    price: Literal["M", "B", "A"] = "M"

    @field_validator("time")
    @classmethod
    def _aware_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("Candle timestamps must be timezone-aware.")
        return value


class MbaCandle(FrozenModel):
    """One OANDA candle with mid, bid, and ask OHLC for research labeling."""

    instrument: str
    granularity: str
    time: datetime
    volume: int = Field(ge=0)
    complete: bool
    mid_open: Decimal
    mid_high: Decimal
    mid_low: Decimal
    mid_close: Decimal
    bid_open: Decimal
    bid_high: Decimal
    bid_low: Decimal
    bid_close: Decimal
    ask_open: Decimal
    ask_high: Decimal
    ask_low: Decimal
    ask_close: Decimal

    @field_validator("time")
    @classmethod
    def _aware_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("Candle timestamps must be timezone-aware.")
        return value


class ClientExtensions(FrozenModel):
    """OANDA clientExtensions stamped onto the practice order and trade."""

    id: str = Field(min_length=1, max_length=128)
    tag: str = Field(default="market-intel", max_length=128)
    comment: str = Field(default="", max_length=128)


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
    take_profit_pips: Decimal | None = Field(default=None, gt=0)
    client_extensions: ClientExtensions | None = None
    paper: Literal[True] = True


class PaperOrderResult(FrozenModel):
    order_id: str
    instrument: str
    units: int
    fill_price: Decimal | None
    paper: Literal[True] = True
    status: str


class PracticeTrade(FrozenModel):
    """One OANDA practice trade, filtered later by our clientExtensions tag."""

    trade_id: str
    instrument: str
    units: int
    entry_price: Decimal
    exit_price: Decimal | None = None
    opened_at: datetime
    closed_at: datetime | None = None
    realized_pnl: Decimal = Decimal("0")
    state: Literal["OPEN", "CLOSED"]
    client_id: str = ""
    client_tag: str = ""
    client_comment: str = ""
    paper: Literal[True] = True

    @field_validator("opened_at", "closed_at")
    @classmethod
    def _aware_timestamp(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            raise ValueError("Trade timestamps must be timezone-aware.")
        return value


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


def pip_size_for(instrument: str) -> Decimal:
    """Standard FX pip size: 0.01 for JPY quotes, otherwise 0.0001."""

    symbol = normalize_instrument(instrument)
    if symbol.endswith("JPY"):
        return Decimal("0.01")
    return Decimal("0.0001")


def price_precision_for(instrument: str) -> int:
    """OANDA displayPrecision for majors: 3 for JPY quotes, otherwise 5."""

    symbol = normalize_instrument(instrument)
    if symbol.endswith("JPY"):
        return 3
    return 5


def format_price(instrument: str, price: Decimal) -> str:
    """Format a price to the instrument's valid OANDA precision."""

    precision = price_precision_for(instrument)
    quantum = Decimal("1").scaleb(-precision)
    quantized = Decimal(price).quantize(quantum)
    return f"{quantized:.{precision}f}"


def spread_in_pips(quote: Quote) -> Decimal:
    """Live bid/ask spread expressed in pips."""

    width = Decimal(quote.ask) - Decimal(quote.bid)
    if width < 0:
        raise ValueError("Quote ask cannot be below bid.")
    return width / pip_size_for(quote.instrument)


def parse_oanda_time(stamp: str) -> datetime:
    """Parse OANDA RFC3339 timestamps, including nanosecond fractions."""

    cleaned = stamp.strip().replace("Z", "+00:00")
    if "." in cleaned:
        head, rest = cleaned.split(".", 1)
        digits = ""
        tz = ""
        for index, char in enumerate(rest):
            if char.isdigit():
                digits += char
            else:
                tz = rest[index:]
                break
        frac = (digits + "000000")[:6]
        cleaned = f"{head}.{frac}{tz}"
    parsed = datetime.fromisoformat(cleaned)
    if parsed.tzinfo is None:
        raise ValueError("OANDA timestamps must be timezone-aware.")
    return parsed


def sanitize_client_id(value: str) -> str:
    """OANDA client IDs allow a conservative charset and 128-character cap."""

    cleaned = "".join(char if char.isalnum() or char in "-_." else "-" for char in value.strip())
    cleaned = cleaned.strip("-_.")[:128]
    return cleaned or "market-intel"


def completed_candles(candles: tuple[Candle, ...] | list[Candle]) -> tuple[Candle, ...]:
    """Drop the still-forming candle so signals never repaint."""

    return tuple(candle for candle in candles if candle.complete is True)
