"""Strict TradingView alert payload. Extra keys cannot smuggle a live order."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import Field, field_validator

from market_intel.models import FrozenModel, Side, normalize_instrument


class TradingViewAlert(FrozenModel):
    """Paper-only TradingView webhook body."""

    ticker: str
    action: Side
    price: Decimal | None = None
    time: datetime | None = None
    message: str = ""
    strategy: str = ""
    interval: str = ""
    paper: Literal[True] = True
    idempotency_key: str | None = None

    @field_validator("ticker")
    @classmethod
    def _ticker_ok(cls, value: str) -> str:
        cleaned = value.strip().upper().replace("/", "").replace("-", "").replace("_", "")
        if len(cleaned) == 6 and cleaned.isalpha():
            return normalize_instrument(f"{cleaned[:3]}_{cleaned[3:]}")
        return normalize_instrument(value)

    @field_validator("action", mode="before")
    @classmethod
    def _action_ok(cls, value: object) -> object:
        if isinstance(value, str):
            mapped = value.strip().upper()
            aliases = {"LONG": "BUY", "SHORT": "SELL", "FLAT": "HOLD", "CLOSE": "HOLD"}
            return aliases.get(mapped, mapped)
        return value

    @field_validator("time")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            raise ValueError("TradingView timestamps must be timezone-aware.")
        return value

    @field_validator("paper")
    @classmethod
    def _paper_only(cls, value: bool) -> bool:
        if value is not True:
            raise ValueError("TradingView alerts must be paper/demo mode.")
        return value


class WebhookHandleResult(FrozenModel):
    accepted: bool
    status_code: int = Field(ge=100, le=599)
    reason: str
    paper: Literal[True] = True
    run_id: str | None = None
    final_action: str | None = None
    allowed: bool | None = None
    units: int | None = None
    prompt_id: str = ""
    prompt_version: str = ""
    prompt_hash: str = ""
