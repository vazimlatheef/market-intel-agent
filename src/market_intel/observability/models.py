"""Structured trace records for one intel run and its steps."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

from pydantic import Field, field_validator

from market_intel.models import FrozenModel


class TraceSpan(FrozenModel):
    """One LLM call, tool call, or overlay step."""

    span_id: str
    run_id: str
    name: str
    prompt_id: str = ""
    prompt_version: str = ""
    prompt_hash: str = ""
    model: str = ""
    fallback_used: bool = False
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: Decimal = Decimal("0")
    latency_ms: int = Field(default=0, ge=0)
    tool_calls: tuple[str, ...] = ()
    safety_decision: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)
    started_at: datetime
    paper: Literal[True] = True

    @field_validator("started_at")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("Trace timestamps must be timezone-aware.")
        return value


class RunTrace(FrozenModel):
    """Per-run rollup persisted beside the trade journal."""

    run_id: str
    prompt_id: str
    prompt_version: str
    prompt_hash: str
    model: str
    fallback_used: bool
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    estimated_cost_usd: Decimal
    latency_ms: int = Field(ge=0)
    tool_calls: tuple[str, ...] = ()
    safety_decision: str = ""
    aborted: bool = False
    abort_reason: str = ""
    spans: tuple[TraceSpan, ...] = ()
    created_at: datetime
    paper: Literal[True] = True

    @field_validator("created_at")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("Trace timestamps must be timezone-aware.")
        return value
