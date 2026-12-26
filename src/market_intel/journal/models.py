"""Journal records persisted by the SQLite adapter."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Literal

from pydantic import Field, field_validator

from market_intel.models import FrozenModel, Side


class RunStatus(str, Enum):
    STARTED = "STARTED"
    CHECKPOINTED = "CHECKPOINTED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class OverlayOutcome(str, Enum):
    ALLOWED = "ALLOWED"
    BLOCKED = "BLOCKED"


class TradeStatus(str, Enum):
    OPEN = "OPEN"
    CLOSED = "CLOSED"


class OrderIntentStatus(str, Enum):
    INTENT = "INTENT"
    SUBMITTED = "SUBMITTED"
    SKIPPED_RESUME = "SKIPPED_RESUME"


class RunCheckpoint(FrozenModel):
    """Crash-resume marker for one paper run."""

    run_id: str
    idempotency_key: str
    status: RunStatus
    stage: str
    payload: dict[str, Any] = Field(default_factory=dict)
    started_at: datetime
    updated_at: datetime
    completed_at: datetime | None = None
    paper: Literal[True] = True

    @field_validator("started_at", "updated_at", "completed_at")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            raise ValueError("Journal timestamps must be timezone-aware.")
        return value


class JournalDecision(FrozenModel):
    """One overlay decision plus the snapshots that produced it."""

    decision_id: str
    run_id: str
    idempotency_key: str
    instrument: str
    agent_action: Side
    final_action: Side
    allowed: bool
    units: int = Field(ge=0)
    overridden: bool
    overlay_outcome: OverlayOutcome
    reasons: tuple[str, ...]
    signal_snapshot: dict[str, Any]
    intel_snapshot: dict[str, Any]
    equity: Decimal
    week_start_equity: Decimal
    created_at: datetime
    prompt_id: str = ""
    prompt_version: str = ""
    prompt_hash: str = ""
    paper: Literal[True] = True


class PaperOrderRecord(FrozenModel):
    """Idempotent paper-order intent. A crash must not duplicate the broker call."""

    order_row_id: str
    run_id: str
    decision_id: str | None
    idempotency_key: str
    broker_order_id: str | None = None
    instrument: str
    units: int
    fill_price: Decimal | None = None
    status: OrderIntentStatus
    created_at: datetime
    paper: Literal[True] = True


class JournalTrade(FrozenModel):
    """Paper trade entry/exit used by the expectancy calculator."""

    trade_id: str
    run_id: str
    decision_id: str | None
    idempotency_key: str
    instrument: str
    side: Side
    units: int
    entry_price: Decimal | None = None
    exit_price: Decimal | None = None
    entry_at: datetime | None = None
    exit_at: datetime | None = None
    stop_pips: Decimal | None = None
    risk_amount: Decimal | None = None
    pnl: Decimal | None = None
    r_multiple: Decimal | None = None
    status: TradeStatus
    paper: Literal[True] = True
