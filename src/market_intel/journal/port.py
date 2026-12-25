"""Trade-journal port. The engine depends on this, not on SQLite."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any, Protocol, runtime_checkable

from market_intel.journal.models import (
    JournalDecision,
    JournalTrade,
    PaperOrderRecord,
    RunCheckpoint,
)


@runtime_checkable
class TradeJournal(Protocol):
    """Append-only paper journal with idempotent writes."""

    def close(self) -> None: ...

    def start_or_resume_run(
        self,
        *,
        idempotency_key: str,
        now: datetime,
        instrument: str,
    ) -> RunCheckpoint: ...

    def checkpoint(
        self,
        *,
        idempotency_key: str,
        stage: str,
        payload: dict[str, Any],
        now: datetime,
    ) -> RunCheckpoint: ...

    def complete_run(self, *, idempotency_key: str, now: datetime) -> RunCheckpoint: ...

    def get_run(self, idempotency_key: str) -> RunCheckpoint | None: ...

    def record_decision(self, decision: JournalDecision) -> JournalDecision: ...

    def get_decision(self, idempotency_key: str) -> JournalDecision | None: ...

    def record_order_intent(self, order: PaperOrderRecord) -> PaperOrderRecord: ...

    def mark_order_submitted(
        self,
        *,
        idempotency_key: str,
        broker_order_id: str,
        fill_price: Decimal | None,
    ) -> PaperOrderRecord: ...

    def get_order(self, idempotency_key: str) -> PaperOrderRecord | None: ...

    def record_trade_entry(self, trade: JournalTrade) -> JournalTrade: ...

    def close_trade(
        self,
        *,
        idempotency_key: str,
        exit_price: Decimal,
        exit_at: datetime,
        pnl: Decimal,
        r_multiple: Decimal,
    ) -> JournalTrade: ...

    def get_trade(self, idempotency_key: str) -> JournalTrade | None: ...

    def list_closed_trades(self) -> tuple[JournalTrade, ...]: ...

    def list_decisions(self) -> tuple[JournalDecision, ...]: ...

    def latest_equity_marks(self) -> tuple[Decimal, Decimal] | None:
        """Return (week_start_equity, current_equity) from the latest decision."""
        ...
