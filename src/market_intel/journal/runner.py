"""Resumable paper run: journal every decision and place at most one order."""

from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict

from market_intel.adapters.base import BrokerAdapter
from market_intel.engine import TradeCheckResult, run_trade_check
from market_intel.intel.calendar_port import CalendarPort
from market_intel.journal.models import (
    JournalDecision,
    JournalTrade,
    OrderIntentStatus,
    OverlayOutcome,
    PaperOrderRecord,
    RunCheckpoint,
    TradeStatus,
)
from market_intel.journal.port import TradeJournal
from market_intel.models import (
    CalendarEvent,
    ClientExtensions,
    PaperOrderRequest,
    PaperOrderResult,
    Side,
    sanitize_client_id,
)


class PaperRunResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    checkpoint: RunCheckpoint
    trade_check: TradeCheckResult
    decision: JournalDecision
    order: PaperOrderResult | None = None
    resumed: bool = False
    order_skipped_as_duplicate: bool = False


def _snapshots(result: TradeCheckResult) -> tuple[dict, dict]:
    signal = {
        "instrument": result.instrument,
        "bid": str(result.quote.bid),
        "ask": str(result.quote.ask),
        "equity": str(result.equity),
        "week_start_equity": str(result.week_start_equity),
        "agent_action": result.agent_decision.action.value,
        "risk_fraction": str(result.agent_decision.risk_fraction),
        "stop_pips": str(result.agent_decision.stop_pips),
    }
    intel = {
        "rationale": result.agent_decision.rationale,
        "confidence": result.agent_decision.confidence,
        "tool_calls": [call.model_dump() for call in result.agent_decision.tool_calls],
        "untrusted_inputs_seen": list(result.agent_decision.untrusted_inputs_seen),
        "calendar_available": result.calendar_available,
        "calendar_reason": result.calendar_reason,
        "overlay_reasons": list(result.safety.reasons),
        "overlay_allowed": result.safety.allowed,
        "overlay_overridden": result.safety.overridden,
    }
    return signal, intel


def run_journaled_paper_check(
    *,
    broker: BrokerAdapter,
    journal: TradeJournal,
    idempotency_key: str,
    instrument: str,
    now: datetime,
    week_start_equity: Decimal,
    pip_value_per_1000_units: Decimal,
    events: tuple[CalendarEvent, ...] | list[CalendarEvent] = (),
    untrusted_news: str = "",
    calendar: CalendarPort | None = None,
    place_order: bool = True,
    virtual_equity_cap: Decimal | None = None,
) -> PaperRunResult:
    """Run one paper check, journal it, and place a paper order at most once."""

    if broker.paper_mode is not True:
        raise RuntimeError("Journaled runs require a paper/practice broker.")

    existing = journal.get_run(idempotency_key)
    resumed = existing is not None
    run = journal.start_or_resume_run(
        idempotency_key=idempotency_key,
        now=now,
        instrument=instrument,
    )

    decision_key = f"{idempotency_key}:decision"
    stored_decision = journal.get_decision(decision_key)
    result = run_trade_check(
        broker=broker,
        instrument=instrument,
        now=now,
        events=events,
        week_start_equity=week_start_equity,
        pip_value_per_1000_units=pip_value_per_1000_units,
        untrusted_news=untrusted_news,
        calendar=calendar,
        virtual_equity_cap=virtual_equity_cap,
    )

    if stored_decision is None:
        signal, intel = _snapshots(result)
        stored_decision = journal.record_decision(
            JournalDecision(
                decision_id=str(uuid.uuid4()),
                run_id=run.run_id,
                idempotency_key=decision_key,
                instrument=result.instrument,
                agent_action=result.agent_decision.action,
                final_action=result.safety.final_action,
                allowed=result.safety.allowed,
                units=result.safety.units,
                overridden=result.safety.overridden,
                overlay_outcome=(
                    OverlayOutcome.ALLOWED if result.safety.allowed else OverlayOutcome.BLOCKED
                ),
                reasons=result.safety.reasons,
                signal_snapshot=signal,
                intel_snapshot=intel,
                equity=result.equity,
                week_start_equity=result.week_start_equity,
                created_at=now,
            )
        )
        journal.checkpoint(
            idempotency_key=idempotency_key,
            stage="decision_recorded",
            payload={"decision_id": stored_decision.decision_id},
            now=now,
        )

    order_result: PaperOrderResult | None = None
    skipped = False
    if place_order and stored_decision.allowed and stored_decision.units > 0:
        order_key = f"{idempotency_key}:order"
        existing_order = journal.get_order(order_key)
        if existing_order is not None:
            # Intent or fill already journaled: never call the broker again.
            skipped = True
            if existing_order.broker_order_id:
                order_result = PaperOrderResult(
                    order_id=existing_order.broker_order_id,
                    instrument=existing_order.instrument,
                    units=existing_order.units,
                    fill_price=existing_order.fill_price,
                    paper=True,
                    status="FILLED" if existing_order.fill_price is not None else "SUBMITTED",
                )
        else:
            intent = journal.record_order_intent(
                PaperOrderRecord(
                    order_row_id=str(uuid.uuid4()),
                    run_id=run.run_id,
                    decision_id=stored_decision.decision_id,
                    idempotency_key=order_key,
                    instrument=result.instrument,
                    units=result.safety.signed_units,
                    status=OrderIntentStatus.INTENT,
                    created_at=now,
                )
            )
            journal.checkpoint(
                idempotency_key=idempotency_key,
                stage="order_intent",
                payload={"order_idempotency_key": order_key},
                now=now,
            )
            # Intent is durable before the broker call. A crash after this point
            # resumes by skipping a second place_paper_order.
            order_result = broker.place_paper_order(
                PaperOrderRequest(
                    instrument=result.instrument,
                    units=result.safety.signed_units,
                    stop_pips=result.agent_decision.stop_pips,
                    client_extensions=ClientExtensions(
                        id=sanitize_client_id(order_key),
                        tag="market-intel",
                        comment=sanitize_client_id(idempotency_key),
                    ),
                )
            )
            journal.mark_order_submitted(
                idempotency_key=order_key,
                broker_order_id=order_result.order_id,
                fill_price=order_result.fill_price,
            )
            trade_key = f"{idempotency_key}:trade"
            journal.record_trade_entry(
                JournalTrade(
                    trade_id=str(uuid.uuid4()),
                    run_id=run.run_id,
                    decision_id=stored_decision.decision_id,
                    idempotency_key=trade_key,
                    instrument=result.instrument,
                    side=result.safety.final_action,
                    units=abs(result.safety.signed_units),
                    entry_price=order_result.fill_price,
                    entry_at=now,
                    stop_pips=result.agent_decision.stop_pips,
                    risk_amount=(
                        result.safety.sizing.risk_amount if result.safety.sizing else None
                    ),
                    status=TradeStatus.OPEN,
                )
            )
            journal.checkpoint(
                idempotency_key=idempotency_key,
                stage="order_recorded",
                payload={
                    "broker_order_id": order_result.order_id,
                    "intent_id": intent.order_row_id,
                },
                now=now,
            )

    completed = journal.complete_run(idempotency_key=idempotency_key, now=now)
    return PaperRunResult(
        checkpoint=completed,
        trade_check=result,
        decision=stored_decision,
        order=order_result,
        resumed=resumed,
        order_skipped_as_duplicate=skipped,
    )


def r_multiple_from_pnl(pnl: Decimal, risk_amount: Decimal) -> Decimal:
    if risk_amount <= 0:
        raise ValueError("risk_amount must be positive to compute an R-multiple.")
    return pnl / risk_amount
