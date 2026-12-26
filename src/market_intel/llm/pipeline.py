"""LLM intel → safety overlay → idempotent SQLite journal.

This is the Module 3 paper pipeline. TradingView alerts and the CLI `intel`
command both enter here. The overlay remains deterministic and non-overridable.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict

from market_intel.adapters.base import BrokerAdapter
from market_intel.engine import TradeCheckResult, run_trade_check
from market_intel.intel.agent import ReadOnlyToolbox
from market_intel.intel.calendar import BLACKOUT_WINDOW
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
from market_intel.llm.runner import LLMIntelRunner
from market_intel.models import (
    CalendarEvent,
    ClientExtensions,
    PaperOrderRequest,
    PaperOrderResult,
    sanitize_client_id,
)
from market_intel.observability.models import RunTrace
from market_intel.observability.redact import redact_payload
from market_intel.observability.store import SqliteTraceStore
from market_intel.prompts.registry import get_prompt


class IntelPipelineResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    checkpoint: RunCheckpoint
    trade_check: TradeCheckResult
    decision: JournalDecision
    trace: RunTrace
    order: PaperOrderResult | None = None
    resumed: bool = False
    order_skipped_as_duplicate: bool = False


def _journal_snapshot(journal: TradeJournal) -> dict:
    rows = []
    for decision in journal.list_decisions()[-5:]:
        rows.append(
            {
                "instrument": decision.instrument,
                "final_action": decision.final_action.value,
                "allowed": decision.allowed,
                "units": decision.units,
            }
        )
    return {"recent_decisions": rows}


def run_llm_journaled_paper_check(
    *,
    broker: BrokerAdapter,
    journal: TradeJournal,
    runner: LLMIntelRunner,
    idempotency_key: str,
    instrument: str,
    now: datetime,
    week_start_equity: Decimal,
    pip_value_per_1000_units: Decimal,
    events: tuple[CalendarEvent, ...] | list[CalendarEvent] = (),
    untrusted_news: str = "",
    alert_context: str = "",
    calendar: CalendarPort | None = None,
    trace_store: SqliteTraceStore | None = None,
    place_order: bool = True,
    extra_secrets: tuple[str, ...] = (),
    virtual_equity_cap: Decimal | None = None,
) -> IntelPipelineResult:
    """Run the LLM loop, overlay, journal, and optional paper order."""

    if broker.paper_mode is not True:
        raise RuntimeError("LLM paper runs require a paper/practice broker.")

    existing = journal.get_run(idempotency_key)
    resumed = existing is not None
    run = journal.start_or_resume_run(
        idempotency_key=idempotency_key,
        now=now,
        instrument=instrument,
    )

    quote = broker.get_quote(instrument)
    calendar_available = True
    calendar_reason = ""
    resolved_events: tuple[CalendarEvent, ...] | list[CalendarEvent] = events
    if calendar is not None:
        fetched = calendar.fetch_events(
            start=now - BLACKOUT_WINDOW,
            end=now + BLACKOUT_WINDOW,
            instrument=instrument,
        )
        resolved_events = fetched.events
        calendar_available = not fetched.fail_closed
        calendar_reason = fetched.reason

    toolbox = ReadOnlyToolbox(
        quote=quote,
        events=resolved_events,
        now=now,
        untrusted_news=untrusted_news,
        journal_snapshot=_journal_snapshot(journal),
    )
    runner.bind_toolbox(toolbox)

    agent_decision, trace = runner.decide(
        instrument=instrument,
        now=now,
        events=resolved_events,
        untrusted_news=untrusted_news,
        alert_context=alert_context,
        run_id=run.run_id,
    )

    result = run_trade_check(
        broker=broker,
        instrument=instrument,
        now=now,
        events=resolved_events if calendar is None else (),
        week_start_equity=week_start_equity,
        pip_value_per_1000_units=pip_value_per_1000_units,
        untrusted_news=untrusted_news,
        agent_decision=agent_decision,
        calendar=calendar,
        virtual_equity_cap=virtual_equity_cap,
    )
    # Preserve calendar fail-closed flags from the pre-fetch when calendar is used.
    if calendar is not None:
        result = result.model_copy(
            update={
                "calendar_available": calendar_available and result.calendar_available,
                "calendar_reason": result.calendar_reason or calendar_reason,
            }
        )

    prompt = runner.prompt or get_prompt()
    safety_label = (
        f"{'ALLOWED' if result.safety.allowed else 'HOLD'}:"
        f"{result.safety.final_action.value}:{result.safety.units}"
    )
    trace = trace.model_copy(update={"safety_decision": safety_label})
    if trace_store is not None:
        trace = trace_store.record_run(trace)

    decision_key = f"{idempotency_key}:decision"
    stored_decision = journal.get_decision(decision_key)
    if stored_decision is None:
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
        intel = redact_payload(
            {
                "rationale": result.agent_decision.rationale,
                "confidence": result.agent_decision.confidence,
                "tool_calls": [call.model_dump() for call in result.agent_decision.tool_calls],
                "untrusted_inputs_seen": list(result.agent_decision.untrusted_inputs_seen),
                "calendar_available": result.calendar_available,
                "calendar_reason": result.calendar_reason,
                "overlay_reasons": list(result.safety.reasons),
                "overlay_allowed": result.safety.allowed,
                "overlay_overridden": result.safety.overridden,
                "prompt_id": prompt.prompt_id,
                "prompt_version": prompt.version,
                "prompt_hash": prompt.content_hash,
                "model": trace.model,
                "fallback_used": trace.fallback_used,
                "estimated_cost_usd": str(trace.estimated_cost_usd),
                "aborted": trace.aborted,
            },
            extra_secrets=extra_secrets,
        )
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
                prompt_id=prompt.prompt_id,
                prompt_version=prompt.version,
                prompt_hash=prompt.content_hash,
            )
        )
        journal.checkpoint(
            idempotency_key=idempotency_key,
            stage="decision_recorded",
            payload={
                "decision_id": stored_decision.decision_id,
                "prompt_id": prompt.prompt_id,
                "prompt_version": prompt.version,
                "prompt_hash": prompt.content_hash,
            },
            now=now,
        )

    order_result: PaperOrderResult | None = None
    skipped = False
    if place_order and stored_decision.allowed and stored_decision.units > 0:
        order_key = f"{idempotency_key}:order"
        existing_order = journal.get_order(order_key)
        if existing_order is not None:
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
            journal.record_trade_entry(
                JournalTrade(
                    trade_id=str(uuid.uuid4()),
                    run_id=run.run_id,
                    decision_id=stored_decision.decision_id,
                    idempotency_key=f"{idempotency_key}:trade",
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
    return IntelPipelineResult(
        checkpoint=completed,
        trade_check=result,
        decision=stored_decision,
        trace=trace,
        order=order_result,
        resumed=resumed,
        order_skipped_as_duplicate=skipped,
    )
