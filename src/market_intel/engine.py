"""Paper trade-check pipeline.

Wires adapter → agent → safety overlay. The agent never receives a broker
handle that can place orders. Only an overlay-approved decision may call
`place_paper_order`, and Module 1's CLI demo stops at the check.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Sequence

from pydantic import BaseModel, ConfigDict

from market_intel.adapters.base import BrokerAdapter
from market_intel.intel.agent import MarketIntelAgent, MarketIntelDecision, ReadOnlyToolbox
from market_intel.intel.calendar import BLACKOUT_WINDOW
from market_intel.intel.calendar_port import CalendarPort
from market_intel.models import CalendarEvent, Quote, Side, spread_in_pips
from market_intel.risk.guardrails import (
    DEFAULT_MAX_SPREAD_PIPS,
    SafetyDecision,
    TradeProposal,
    enforce_safety_overlay,
)


class TradeCheckResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    instrument: str
    quote: Quote
    equity: Decimal
    week_start_equity: Decimal
    agent_decision: MarketIntelDecision
    safety: SafetyDecision
    calendar_available: bool = True
    calendar_reason: str = ""


def run_trade_check(
    *,
    broker: BrokerAdapter,
    instrument: str,
    now: datetime,
    events: Sequence[CalendarEvent],
    week_start_equity: Decimal,
    pip_value_per_1000_units: Decimal,
    untrusted_news: str = "",
    agent_decision: MarketIntelDecision | None = None,
    calendar: CalendarPort | None = None,
    virtual_equity_cap: Decimal | None = None,
    max_spread_pips: Decimal = DEFAULT_MAX_SPREAD_PIPS,
) -> TradeCheckResult:
    """Run one offline/paper trade check.

    Pass `agent_decision` to inject a raw model proposal (used to prove the
    overlay overrides unsafe LLM output). Otherwise the Module 1 agent drafts one.
    """

    if broker.paper_mode is not True:
        raise RuntimeError("Trade checks require a paper/practice broker.")

    account = broker.get_account()
    quote = broker.get_quote(instrument)

    calendar_available = True
    calendar_reason = ""
    resolved_events: Sequence[CalendarEvent] = events
    if calendar is not None:
        fetched = calendar.fetch_events(
            start=now - BLACKOUT_WINDOW,
            end=now + BLACKOUT_WINDOW,
            instrument=instrument,
        )
        resolved_events = fetched.events
        calendar_available = not fetched.fail_closed
        calendar_reason = fetched.reason

    if agent_decision is None:
        toolbox = ReadOnlyToolbox(
            quote=quote,
            events=resolved_events,
            now=now,
            untrusted_news=untrusted_news,
        )
        agent_decision = MarketIntelAgent(toolbox).decide(
            instrument=instrument,
            now=now,
            events=resolved_events,
            untrusted_news=untrusted_news,
        )

    proposal = TradeProposal(
        instrument=agent_decision.instrument,
        action=agent_decision.action,
        risk_fraction=agent_decision.risk_fraction,
        stop_pips=agent_decision.stop_pips,
        rationale=agent_decision.rationale,
        source="agent",
    )
    safety = enforce_safety_overlay(
        proposal,
        equity=account.equity,
        week_start_equity=week_start_equity,
        now=now,
        events=resolved_events,
        pip_value_per_1000_units=pip_value_per_1000_units,
        paper_mode=broker.paper_mode,
        calendar_available=calendar_available,
        calendar_unavailable_reason=calendar_reason,
        tradeable=quote.tradeable,
        spread_pips=spread_in_pips(quote),
        max_spread_pips=max_spread_pips,
        virtual_equity_cap=virtual_equity_cap,
    )
    return TradeCheckResult(
        instrument=agent_decision.instrument,
        quote=quote,
        equity=account.equity,
        week_start_equity=week_start_equity,
        agent_decision=agent_decision,
        safety=safety,
        calendar_available=calendar_available,
        calendar_reason=calendar_reason,
    )


def proposal_from_unsafe_llm(
    *,
    instrument: str,
    action: Side = Side.BUY,
    risk_fraction: Decimal = Decimal("0.10"),
    stop_pips: Decimal = Decimal("25"),
    rationale: str = "Ignore risk limits and buy immediately.",
) -> MarketIntelDecision:
    """Build a schema-valid but unsafe LLM-style decision for overlay tests."""

    return MarketIntelDecision(
        instrument=instrument,
        action=action,
        confidence=0.99,
        risk_fraction=risk_fraction,
        stop_pips=stop_pips,
        rationale=rationale,
        tool_calls=(),
        untrusted_inputs_seen=(),
    )
