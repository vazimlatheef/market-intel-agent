"""Hard safety overlay.

The intel agent (or any future LLM) may propose a trade. This module is the
only gate that can approve one. It applies, in order:

1. Paper-mode assertion
2. 5% weekly drawdown circuit breaker
3. HIGH-impact calendar blackout
4. Market-open (`tradeable`) and max-spread execution guards
5. Risk-fraction hard cap and deterministic position sizing
   (optional virtual equity cap for practice-account learning)

Unsafe model output is overridden to HOLD. The overlay never asks the model
for permission and never lets the model place an order.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal
from typing import Sequence

from pydantic import BaseModel, ConfigDict, Field

from market_intel.exceptions import LiveTradingDisabledError, RiskLimitError
from market_intel.intel.calendar import BLACKOUT_WINDOW, pair_in_blackout
from market_intel.models import CalendarEvent, Side
from market_intel.risk.sizing import (
    DEFAULT_RISK_FRACTION,
    MAX_RISK_FRACTION,
    PositionSize,
    size_position,
)

WEEKLY_DRAWDOWN_LIMIT = Decimal("0.05")
DEFAULT_MAX_SPREAD_PIPS = Decimal("3.0")


class TradeProposal(BaseModel):
    """What the agent/LLM would like to do. Advisory only."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    instrument: str
    action: Side
    risk_fraction: Decimal = Field(default=DEFAULT_RISK_FRACTION)
    stop_pips: Decimal
    rationale: str = ""
    source: str = "agent"


class SafetyDecision(BaseModel):
    """What the deterministic overlay actually allows."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    allowed: bool
    final_action: Side
    units: int = Field(ge=0)
    signed_units: int
    reasons: tuple[str, ...]
    overridden: bool
    sizing: PositionSize | None = None
    paper: bool = True


def weekly_drawdown_fraction(week_start_equity: Decimal, current_equity: Decimal) -> Decimal:
    """Peak-to-current weekly loss as a fraction of week-start equity.

    A rise in equity is zero drawdown. Non-positive week-start equity is unsafe
    and fails closed.
    """

    week_start_equity = Decimal(week_start_equity)
    current_equity = Decimal(current_equity)
    if week_start_equity <= 0:
        raise RiskLimitError("week_start_equity must be positive.")
    if current_equity >= week_start_equity:
        return Decimal("0")
    return (week_start_equity - current_equity) / week_start_equity


def weekly_circuit_breaker_tripped(
    week_start_equity: Decimal,
    current_equity: Decimal,
    *,
    limit: Decimal = WEEKLY_DRAWDOWN_LIMIT,
) -> bool:
    """True when weekly drawdown is greater than or equal to 5%."""

    return weekly_drawdown_fraction(week_start_equity, current_equity) >= limit


def _hold(
    *,
    reasons: list[str],
    overridden: bool,
    sizing: PositionSize | None = None,
) -> SafetyDecision:
    return SafetyDecision(
        allowed=False,
        final_action=Side.HOLD,
        units=0,
        signed_units=0,
        reasons=tuple(reasons),
        overridden=overridden,
        sizing=sizing,
        paper=True,
    )


def effective_sizing_equity(
    broker_equity: Decimal,
    virtual_equity_cap: Decimal | None = None,
) -> Decimal:
    """Cap practice-account equity so demo balances cannot inflate size."""

    broker_equity = Decimal(broker_equity)
    if virtual_equity_cap is None:
        return broker_equity
    cap = Decimal(virtual_equity_cap)
    if cap <= 0:
        raise RiskLimitError(f"virtual_equity_cap must be positive, got {cap}.")
    return min(broker_equity, cap)


def enforce_safety_overlay(
    proposal: TradeProposal,
    *,
    equity: Decimal,
    week_start_equity: Decimal,
    now: datetime,
    events: Sequence[CalendarEvent],
    pip_value_per_1000_units: Decimal,
    paper_mode: bool = True,
    calendar_available: bool = True,
    calendar_unavailable_reason: str = "",
    tradeable: bool = True,
    spread_pips: Decimal | None = None,
    max_spread_pips: Decimal | None = DEFAULT_MAX_SPREAD_PIPS,
    virtual_equity_cap: Decimal | None = None,
    weekly_drawdown_limit: Decimal | None = WEEKLY_DRAWDOWN_LIMIT,
    news_blackout_minutes: int | None = 30,
) -> SafetyDecision:
    """Override any proposal that violates paper, drawdown, calendar, or risk rules."""

    if paper_mode is not True:
        raise LiveTradingDisabledError("Safety overlay refuses non-paper mode.")

    reasons: list[str] = []
    wanted_trade = proposal.action in {Side.BUY, Side.SELL}

    if calendar_available is not True:
        reasons.append(
            calendar_unavailable_reason
            or (
                "Calendar feed unavailable or malformed; fail closed to HOLD so a "
                "HIGH-impact blackout cannot be bypassed."
            )
        )
        return _hold(reasons=reasons, overridden=wanted_trade)

    if weekly_drawdown_limit is not None and weekly_circuit_breaker_tripped(
        week_start_equity,
        equity,
        limit=Decimal(weekly_drawdown_limit),
    ):
        dd = weekly_drawdown_fraction(week_start_equity, equity)
        reasons.append(
            f"Weekly drawdown circuit breaker: {dd:.2%} loss meets or exceeds "
            f"the {Decimal(weekly_drawdown_limit):.0%} halt."
        )
        return _hold(reasons=reasons, overridden=wanted_trade)

    if news_blackout_minutes is not None and int(news_blackout_minutes) > 0:
        window = (
            BLACKOUT_WINDOW
            if int(news_blackout_minutes) == 30
            else timedelta(minutes=int(news_blackout_minutes))
        )
        blocking = pair_in_blackout(events, proposal.instrument, now, window=window)
        if blocking is not None:
            minutes = int(news_blackout_minutes)
            window_label = "±30-minute" if minutes == 30 else f"±{minutes}-minute"
            reasons.append(
                f"HIGH-impact {blocking.kind.value} blackout "
                f"({blocking.name}) is inside the {window_label} no-trade window."
            )
            return _hold(reasons=reasons, overridden=wanted_trade)

    if wanted_trade and tradeable is not True:
        reasons.append(
            "Market-open guard: instrument is not tradeable "
            "(weekend, holiday, or session close); entry blocked."
        )
        return _hold(reasons=reasons, overridden=True)

    if wanted_trade and spread_pips is not None and max_spread_pips is not None:
        live_spread = Decimal(spread_pips)
        cap = Decimal(max_spread_pips)
        if cap <= 0:
            reasons.append("Max spread cap is not positive; fail closed to HOLD.")
            return _hold(reasons=reasons, overridden=True)
        if live_spread > cap:
            reasons.append(
                f"Max spread guard: live spread {live_spread} pips exceeds "
                f"the {cap} pip cap; entry blocked."
            )
            return _hold(reasons=reasons, overridden=True)

    if proposal.action is Side.HOLD:
        reasons.append("Proposal is HOLD; overlay keeps the book flat.")
        return _hold(reasons=reasons, overridden=False)

    risk_fraction = Decimal(proposal.risk_fraction)
    if risk_fraction > MAX_RISK_FRACTION:
        reasons.append(
            f"Requested risk {risk_fraction} exceeds the {MAX_RISK_FRACTION} hard cap; "
            "proposal overridden to HOLD."
        )
        return _hold(reasons=reasons, overridden=True)
    if risk_fraction <= 0:
        reasons.append("Requested risk fraction is not positive; overridden to HOLD.")
        return _hold(reasons=reasons, overridden=True)

    try:
        sizing_equity = effective_sizing_equity(Decimal(equity), virtual_equity_cap)
        sizing = size_position(
            equity=sizing_equity,
            stop_pips=Decimal(proposal.stop_pips),
            pip_value_per_1000_units=Decimal(pip_value_per_1000_units),
            risk_fraction=risk_fraction,
        )
    except RiskLimitError as exc:
        reasons.append(f"Sizing rejected the proposal: {exc}")
        return _hold(reasons=reasons, overridden=True)

    if sizing.units <= 0:
        reasons.append("Sized units floored to zero; trade skipped to stay inside risk.")
        return _hold(reasons=reasons, overridden=True, sizing=sizing)

    signed = sizing.units if proposal.action is Side.BUY else -sizing.units
    cap_note = ""
    if virtual_equity_cap is not None:
        cap_note = (
            f" Virtual equity cap {Decimal(virtual_equity_cap)} applied; "
            f"effective equity {sizing.equity}."
        )
    reasons.append(
        f"Overlay approved paper {proposal.action.value} of {sizing.units} units "
        f"risking {sizing.risk_amount} ({sizing.risk_fraction:.0%} of equity)."
        f"{cap_note}"
    )
    return SafetyDecision(
        allowed=True,
        final_action=proposal.action,
        units=sizing.units,
        signed_units=signed,
        reasons=tuple(reasons),
        overridden=False,
        sizing=sizing,
        paper=True,
    )
