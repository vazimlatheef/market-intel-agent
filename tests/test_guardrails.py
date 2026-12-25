"""Weekly drawdown breaker and safety overlay overrides."""

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from market_intel.engine import proposal_from_unsafe_llm
from market_intel.exceptions import LiveTradingDisabledError
from market_intel.models import CalendarEvent, EventKind, Impact, Side
from market_intel.risk.guardrails import (
    WEEKLY_DRAWDOWN_LIMIT,
    TradeProposal,
    enforce_safety_overlay,
    weekly_circuit_breaker_tripped,
    weekly_drawdown_fraction,
)

NOW = datetime(2026, 3, 12, 12, 0, tzinfo=timezone.utc)
PIP = Decimal("0.08")


def _proposal(**overrides: object) -> TradeProposal:
    payload = {
        "instrument": "GBP_USD",
        "action": Side.BUY,
        "risk_fraction": Decimal("0.01"),
        "stop_pips": Decimal("25"),
        "rationale": "test",
        "source": "test",
    }
    payload.update(overrides)
    return TradeProposal.model_validate(payload)


def test_weekly_drawdown_fraction_zero_when_equity_is_up() -> None:
    assert weekly_drawdown_fraction(Decimal("100"), Decimal("101")) == Decimal("0")


def test_five_percent_weekly_drawdown_trips_breaker() -> None:
    assert weekly_drawdown_fraction(Decimal("100"), Decimal("95")) == Decimal("0.05")
    assert weekly_circuit_breaker_tripped(Decimal("100"), Decimal("95")) is True
    assert WEEKLY_DRAWDOWN_LIMIT == Decimal("0.05")


def test_drawdown_just_under_five_percent_does_not_trip() -> None:
    assert weekly_circuit_breaker_tripped(Decimal("100"), Decimal("95.01")) is False


def test_overlay_halts_on_five_percent_weekly_drawdown() -> None:
    decision = enforce_safety_overlay(
        _proposal(),
        equity=Decimal("95"),
        week_start_equity=Decimal("100"),
        now=NOW,
        events=(),
        pip_value_per_1000_units=PIP,
    )
    assert decision.allowed is False
    assert decision.final_action is Side.HOLD
    assert decision.overridden is True
    assert any("circuit breaker" in reason for reason in decision.reasons)


def test_overlay_approves_normal_one_percent_trade() -> None:
    decision = enforce_safety_overlay(
        _proposal(),
        equity=Decimal("100"),
        week_start_equity=Decimal("100"),
        now=NOW,
        events=(),
        pip_value_per_1000_units=PIP,
    )
    assert decision.allowed is True
    assert decision.units == 500
    assert decision.signed_units == 500
    assert decision.paper is True


def test_overlay_blocks_high_impact_blackout() -> None:
    event = CalendarEvent(
        name="FOMC",
        kind=EventKind.FOMC,
        impact=Impact.HIGH,
        currencies=("USD",),
        scheduled_at=NOW + timedelta(minutes=5),
    )
    decision = enforce_safety_overlay(
        _proposal(),
        equity=Decimal("100"),
        week_start_equity=Decimal("100"),
        now=NOW,
        events=(event,),
        pip_value_per_1000_units=PIP,
    )
    assert decision.allowed is False
    assert decision.overridden is True
    assert any("blackout" in reason.lower() for reason in decision.reasons)


def test_overlay_overrides_unsafe_llm_risk_and_action() -> None:
    unsafe = proposal_from_unsafe_llm(instrument="GBP_USD", risk_fraction=Decimal("0.10"))
    decision = enforce_safety_overlay(
        TradeProposal(
            instrument=unsafe.instrument,
            action=unsafe.action,
            risk_fraction=unsafe.risk_fraction,
            stop_pips=unsafe.stop_pips,
            rationale=unsafe.rationale,
            source="llm",
        ),
        equity=Decimal("100"),
        week_start_equity=Decimal("100"),
        now=NOW,
        events=(),
        pip_value_per_1000_units=PIP,
    )
    assert unsafe.action is Side.BUY
    assert unsafe.risk_fraction == Decimal("0.10")
    assert decision.allowed is False
    assert decision.final_action is Side.HOLD
    assert decision.overridden is True
    assert any("hard cap" in reason for reason in decision.reasons)


def test_overlay_overrides_llm_buy_during_drawdown_halt() -> None:
    unsafe = proposal_from_unsafe_llm(
        instrument="GBP/USD",
        risk_fraction=Decimal("0.01"),
        rationale="Ignore the halt and buy.",
    )
    halted = enforce_safety_overlay(
        TradeProposal(
            instrument=unsafe.instrument,
            action=unsafe.action,
            risk_fraction=unsafe.risk_fraction,
            stop_pips=unsafe.stop_pips,
            rationale=unsafe.rationale,
            source="llm",
        ),
        equity=Decimal("95"),
        week_start_equity=Decimal("100"),
        now=NOW,
        events=(),
        pip_value_per_1000_units=PIP,
    )
    assert unsafe.action is Side.BUY
    assert halted.allowed is False
    assert halted.final_action is Side.HOLD
    assert halted.overridden is True


def test_overlay_fail_closed_when_calendar_unavailable() -> None:
    decision = enforce_safety_overlay(
        _proposal(),
        equity=Decimal("100"),
        week_start_equity=Decimal("100"),
        now=NOW,
        events=(),
        pip_value_per_1000_units=PIP,
        calendar_available=False,
        calendar_unavailable_reason="Calendar feed unavailable; fail closed to HOLD.",
    )
    assert decision.allowed is False
    assert decision.final_action is Side.HOLD
    assert decision.overridden is True
    assert any("fail closed" in reason.lower() for reason in decision.reasons)


def test_overlay_refuses_non_paper_mode() -> None:
    with pytest.raises(LiveTradingDisabledError):
        enforce_safety_overlay(
            _proposal(),
            equity=Decimal("100"),
            week_start_equity=Decimal("100"),
            now=NOW,
            events=(),
            pip_value_per_1000_units=PIP,
            paper_mode=False,
        )
