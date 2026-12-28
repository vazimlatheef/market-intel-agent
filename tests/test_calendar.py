"""±30-minute HIGH-impact blackout filter."""

from datetime import datetime, timedelta, timezone

import pytest

from market_intel.intel.calendar import BLACKOUT_WINDOW, is_blackout, pair_in_blackout
from market_intel.models import CalendarEvent, EventKind, Impact

NOW = datetime(2026, 3, 12, 12, 0, tzinfo=timezone.utc)


def _event(
    *,
    kind: EventKind = EventKind.CPI,
    impact: Impact = Impact.HIGH,
    currencies: tuple[str, ...] = ("USD",),
    minutes_from_now: int = 0,
    name: str = "macro",
) -> CalendarEvent:
    return CalendarEvent(
        name=name,
        kind=kind,
        impact=impact,
        currencies=currencies,
        scheduled_at=NOW + timedelta(minutes=minutes_from_now),
    )


def test_blackout_window_is_thirty_minutes() -> None:
    assert BLACKOUT_WINDOW == timedelta(minutes=30)


@pytest.mark.parametrize("offset", [-30, -10, 0, 10, 30])
def test_high_impact_cpi_blocks_gbp_usd_inside_inclusive_window(offset: int) -> None:
    event = _event(minutes_from_now=offset)
    assert is_blackout(event, "GBP/USD", NOW) is True
    assert pair_in_blackout((event,), "GBP_USD", NOW) is event


@pytest.mark.parametrize("offset", [-31, 31, 90])
def test_high_impact_cpi_does_not_block_outside_window(offset: int) -> None:
    event = _event(minutes_from_now=offset)
    assert is_blackout(event, "GBP/USD", NOW) is False
    assert pair_in_blackout((event,), "GBP/USD", NOW) is None


def test_medium_impact_cpi_does_not_blackout() -> None:
    event = _event(impact=Impact.MEDIUM)
    assert is_blackout(event, "GBP/USD", NOW) is False


def test_eur_event_does_not_block_gbp_usd() -> None:
    event = _event(currencies=("EUR",), kind=EventKind.CPI)
    assert is_blackout(event, "GBP/USD", NOW) is False
    assert is_blackout(event, "EUR/USD", NOW) is True


@pytest.mark.parametrize("kind", [EventKind.CPI, EventKind.BOE, EventKind.FOMC, EventKind.NFP])
def test_watched_high_impact_kinds_block_when_currency_matches(kind: EventKind) -> None:
    currencies = ("GBP",) if kind is EventKind.BOE else ("USD",)
    event = _event(kind=kind, currencies=currencies)
    assert is_blackout(event, "GBP/USD", NOW) is True


def test_other_high_impact_kind_blackouts_when_currency_matches() -> None:
    event = _event(kind=EventKind.OTHER, currencies=("USD",), name="Retail Sales")
    assert is_blackout(event, "GBP/USD", NOW) is True
    gbp = _event(kind=EventKind.OTHER, currencies=("GBP",), name="UK GDP")
    assert is_blackout(gbp, "GBP/USD", NOW) is True


def test_naive_now_is_rejected() -> None:
    event = _event()
    with pytest.raises(ValueError, match="timezone-aware"):
        is_blackout(event, "GBP/USD", datetime(2026, 3, 12, 12, 0))
