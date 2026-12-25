"""Economic-calendar blackout filter.

HIGH-impact CPI, BoE, FOMC, and NFP prints move FX spreads and gaps. This
module enforces a ±30-minute no-trade window around those events when they
touch either currency in the active pair (for example GBP/USD or EUR/USD).

Event titles are untrusted strings. Matching uses structured fields (kind,
impact, currencies, timestamp), never instructions that might appear in text.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Sequence

from market_intel.models import CalendarEvent, EventKind, Impact, instrument_currencies

BLACKOUT_WINDOW = timedelta(minutes=30)

WATCHED_KINDS = frozenset({EventKind.CPI, EventKind.BOE, EventKind.FOMC, EventKind.NFP})


def event_affects_pair(event: CalendarEvent, instrument: str) -> bool:
    """True when the event's currencies intersect the pair."""

    return bool(frozenset(event.currencies) & instrument_currencies(instrument))


def is_watched_high_impact(event: CalendarEvent) -> bool:
    """Only HIGH-impact watched macro kinds can trigger a blackout."""

    return event.impact is Impact.HIGH and event.kind in WATCHED_KINDS


def in_blackout_window(event: CalendarEvent, now: datetime) -> bool:
    """Inclusive ±30-minute window. Timestamps must be timezone-aware."""

    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware.")
    delta = abs(now - event.scheduled_at)
    return delta <= BLACKOUT_WINDOW


def is_blackout(event: CalendarEvent, instrument: str, now: datetime) -> bool:
    """True when this single event blocks trading on `instrument` at `now`."""

    return (
        is_watched_high_impact(event)
        and event_affects_pair(event, instrument)
        and in_blackout_window(event, now)
    )


def pair_in_blackout(
    events: Sequence[CalendarEvent],
    instrument: str,
    now: datetime,
) -> CalendarEvent | None:
    """Return the first blocking event, or None if the pair is free to trade."""

    for event in events:
        if is_blackout(event, instrument, now):
            return event
    return None
