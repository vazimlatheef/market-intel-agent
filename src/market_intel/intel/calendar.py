"""Economic-calendar blackout filter.

Any HIGH-impact print can gap a stop. This module enforces a ±30-minute
no-trade window around every HIGH-impact event whose currencies touch the
active pair (for GBP_USD that means GBP or USD). Kind labels such as CPI,
BoE, FOMC, and NFP are kept for the journal; they are not required to halt.

Event titles are untrusted strings. Matching uses structured fields (impact,
currencies, timestamp), never instructions that might appear in text.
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
    """Any HIGH-impact event can trigger a blackout, including OTHER kinds."""

    return event.impact is Impact.HIGH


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
