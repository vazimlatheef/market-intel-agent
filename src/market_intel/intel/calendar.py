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
from decimal import Decimal
from typing import Sequence

from market_intel.models import CalendarEvent, EventKind, FrozenModel, Impact, instrument_currencies

BLACKOUT_WINDOW = timedelta(minutes=30)
NEWS_TAG_LOOKAROUND = timedelta(days=7)
FIFTEEN_MINUTE_WINDOW = timedelta(minutes=15)

WATCHED_KINDS = frozenset({EventKind.CPI, EventKind.BOE, EventKind.FOMC, EventKind.NFP})


def event_affects_pair(event: CalendarEvent, instrument: str) -> bool:
    """True when the event's currencies intersect the pair."""

    return bool(frozenset(event.currencies) & instrument_currencies(instrument))


def is_watched_high_impact(event: CalendarEvent) -> bool:
    """Any HIGH-impact event can trigger a blackout, including OTHER kinds."""

    return event.impact is Impact.HIGH


def in_blackout_window(
    event: CalendarEvent,
    now: datetime,
    *,
    window: timedelta = BLACKOUT_WINDOW,
) -> bool:
    """Inclusive blackout window. Default remains ±30 minutes."""

    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware.")
    delta = abs(now - event.scheduled_at)
    return delta <= window


def is_blackout(
    event: CalendarEvent,
    instrument: str,
    now: datetime,
    *,
    window: timedelta = BLACKOUT_WINDOW,
) -> bool:
    """True when this single event blocks trading on `instrument` at `now`."""

    return (
        is_watched_high_impact(event)
        and event_affects_pair(event, instrument)
        and in_blackout_window(event, now, window=window)
    )


def pair_in_blackout(
    events: Sequence[CalendarEvent],
    instrument: str,
    now: datetime,
    *,
    window: timedelta = BLACKOUT_WINDOW,
) -> CalendarEvent | None:
    """Return the first blocking event, or None if the pair is free to trade."""

    for event in events:
        if is_blackout(event, instrument, now, window=window):
            return event
    return None


class NewsProximity(FrozenModel):
    """Minutes to the nearest HIGH-impact GBP/USD event, plus ±30/±15 tags."""

    minutes_to_nearest_news: Decimal | None = None
    in_news_blackout_30m: bool | None = None
    in_news_blackout_15m: bool | None = None


def news_proximity(
    events: Sequence[CalendarEvent],
    instrument: str,
    now: datetime,
) -> NewsProximity:
    """Tag news distance without changing the default ±30-minute halt."""

    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware.")
    nearest: timedelta | None = None
    for event in events:
        if not is_watched_high_impact(event) or not event_affects_pair(event, instrument):
            continue
        delta = abs(now - event.scheduled_at)
        if nearest is None or delta < nearest:
            nearest = delta
    if nearest is None:
        return NewsProximity()
    minutes = (Decimal(str(nearest.total_seconds())) / Decimal("60")).quantize(Decimal("0.01"))
    return NewsProximity(
        minutes_to_nearest_news=minutes,
        in_news_blackout_30m=nearest <= BLACKOUT_WINDOW,
        in_news_blackout_15m=nearest <= FIFTEEN_MINUTE_WINDOW,
    )
