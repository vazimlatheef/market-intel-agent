"""Economic-calendar port.

The overlay never talks HTTP. It consumes a `CalendarFetchResult` so an
unreachable or malformed feed can fail closed instead of looking like a
quiet calendar.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Protocol, runtime_checkable

from pydantic import Field

from market_intel.models import CalendarEvent, FrozenModel


class CalendarFeedStatus(str, Enum):
    OK = "OK"
    DEGRADED = "DEGRADED"
    UNAVAILABLE = "UNAVAILABLE"


class CalendarFetchResult(FrozenModel):
    """Validated calendar snapshot plus fail-safe flags."""

    events: tuple[CalendarEvent, ...] = ()
    status: CalendarFeedStatus
    fail_closed: bool
    reason: str = ""
    cached: bool = False
    attempts: int = Field(default=1, ge=0)

    @property
    def available(self) -> bool:
        return self.fail_closed is False and self.status is CalendarFeedStatus.OK


def ok_result(
    events: tuple[CalendarEvent, ...] | list[CalendarEvent],
    *,
    cached: bool = False,
    attempts: int = 1,
) -> CalendarFetchResult:
    return CalendarFetchResult(
        events=tuple(events),
        status=CalendarFeedStatus.OK,
        fail_closed=False,
        reason="",
        cached=cached,
        attempts=attempts,
    )


def fail_closed_result(
    *,
    status: CalendarFeedStatus,
    reason: str,
    attempts: int = 1,
) -> CalendarFetchResult:
    if status is CalendarFeedStatus.OK:
        raise ValueError("fail-closed results cannot have status OK.")
    return CalendarFetchResult(
        events=(),
        status=status,
        fail_closed=True,
        reason=reason,
        cached=False,
        attempts=attempts,
    )


@runtime_checkable
class CalendarPort(Protocol):
    """Read-only economic calendar. Implementations must never place orders."""

    def fetch_events(
        self,
        *,
        start: datetime,
        end: datetime,
        instrument: str | None = None,
    ) -> CalendarFetchResult:
        """Return events in `[start, end]`, or a fail-closed degraded result."""


class StaticCalendar:
    """In-process calendar used by the offline demo and unit tests."""

    def __init__(
        self,
        events: tuple[CalendarEvent, ...] | list[CalendarEvent] = (),
        *,
        fail_closed: bool = False,
        reason: str = "",
        status: CalendarFeedStatus | None = None,
    ) -> None:
        self._events = tuple(events)
        self._fail_closed = fail_closed
        self._reason = reason
        self._status = status or (
            CalendarFeedStatus.UNAVAILABLE if fail_closed else CalendarFeedStatus.OK
        )

    def fetch_events(
        self,
        *,
        start: datetime,
        end: datetime,
        instrument: str | None = None,
    ) -> CalendarFetchResult:
        del instrument
        if start.tzinfo is None or end.tzinfo is None:
            raise ValueError("Calendar fetch bounds must be timezone-aware.")
        if self._fail_closed:
            return fail_closed_result(status=self._status, reason=self._reason or "Static calendar fail-closed.")
        in_window = tuple(
            event for event in self._events if start <= event.scheduled_at <= end
        )
        return ok_result(in_window)
