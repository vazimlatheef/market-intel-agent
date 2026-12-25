"""Resilient httpx economic-calendar client.

Harness properties:
- strict connect/read timeouts
- bounded retries with exponential backoff and jitter on 429, 5xx, and timeouts
- TTL cache so identical windows are not re-fetched
- Pydantic v2 validation of every payload
- fail-closed degraded mode: an outage never looks like an empty, tradeable calendar
"""

from __future__ import annotations

import random
import time
from datetime import datetime
from typing import Any, Callable

import httpx
from pydantic import Field, ValidationError, field_validator

from market_intel.exceptions import LiveTradingDisabledError, SchemaValidationError
from market_intel.intel.calendar_port import (
    CalendarFeedStatus,
    CalendarFetchResult,
    fail_closed_result,
    ok_result,
)
from market_intel.models import CalendarEvent, EventKind, FrozenModel, Impact

DEFAULT_CALENDAR_URL = "https://calendar.market-intel.invalid/v1/events"
LIVE_HOST_MARKERS = (
    "api-fxtrade.oanda.com",
    "fxtrade.oanda.com",
    "api.alpaca.markets",
)
TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
DEFAULT_CONNECT_TIMEOUT = 2.0
DEFAULT_READ_TIMEOUT = 5.0
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_BASE = 0.05
DEFAULT_BACKOFF_CAP = 1.0
DEFAULT_TTL_SECONDS = 60.0


class CalendarEventPayload(FrozenModel):
    """One untrusted calendar row after schema validation."""

    name: str
    kind: EventKind
    impact: Impact
    currencies: tuple[str, ...]
    scheduled_at: datetime

    @field_validator("currencies")
    @classmethod
    def _uppercase_ccy(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("Calendar events must name at least one currency.")
        return tuple(code.upper() for code in value)

    @field_validator("scheduled_at")
    @classmethod
    def _aware_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("Calendar timestamps must be timezone-aware.")
        return value

    def to_event(self) -> CalendarEvent:
        return CalendarEvent(
            name=self.name,
            kind=self.kind,
            impact=self.impact,
            currencies=self.currencies,
            scheduled_at=self.scheduled_at,
        )


class CalendarFeedPayload(FrozenModel):
    """Top-level calendar API payload. Extra keys are rejected."""

    events: tuple[CalendarEventPayload, ...] = Field(default_factory=tuple)


def _reject_live_url(url: str) -> None:
    lowered = url.lower()
    if any(marker in lowered for marker in LIVE_HOST_MARKERS):
        raise LiveTradingDisabledError(
            "Calendar client refuses live broker hosts. Paper/practice mode only."
        )


def parse_calendar_payload(payload: Any) -> tuple[CalendarEvent, ...]:
    """Validate a raw JSON object into CalendarEvent rows."""

    try:
        feed = CalendarFeedPayload.model_validate(payload)
    except ValidationError as exc:
        raise SchemaValidationError(f"Calendar payload failed schema validation: {exc}") from exc
    return tuple(item.to_event() for item in feed.events)


class ResilientCalendarClient:
    """httpx CalendarPort with retries, TTL cache, and fail-closed errors."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_CALENDAR_URL,
        transport: httpx.BaseTransport | None = None,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        read_timeout: float = DEFAULT_READ_TIMEOUT,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        backoff_base: float = DEFAULT_BACKOFF_BASE,
        backoff_cap: float = DEFAULT_BACKOFF_CAP,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        sleep: Callable[[float], None] | None = None,
        rng: random.Random | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        _reject_live_url(base_url)
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")
        self._base_url = base_url
        self._max_attempts = max_attempts
        self._backoff_base = backoff_base
        self._backoff_cap = backoff_cap
        self._ttl_seconds = ttl_seconds
        self._sleep = sleep or time.sleep
        self._rng = rng or random.Random()
        self._clock = clock or time.monotonic
        self._cache: dict[str, tuple[float, CalendarFetchResult]] = {}
        timeout = httpx.Timeout(
            connect=connect_timeout,
            read=read_timeout,
            write=read_timeout,
            pool=connect_timeout,
        )
        self._timeout = timeout
        self._client = httpx.Client(
            timeout=timeout,
            transport=transport,
            headers={"Accept": "application/json"},
        )

    @property
    def timeout(self) -> httpx.Timeout:
        return self._timeout

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> ResilientCalendarClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def fetch_events(
        self,
        *,
        start: datetime,
        end: datetime,
        instrument: str | None = None,
    ) -> CalendarFetchResult:
        if start.tzinfo is None or end.tzinfo is None:
            raise ValueError("Calendar fetch bounds must be timezone-aware.")

        cache_key = self._cache_key(start, end, instrument)
        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached.model_copy(update={"cached": True})

        last_reason = "Calendar feed unavailable."
        attempts = 0
        for attempt in range(1, self._max_attempts + 1):
            attempts = attempt
            try:
                response = self._client.get(
                    self._base_url,
                    params=self._params(start, end, instrument),
                )
            except (httpx.TimeoutException, httpx.NetworkError, httpx.TransportError) as exc:
                last_reason = f"Calendar network error: {exc.__class__.__name__}."
                if attempt < self._max_attempts:
                    self._sleep(self._backoff_seconds(attempt))
                    continue
                return fail_closed_result(
                    status=CalendarFeedStatus.UNAVAILABLE,
                    reason=(
                        f"{last_reason} Fail closed so a HIGH-impact blackout cannot be bypassed."
                    ),
                    attempts=attempts,
                )

            _reject_live_url(str(response.request.url))

            if response.status_code in TRANSIENT_STATUS_CODES:
                last_reason = f"Calendar transient HTTP {response.status_code}."
                if attempt < self._max_attempts:
                    self._sleep(self._backoff_seconds(attempt))
                    continue
                return fail_closed_result(
                    status=CalendarFeedStatus.UNAVAILABLE,
                    reason=(
                        f"{last_reason} Fail closed so a HIGH-impact blackout cannot be bypassed."
                    ),
                    attempts=attempts,
                )

            if response.status_code >= 400:
                return fail_closed_result(
                    status=CalendarFeedStatus.UNAVAILABLE,
                    reason=(
                        f"Calendar HTTP {response.status_code}. Fail closed so a "
                        "HIGH-impact blackout cannot be bypassed."
                    ),
                    attempts=attempts,
                )

            try:
                payload = response.json()
            except ValueError:
                return fail_closed_result(
                    status=CalendarFeedStatus.DEGRADED,
                    reason=(
                        "Calendar response was not JSON. Fail closed so a "
                        "HIGH-impact blackout cannot be bypassed."
                    ),
                    attempts=attempts,
                )

            try:
                events = parse_calendar_payload(payload)
            except SchemaValidationError as exc:
                return fail_closed_result(
                    status=CalendarFeedStatus.DEGRADED,
                    reason=(
                        f"{exc} Fail closed so a HIGH-impact blackout cannot be bypassed."
                    ),
                    attempts=attempts,
                )

            result = ok_result(events, attempts=attempts)
            self._cache_put(cache_key, result)
            return result

        return fail_closed_result(
            status=CalendarFeedStatus.UNAVAILABLE,
            reason=last_reason,
            attempts=attempts,
        )

    def _params(
        self,
        start: datetime,
        end: datetime,
        instrument: str | None,
    ) -> dict[str, str]:
        params = {
            "start": start.isoformat(),
            "end": end.isoformat(),
        }
        if instrument:
            params["instrument"] = instrument
        return params

    def _cache_key(self, start: datetime, end: datetime, instrument: str | None) -> str:
        return f"{start.isoformat()}|{end.isoformat()}|{instrument or ''}"

    def _cache_get(self, key: str) -> CalendarFetchResult | None:
        entry = self._cache.get(key)
        if entry is None:
            return None
        expires_at, result = entry
        if self._clock() >= expires_at:
            self._cache.pop(key, None)
            return None
        return result

    def _cache_put(self, key: str, result: CalendarFetchResult) -> None:
        if self._ttl_seconds <= 0:
            return
        self._cache[key] = (self._clock() + self._ttl_seconds, result)

    def _backoff_seconds(self, attempt: int) -> float:
        raw = min(self._backoff_cap, self._backoff_base * (2 ** (attempt - 1)))
        jitter = 0.5 + (self._rng.random() * 0.5)
        return raw * jitter
