"""ForexFactory / FairEconomy weekly calendar adapter.

Reads the free public JSON at
https://nfs.faireconomy.media/ff_calendar_thisweek.json and maps each row
onto CalendarEvent. The downloaded payload is cached on disk so hourly
autotrade runs make at most one request per hour. A failed fetch may reuse
a cache younger than six hours; otherwise the client fails closed.
"""

from __future__ import annotations

import json
import random
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
from pydantic import ConfigDict, ValidationError, field_validator

from market_intel.exceptions import LiveTradingDisabledError, SchemaValidationError
from market_intel.intel.calendar_client import (
    DEFAULT_BACKOFF_BASE,
    DEFAULT_BACKOFF_CAP,
    DEFAULT_CONNECT_TIMEOUT,
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_READ_TIMEOUT,
    LIVE_HOST_MARKERS,
    TRANSIENT_STATUS_CODES,
)
from market_intel.intel.calendar_port import (
    CalendarFeedStatus,
    CalendarFetchResult,
    fail_closed_result,
    ok_result,
)
from market_intel.models import CalendarEvent, EventKind, FrozenModel, Impact

FF_CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
FF_CACHE_TTL = timedelta(hours=1)
FF_STALE_CACHE_MAX_AGE = timedelta(hours=6)
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
IMPACT_MAP = {
    "HIGH": Impact.HIGH,
    "MEDIUM": Impact.MEDIUM,
    "LOW": Impact.LOW,
    "HOLIDAY": Impact.LOW,
}


class ForexFactoryRow(FrozenModel):
    """One untrusted FairEconomy row after schema validation."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    title: str
    country: str
    date: datetime
    impact: str
    forecast: str = ""
    previous: str = ""

    @field_validator("title", "country", "impact")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("ForexFactory rows must include title, country, and impact.")
        return cleaned

    @field_validator("date")
    @classmethod
    def _aware_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("ForexFactory timestamps must be timezone-aware.")
        return value


def classify_kind(title: str) -> EventKind:
    """Map a title to a watched kind using keywords only. Title text is data."""

    lowered = title.lower()
    if "cpi" in lowered:
        return EventKind.CPI
    if any(
        token in lowered
        for token in ("boe", "bank rate", "mpc", "official bank rate")
    ):
        return EventKind.BOE
    if "fomc" in lowered or "federal funds" in lowered:
        return EventKind.FOMC
    if "non-farm" in lowered or "nonfarm" in lowered or "non farm" in lowered:
        return EventKind.NFP
    return EventKind.OTHER


def map_impact(raw: str) -> Impact:
    mapped = IMPACT_MAP.get(raw.strip().upper())
    if mapped is None:
        raise SchemaValidationError(f"Unrecognised ForexFactory impact: {raw!r}")
    return mapped


def map_country(country: str) -> tuple[str, ...]:
    code = country.strip().upper()
    if code in {"ALL", "ANY"}:
        return ("GBP", "USD", "EUR", "JPY")
    if len(code) == 3 and code.isalpha():
        return (code,)
    raise SchemaValidationError(f"Unrecognised ForexFactory country: {country!r}")


def row_to_event(row: ForexFactoryRow) -> CalendarEvent:
    return CalendarEvent(
        name=row.title,
        kind=classify_kind(row.title),
        impact=map_impact(row.impact),
        currencies=map_country(row.country),
        scheduled_at=row.date.astimezone(timezone.utc),
    )


def parse_forexfactory_payload(payload: Any) -> tuple[CalendarEvent, ...]:
    if not isinstance(payload, list):
        raise SchemaValidationError("ForexFactory payload must be a JSON array.")
    events: list[CalendarEvent] = []
    for index, item in enumerate(payload):
        try:
            row = ForexFactoryRow.model_validate(item)
        except ValidationError as exc:
            raise SchemaValidationError(
                f"ForexFactory row {index} failed schema validation: {exc}"
            ) from exc
        events.append(row_to_event(row))
    return tuple(events)


def _reject_live_url(url: str) -> None:
    lowered = url.lower()
    if any(marker in lowered for marker in LIVE_HOST_MARKERS):
        raise LiveTradingDisabledError(
            "Calendar client refuses live broker hosts. Paper/practice mode only."
        )


class ForexFactoryCalendarClient:
    """CalendarPort for the public FairEconomy weekly JSON feed."""

    def __init__(
        self,
        *,
        base_url: str = FF_CALENDAR_URL,
        cache_path: str | Path | None = None,
        transport: httpx.BaseTransport | None = None,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        read_timeout: float = DEFAULT_READ_TIMEOUT,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        backoff_base: float = DEFAULT_BACKOFF_BASE,
        backoff_cap: float = DEFAULT_BACKOFF_CAP,
        cache_ttl: timedelta = FF_CACHE_TTL,
        stale_max_age: timedelta = FF_STALE_CACHE_MAX_AGE,
        sleep: Callable[[float], None] | None = None,
        rng: random.Random | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        _reject_live_url(base_url)
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")
        self._base_url = base_url
        self._cache_path = Path(cache_path) if cache_path is not None else None
        self._max_attempts = max_attempts
        self._backoff_base = backoff_base
        self._backoff_cap = backoff_cap
        self._cache_ttl = cache_ttl
        self._stale_max_age = stale_max_age
        self._sleep = sleep or time.sleep
        self._rng = rng or random.Random()
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        timeout = httpx.Timeout(
            connect=connect_timeout,
            read=read_timeout,
            write=read_timeout,
            pool=connect_timeout,
        )
        self._client = httpx.Client(
            timeout=timeout,
            transport=transport,
            headers={
                "Accept": "application/json",
                "User-Agent": BROWSER_USER_AGENT,
            },
        )
        self._last_rows: list[Any] | None = None

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> ForexFactoryCalendarClient:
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
        del instrument
        if start.tzinfo is None or end.tzinfo is None:
            raise ValueError("Calendar fetch bounds must be timezone-aware.")

        cached = self._read_cache()
        now = self._now()
        if cached is not None:
            age = now - cached[0]
            if age <= self._cache_ttl:
                return self._ok_window(cached[1], start, end, cached=True)

        fetched = self._download()
        if fetched.fail_closed:
            if cached is not None and (now - cached[0]) <= self._stale_max_age:
                result = self._ok_window(cached[1], start, end, cached=True)
                return result.model_copy(
                    update={
                        "reason": (
                            f"{fetched.reason} Using ForexFactory cache aged "
                            f"{now - cached[0]}."
                        )
                    }
                )
            return fetched

        events = fetched.events
        self._write_cache(now, events)
        return self._ok_window(events, start, end, cached=False)

    def _download(self) -> CalendarFetchResult:
        last_reason = "ForexFactory calendar feed unavailable."
        attempts = 0
        for attempt in range(1, self._max_attempts + 1):
            attempts = attempt
            try:
                response = self._client.get(self._base_url)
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
                events = parse_forexfactory_payload(payload)
            except SchemaValidationError as exc:
                return fail_closed_result(
                    status=CalendarFeedStatus.DEGRADED,
                    reason=(
                        f"{exc} Fail closed so a HIGH-impact blackout cannot be bypassed."
                    ),
                    attempts=attempts,
                )
            self._last_rows = payload
            return ok_result(events, attempts=attempts)

        return fail_closed_result(
            status=CalendarFeedStatus.UNAVAILABLE,
            reason=last_reason,
            attempts=attempts,
        )

    def _ok_window(
        self,
        events: tuple[CalendarEvent, ...],
        start: datetime,
        end: datetime,
        *,
        cached: bool,
    ) -> CalendarFetchResult:
        in_window = tuple(event for event in events if start <= event.scheduled_at <= end)
        return ok_result(in_window, cached=cached)

    def _now(self) -> datetime:
        stamp = self._clock()
        if stamp.tzinfo is None:
            return stamp.replace(tzinfo=timezone.utc)
        return stamp.astimezone(timezone.utc)

    def _read_cache(self) -> tuple[datetime, tuple[CalendarEvent, ...]] | None:
        if self._cache_path is None or not self._cache_path.is_file():
            return None
        try:
            payload = json.loads(self._cache_path.read_text(encoding="utf-8"))
            fetched_at = datetime.fromisoformat(str(payload["fetched_at"]))
            if fetched_at.tzinfo is None:
                fetched_at = fetched_at.replace(tzinfo=timezone.utc)
            raw_events = payload.get("rows")
            events = parse_forexfactory_payload(raw_events)
        except (OSError, ValueError, KeyError, TypeError, SchemaValidationError):
            return None
        return fetched_at.astimezone(timezone.utc), events

    def _write_cache(self, fetched_at: datetime, events: tuple[CalendarEvent, ...]) -> None:
        del events
        if self._cache_path is None or self._last_rows is None:
            return
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "fetched_at": fetched_at.astimezone(timezone.utc).isoformat(),
            "source": self._base_url,
            "rows": self._last_rows,
        }
        self._cache_path.write_text(json.dumps(payload), encoding="utf-8")

    def _backoff_seconds(self, attempt: int) -> float:
        raw = min(self._backoff_cap, self._backoff_base * (2 ** (attempt - 1)))
        jitter = 0.5 + (self._rng.random() * 0.5)
        return raw * jitter
