"""ForexFactory calendar adapter: parse, cache, and fail-closed behaviour."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from market_intel.autotrade import run_autotrade_cycle
from market_intel.intel.calendar import pair_in_blackout
from market_intel.intel.forexfactory import (
    BROWSER_USER_AGENT,
    FF_CALENDAR_URL,
    ForexFactoryCalendarClient,
    classify_kind,
    parse_forexfactory_payload,
)
from market_intel.models import EventKind, Impact
from market_intel.offline import DEMO_ACCOUNT_ID, DEMO_TOKEN, oanda_practice_mock_transport
from tests.test_module5 import pullback_h1_candles

NOW = datetime(2026, 3, 12, 12, 0, tzinfo=timezone.utc)

SAMPLE_ROWS = [
    {
        "title": "FOMC Meeting Minutes",
        "country": "USD",
        "date": "2026-12-30T14:00:00-05:00",
        "impact": "High",
        "forecast": "",
        "previous": "",
    },
    {
        "title": "CPI y/y",
        "country": "GBP",
        "date": "2026-03-12T12:10:00+00:00",
        "impact": "High",
        "forecast": "3.0%",
        "previous": "2.9%",
    },
    {
        "title": "Official Bank Rate",
        "country": "GBP",
        "date": "2026-03-12T12:00:00Z",
        "impact": "High",
        "forecast": "",
        "previous": "",
    },
    {
        "title": "Non-Farm Employment Change",
        "country": "USD",
        "date": "2026-03-13T12:30:00+00:00",
        "impact": "High",
        "forecast": "",
        "previous": "",
    },
    {
        "title": "Retail Sales m/m",
        "country": "USD",
        "date": "2026-03-12T12:05:00+00:00",
        "impact": "High",
        "forecast": "",
        "previous": "",
    },
    {
        "title": "Bank Holiday",
        "country": "GBP",
        "date": "2026-03-12T00:00:00+00:00",
        "impact": "Holiday",
        "forecast": "",
        "previous": "",
    },
]


def _ff_transport(rows=None, *, status: int = 200, seen: list | None = None) -> httpx.MockTransport:
    payload = SAMPLE_ROWS if rows is None else rows

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        assert "Mozilla/5.0" in request.headers.get("User-Agent", "")
        if status != 200:
            return httpx.Response(status, json={"error": "unavailable"})
        return httpx.Response(200, json=payload)

    return httpx.MockTransport(handler)


def test_parse_maps_impact_kind_country_and_utc() -> None:
    events = parse_forexfactory_payload(SAMPLE_ROWS)
    minutes = next(event for event in events if event.name == "FOMC Meeting Minutes")
    assert minutes.kind is EventKind.FOMC
    assert minutes.impact is Impact.HIGH
    assert minutes.currencies == ("USD",)
    assert minutes.scheduled_at == datetime(2026, 12, 30, 19, 0, tzinfo=timezone.utc)
    assert classify_kind("CPI y/y") is EventKind.CPI
    assert classify_kind("Official Bank Rate") is EventKind.BOE
    assert classify_kind("MPC Official Bank Rate") is EventKind.BOE
    assert classify_kind("Federal Funds Rate") is EventKind.FOMC
    assert classify_kind("Non-Farm Employment Change") is EventKind.NFP
    holiday = next(event for event in events if event.impact is Impact.LOW)
    assert holiday.name == "Bank Holiday"


def test_high_usd_retail_sales_blackouts_gbp_usd() -> None:
    events = parse_forexfactory_payload(SAMPLE_ROWS)
    blocking = pair_in_blackout(events, "GBP_USD", NOW)
    assert blocking is not None
    assert blocking.currencies == ("USD",) or "USD" in blocking.currencies or "GBP" in blocking.currencies
    retail = next(event for event in events if event.name == "Retail Sales m/m")
    assert pair_in_blackout((retail,), "GBP_USD", NOW) is retail


def test_fresh_cache_avoids_second_request(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []
    cache = tmp_path / "ff_calendar.json"
    clock = {"now": NOW}

    client = ForexFactoryCalendarClient(
        transport=_ff_transport(seen=seen),
        cache_path=cache,
        sleep=lambda _delay: None,
        clock=lambda: clock["now"],
    )
    try:
        first = client.fetch_events(start=NOW - timedelta(hours=1), end=NOW + timedelta(hours=1))
        clock["now"] = NOW + timedelta(minutes=30)
        second = client.fetch_events(start=NOW - timedelta(hours=1), end=NOW + timedelta(hours=1))
    finally:
        client.close()
    assert first.fail_closed is False
    assert second.cached is True
    assert len(seen) == 1
    assert cache.is_file()
    assert BROWSER_USER_AGENT.startswith("Mozilla/5.0")
    assert FF_CALENDAR_URL.startswith("https://nfs.faireconomy.media/")


def test_failed_fetch_uses_cache_younger_than_six_hours(tmp_path: Path) -> None:
    cache = tmp_path / "ff_calendar.json"
    clock = {"now": NOW}
    warm = ForexFactoryCalendarClient(
        transport=_ff_transport(),
        cache_path=cache,
        sleep=lambda _delay: None,
        clock=lambda: clock["now"],
    )
    try:
        warm.fetch_events(start=NOW - timedelta(days=1), end=NOW + timedelta(days=1))
    finally:
        warm.close()

    clock["now"] = NOW + timedelta(hours=2)
    client = ForexFactoryCalendarClient(
        transport=_ff_transport(status=503),
        cache_path=cache,
        sleep=lambda _delay: None,
        max_attempts=1,
        clock=lambda: clock["now"],
    )
    try:
        result = client.fetch_events(start=NOW - timedelta(days=1), end=NOW + timedelta(days=1))
    finally:
        client.close()
    assert result.fail_closed is False
    assert result.cached is True
    assert result.events


def test_stale_cache_fail_closed_when_fetch_fails(tmp_path: Path) -> None:
    cache = tmp_path / "ff_calendar.json"
    clock = {"now": NOW}
    warm = ForexFactoryCalendarClient(
        transport=_ff_transport(),
        cache_path=cache,
        sleep=lambda _delay: None,
        clock=lambda: clock["now"],
    )
    try:
        warm.fetch_events(start=NOW - timedelta(days=1), end=NOW + timedelta(days=1))
    finally:
        warm.close()

    clock["now"] = NOW + timedelta(hours=7)
    client = ForexFactoryCalendarClient(
        transport=_ff_transport(status=503),
        cache_path=cache,
        sleep=lambda _delay: None,
        max_attempts=1,
        clock=lambda: clock["now"],
    )
    try:
        result = client.fetch_events(start=NOW - timedelta(days=1), end=NOW + timedelta(days=1))
    finally:
        client.close()
    assert result.fail_closed is True
    assert "Fail closed" in result.reason


def test_autotrade_blackouts_on_high_usd_event(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("MARKET_INTEL_CALENDAR_URL", raising=False)
    monkeypatch.setenv("MARKET_INTEL_CALENDAR_SOURCE", "forexfactory")
    rows = [
        {
            "title": "Retail Sales m/m",
            "country": "USD",
            "date": NOW.isoformat(),
            "impact": "High",
            "forecast": "",
            "previous": "",
        }
    ]
    captured: list[dict] = []
    result = run_autotrade_cycle(
        journal_file=str(tmp_path / "journal.sqlite"),
        api_token=DEMO_TOKEN,
        account_id=DEMO_ACCOUNT_ID,
        transport=oanda_practice_mock_transport(captured_orders=captured),
        calendar=None,
        calendar_transport=_ff_transport(rows),
        calendar_cache_path=tmp_path / "ff.json",
        now=NOW,
        enabled=True,
        kill_switch_path=tmp_path / "STOP",
        out=lambda _line: None,
    )
    assert result.decision == "BLOCKED"
    assert "blackout" in result.reason.lower()
    assert captured == []


def test_autotrade_missing_url_uses_forexfactory_not_hard_fail(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("MARKET_INTEL_CALENDAR_URL", raising=False)
    captured: list[dict] = []
    result = run_autotrade_cycle(
        journal_file=str(tmp_path / "journal.sqlite"),
        api_token=DEMO_TOKEN,
        account_id=DEMO_ACCOUNT_ID,
        transport=oanda_practice_mock_transport(
            candles=pullback_h1_candles(),
            captured_orders=captured,
        ),
        calendar=None,
        calendar_transport=_ff_transport([]),
        calendar_cache_path=tmp_path / "ff.json",
        now=NOW,
        enabled=True,
        kill_switch_path=tmp_path / "STOP",
        out=lambda _line: None,
    )
    assert result.decision == "TRADE"
    assert captured


def test_malformed_feed_fail_closed(tmp_path: Path) -> None:
    client = ForexFactoryCalendarClient(
        transport=_ff_transport([{"title": "broken"}]),
        cache_path=tmp_path / "ff.json",
        sleep=lambda _delay: None,
        max_attempts=1,
    )
    try:
        result = client.fetch_events(start=NOW - timedelta(hours=1), end=NOW + timedelta(hours=1))
    finally:
        client.close()
    assert result.fail_closed is True
