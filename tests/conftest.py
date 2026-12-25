"""Shared fixtures. All tests stay offline and paper-only."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from market_intel.adapters.oanda import OandaPracticeAdapter
from market_intel.models import CalendarEvent, EventKind, Impact
from market_intel.offline import (
    DEMO_ACCOUNT_ID,
    DEMO_TOKEN,
    oanda_practice_mock_transport,
)

UTC_NOON = datetime(2026, 3, 12, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def now() -> datetime:
    return UTC_NOON


@pytest.fixture
def gbp_usd_cpi(now: datetime) -> CalendarEvent:
    return CalendarEvent(
        name="US CPI YoY",
        kind=EventKind.CPI,
        impact=Impact.HIGH,
        currencies=("USD",),
        scheduled_at=now,
    )


@pytest.fixture
def practice_broker() -> OandaPracticeAdapter:
    adapter = OandaPracticeAdapter(
        account_id=DEMO_ACCOUNT_ID,
        api_token=DEMO_TOKEN,
        transport=oanda_practice_mock_transport(equity=Decimal("100.00")),
    )
    yield adapter
    adapter.close()
