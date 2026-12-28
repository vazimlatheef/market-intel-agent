"""Market intelligence: calendar blackouts and a schema-validated intel agent."""

from market_intel.intel.agent import MarketIntelAgent, MarketIntelDecision, ToolCallRecord
from market_intel.intel.calendar import BLACKOUT_WINDOW, is_blackout, pair_in_blackout
from market_intel.intel.calendar_client import ResilientCalendarClient
from market_intel.intel.calendar_port import CalendarFetchResult, CalendarPort, StaticCalendar
from market_intel.intel.forexfactory import ForexFactoryCalendarClient

__all__ = [
    "BLACKOUT_WINDOW",
    "CalendarFetchResult",
    "CalendarPort",
    "MarketIntelAgent",
    "MarketIntelDecision",
    "ForexFactoryCalendarClient",
    "ResilientCalendarClient",
    "StaticCalendar",
    "ToolCallRecord",
    "is_blackout",
    "pair_in_blackout",
]
