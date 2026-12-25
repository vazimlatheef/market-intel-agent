"""Runtime configuration for journal path and calendar ingest.

Defaults keep Module 2 offline-friendly: a local SQLite file under `data/`,
and no live calendar URL unless the operator sets one. Tests use `:memory:`.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_JOURNAL_PATH = Path("data/trade_journal.db")
JOURNAL_PATH_ENV = "MARKET_INTEL_JOURNAL_PATH"
CALENDAR_URL_ENV = "MARKET_INTEL_CALENDAR_URL"
CALENDAR_TTL_ENV = "MARKET_INTEL_CALENDAR_TTL_SECONDS"


def journal_path(override: str | Path | None = None) -> str:
    """Resolve the SQLite journal path from CLI override, env, or default."""

    if override is not None and str(override):
        return str(override)
    env_value = os.environ.get(JOURNAL_PATH_ENV, "").strip()
    if env_value:
        return env_value
    return str(DEFAULT_JOURNAL_PATH)


def calendar_url(override: str | None = None) -> str | None:
    if override:
        return override
    env_value = os.environ.get(CALENDAR_URL_ENV, "").strip()
    return env_value or None


def calendar_ttl_seconds(default: float = 60.0) -> float:
    raw = os.environ.get(CALENDAR_TTL_ENV, "").strip()
    if not raw:
        return default
    return float(raw)
