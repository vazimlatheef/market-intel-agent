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
LLM_BASE_URL_ENV = "MARKET_INTEL_LLM_BASE_URL"
LLM_API_KEY_ENV = "MARKET_INTEL_LLM_API_KEY"
LLM_PRIMARY_MODEL_ENV = "MARKET_INTEL_LLM_PRIMARY_MODEL"
LLM_FALLBACK_MODEL_ENV = "MARKET_INTEL_LLM_FALLBACK_MODEL"
WEBHOOK_SECRET_ENV = "MARKET_INTEL_WEBHOOK_SECRET"
MAX_TOKENS_ENV = "MARKET_INTEL_MAX_TOKENS"
MAX_COST_USD_ENV = "MARKET_INTEL_MAX_COST_USD"
MAX_TOOL_STEPS_ENV = "MARKET_INTEL_MAX_TOOL_STEPS"
MAX_LATENCY_SECONDS_ENV = "MARKET_INTEL_MAX_LATENCY_SECONDS"
OANDA_API_TOKEN_ENV = "OANDA_API_TOKEN"
OANDA_ACCOUNT_ID_ENV = "OANDA_ACCOUNT_ID"
OANDA_ENVIRONMENT_ENV = "OANDA_ENVIRONMENT"
VIRTUAL_EQUITY_CAP_ENV = "MARKET_INTEL_VIRTUAL_EQUITY_CAP"
MAX_SPREAD_PIPS_ENV = "MARKET_INTEL_MAX_SPREAD_PIPS"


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


def webhook_secret(override: str | None = None) -> str:
    if override:
        return override
    return os.environ.get(WEBHOOK_SECRET_ENV, "").strip()


def oanda_api_token() -> str:
    return os.environ.get(OANDA_API_TOKEN_ENV, "").strip()


def oanda_account_id() -> str:
    return os.environ.get(OANDA_ACCOUNT_ID_ENV, "").strip()


def oanda_environment() -> str:
    return os.environ.get(OANDA_ENVIRONMENT_ENV, "practice").strip().lower() or "practice"


def virtual_equity_cap() -> str:
    return os.environ.get(VIRTUAL_EQUITY_CAP_ENV, "").strip()


def max_spread_pips() -> str:
    return os.environ.get(MAX_SPREAD_PIPS_ENV, "").strip()
