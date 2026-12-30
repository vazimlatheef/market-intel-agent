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
CALENDAR_SOURCE_ENV = "MARKET_INTEL_CALENDAR_SOURCE"
CALENDAR_CACHE_PATH_ENV = "MARKET_INTEL_CALENDAR_CACHE_PATH"
DEFAULT_CALENDAR_SOURCE = "forexfactory"
DEFAULT_FF_CACHE_PATH = Path.home() / ".market-intel" / "ff_calendar.json"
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
AUTOTRADE_ENABLED_ENV = "AUTOTRADE_ENABLED"
AUTOTRADE_KILL_SWITCH_ENV = "AUTOTRADE_KILL_SWITCH_PATH"
AUTOTRADE_JOURNAL_PATH_ENV = "MARKET_INTEL_AUTOTRADE_JOURNAL_PATH"
AUTOTRADE_VIRTUAL_EQUITY_ENV = "AUTOTRADE_VIRTUAL_EQUITY"
AUTOTRADE_TP_R_ENV = "AUTOTRADE_TAKE_PROFIT_R"
AUTOTRADE_WEEKLY_LOSS_LIMIT_ENV = "AUTOTRADE_WEEKLY_LOSS_LIMIT_FRACTION"
AUTOTRADE_DAILY_LOSS_LIMIT_ENV = "AUTOTRADE_DAILY_LOSS_LIMIT_FRACTION"
AUTOTRADE_MAX_TRADES_PER_DAY_ENV = "AUTOTRADE_MAX_TRADES_PER_DAY"
AUTOTRADE_NEWS_BLACKOUT_MINUTES_ENV = "AUTOTRADE_NEWS_BLACKOUT_MINUTES"
DEFAULT_AUTOTRADE_JOURNAL_PATH = Path.home() / ".market-intel" / "journal.sqlite"
DEFAULT_RESEARCH_DB_PATH = Path.home() / ".market-intel" / "research.sqlite"
RESEARCH_DB_PATH_ENV = "MARKET_INTEL_RESEARCH_DB_PATH"
DEFAULT_KILL_SWITCH_PATH = Path.home() / ".market-intel" / "STOP"
DEFAULT_AUTOTRADE_VIRTUAL_EQUITY = "100"
DEFAULT_TAKE_PROFIT_R = "2"
DEFAULT_WEEKLY_LOSS_LIMIT_FRACTION = "0.05"
DEFAULT_DAILY_LOSS_LIMIT_FRACTION = "0.03"
DEFAULT_MAX_TRADES_PER_DAY = "3"
DEFAULT_NEWS_BLACKOUT_MINUTES = "30"
DEFAULT_MAX_SPREAD_PIPS = "3.0"
_DISABLED_PRACTICE_TOKENS = frozenset({"0", "0.0", "0.00", "disabled", "none", "off", "false"})
_DISABLED_WEEKLY_LIMIT_TOKENS = _DISABLED_PRACTICE_TOKENS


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


def calendar_source(override: str | None = None) -> str:
    if override:
        return override.strip().lower()
    env_value = os.environ.get(CALENDAR_SOURCE_ENV, "").strip().lower()
    return env_value or DEFAULT_CALENDAR_SOURCE


def calendar_cache_path(override: str | Path | None = None) -> Path:
    if override is not None and str(override):
        return Path(override).expanduser()
    env_value = os.environ.get(CALENDAR_CACHE_PATH_ENV, "").strip()
    if env_value:
        return Path(env_value).expanduser()
    return DEFAULT_FF_CACHE_PATH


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


def _raw_env(name: str, override: str | None = None) -> str:
    if override is not None:
        return str(override).strip()
    return os.environ.get(name, "").strip()


def practice_limit_disabled(raw: str) -> bool:
    return raw.strip().lower() in _DISABLED_PRACTICE_TOKENS


def autotrade_daily_loss_limit_fraction(override: str | None = None) -> str | None:
    """Resolve the practice daily loss cap. Unset keeps the default `0.03`."""

    raw = _raw_env(AUTOTRADE_DAILY_LOSS_LIMIT_ENV, override)
    if not raw:
        return DEFAULT_DAILY_LOSS_LIMIT_FRACTION
    if practice_limit_disabled(raw):
        return None
    return raw


def autotrade_max_trades_per_day(override: str | None = None) -> str | None:
    """Resolve the practice daily trade cap. Unset keeps the default `3`."""

    raw = _raw_env(AUTOTRADE_MAX_TRADES_PER_DAY_ENV, override)
    if not raw:
        return DEFAULT_MAX_TRADES_PER_DAY
    if practice_limit_disabled(raw):
        return None
    return raw


def autotrade_news_blackout_minutes(override: str | None = None) -> str | None:
    """Resolve the practice news blackout window. Unset keeps the default `30`."""

    raw = _raw_env(AUTOTRADE_NEWS_BLACKOUT_MINUTES_ENV, override)
    if not raw:
        return DEFAULT_NEWS_BLACKOUT_MINUTES
    if practice_limit_disabled(raw):
        return None
    return raw


def practice_max_spread_pips(override: str | None = None) -> str | None:
    """Resolve the practice spread cap. Unset keeps the default `3.0`."""

    raw = _raw_env(MAX_SPREAD_PIPS_ENV, override)
    if not raw:
        return DEFAULT_MAX_SPREAD_PIPS
    if practice_limit_disabled(raw):
        return None
    return raw


def autotrade_enabled() -> bool:
    """True only when AUTOTRADE_ENABLED is exactly 'true' (case-insensitive)."""

    return os.environ.get(AUTOTRADE_ENABLED_ENV, "").strip().lower() == "true"


def autotrade_kill_switch_path(override: str | Path | None = None) -> Path:
    if override is not None and str(override):
        return Path(override).expanduser()
    env_value = os.environ.get(AUTOTRADE_KILL_SWITCH_ENV, "").strip()
    if env_value:
        return Path(env_value).expanduser()
    return DEFAULT_KILL_SWITCH_PATH


def autotrade_journal_path(override: str | Path | None = None) -> str:
    """Resolve the Module 5 journal path. Default lives outside the repo."""

    if override is not None and str(override):
        return str(Path(override).expanduser())
    env_value = os.environ.get(AUTOTRADE_JOURNAL_PATH_ENV, "").strip()
    if env_value:
        return str(Path(env_value).expanduser())
    return str(DEFAULT_AUTOTRADE_JOURNAL_PATH)


def autotrade_virtual_equity(override: str | None = None) -> str:
    if override:
        return override
    env_value = os.environ.get(AUTOTRADE_VIRTUAL_EQUITY_ENV, "").strip()
    if env_value:
        return env_value
    cap = virtual_equity_cap()
    if cap:
        return cap
    return DEFAULT_AUTOTRADE_VIRTUAL_EQUITY


def autotrade_take_profit_r(override: str | None = None) -> str:
    if override:
        return override
    env_value = os.environ.get(AUTOTRADE_TP_R_ENV, "").strip()
    return env_value or DEFAULT_TAKE_PROFIT_R


def autotrade_weekly_loss_limit_fraction(
    override: str | None = None,
) -> str | None:
    """Resolve the practice autotrade weekly loss cap.

    Returns the default `0.05` when unset. `0`, `disabled`, `none`, `off`,
    and `false` disable the halt. Any other value must be a non-negative
    decimal fraction. Callers must still refuse live OANDA hosts.
    """

    raw = (override if override is not None else os.environ.get(AUTOTRADE_WEEKLY_LOSS_LIMIT_ENV, "")).strip()
    if not raw:
        return DEFAULT_WEEKLY_LOSS_LIMIT_FRACTION
    if raw.lower() in _DISABLED_WEEKLY_LIMIT_TOKENS:
        return None
    return raw


def research_db_path(override: str | Path | None = None) -> str:
    """Resolve the Module 6 research SQLite path. Default lives outside the repo."""

    if override is not None and str(override):
        return str(Path(override).expanduser())
    env_value = os.environ.get(RESEARCH_DB_PATH_ENV, "").strip()
    if env_value:
        return str(Path(env_value).expanduser())
    return str(DEFAULT_RESEARCH_DB_PATH)
