"""Read-only OANDA practice probe.

Fetches account summary, a live quote, completed candles, and the overlay
decision. Never places orders and never prints API tokens.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import httpx

from market_intel.adapters.oanda import (
    PRACTICE_BASE_URL,
    OandaPracticeAdapter,
    discover_practice_account_id,
)
from market_intel.config import (
    max_spread_pips,
    oanda_account_id,
    oanda_api_token,
    oanda_environment,
    virtual_equity_cap,
)
from market_intel.exceptions import LiveTradingDisabledError
from market_intel.models import completed_candles, spread_in_pips
from market_intel.observability.redact import redact_text
from market_intel.autotrade import resolve_practice_spread_cap
from market_intel.risk.guardrails import DEFAULT_MAX_SPREAD_PIPS, enforce_safety_overlay
from market_intel.signals.candles import baseline_candle_signal

PROBE_INSTRUMENT = "GBP_USD"
PROBE_GRANULARITY = "H1"
PROBE_CANDLE_COUNT = 24
PROBE_PIP_VALUE = Decimal("0.08")


def _parse_optional_decimal(raw: str) -> Decimal | None:
    if not raw:
        return None
    return Decimal(raw)


def run_oanda_probe(
    *,
    api_token: str | None = None,
    account_id: str | None = None,
    transport: httpx.BaseTransport | None = None,
    now: datetime | None = None,
    virtual_cap: Decimal | None = None,
    spread_cap: Decimal | None = None,
    out=None,
) -> int:
    """Print a read-only practice snapshot. Returns 0 on success."""

    printer = print if out is None else out
    token = (api_token if api_token is not None else oanda_api_token()).strip()
    if not token:
        printer("OANDA_API_TOKEN is required for oanda-probe. No request was sent.")
        return 1

    environment = oanda_environment()
    if environment not in {"practice", "fxpractice", ""}:
        printer("oanda-probe refuses non-practice OANDA_ENVIRONMENT values.")
        return 1

    when = now or datetime.now(timezone.utc)
    cap = virtual_cap if virtual_cap is not None else _parse_optional_decimal(virtual_equity_cap())
    if spread_cap is not None:
        max_spread = spread_cap
    else:
        resolved_spread = resolve_practice_spread_cap()
        max_spread = DEFAULT_MAX_SPREAD_PIPS if resolved_spread is None else resolved_spread
        if resolved_spread is None and max_spread_pips():
            # Practice-only disable tokens skip the probe spread halt; default stays 3.0.
            max_spread = None

    try:
        resolved_account = (account_id if account_id is not None else oanda_account_id()).strip()
        if not resolved_account:
            resolved_account = discover_practice_account_id(
                token,
                transport=transport,
                base_url=PRACTICE_BASE_URL,
            )
        with OandaPracticeAdapter(
            account_id=resolved_account,
            api_token=token,
            transport=transport,
            base_url=PRACTICE_BASE_URL,
        ) as broker:
            account = broker.get_account()
            quote = broker.get_quote(PROBE_INSTRUMENT)
            candles = broker.get_candles(
                PROBE_INSTRUMENT,
                PROBE_GRANULARITY,
                PROBE_CANDLE_COUNT,
                price="M",
            )
    except LiveTradingDisabledError as exc:
        printer(redact_text(str(exc), extra_secrets=(token,)))
        return 1
    except Exception as exc:  # noqa: BLE001 — probe must never leak the token
        printer(redact_text(f"oanda-probe failed: {exc}", extra_secrets=(token,)))
        return 1

    done = completed_candles(candles)
    spread = spread_in_pips(quote)
    proposal = baseline_candle_signal(candles, instrument=PROBE_INSTRUMENT, now=when)
    safety = enforce_safety_overlay(
        proposal,
        equity=account.equity,
        week_start_equity=account.equity,
        now=when,
        events=(),
        pip_value_per_1000_units=PROBE_PIP_VALUE,
        paper_mode=True,
        tradeable=quote.tradeable,
        spread_pips=None if max_spread is None else spread,
        max_spread_pips=DEFAULT_MAX_SPREAD_PIPS if max_spread is None else max_spread,
        virtual_equity_cap=cap,
    )

    printer("Market-intel OANDA practice probe (READ-ONLY)")
    printer("Mode            : PAPER/PRACTICE ONLY. No orders will be placed.")
    printer(f"Host            : {PRACTICE_BASE_URL}")
    printer(f"Account         : {account.account_id}")
    printer(f"Currency        : {account.currency}")
    printer(f"Balance         : {account.balance}")
    printer(f"NAV/equity      : {account.equity}")
    printer(f"Unrealized PnL  : {account.unrealized_pnl}")
    printer(
        f"Quote {quote.instrument}   : bid={quote.bid} ask={quote.ask} "
        f"tradeable={quote.tradeable}"
    )
    printer(f"Spread          : {spread} pips (cap {max_spread})")
    printer(f"H1 candles      : {len(candles)} fetched, {len(done)} completed")
    for candle in done[-5:]:
        printer(
            f"  {candle.time.isoformat()} O={candle.open} H={candle.high} "
            f"L={candle.low} C={candle.close} vol={candle.volume} complete={candle.complete}"
        )
    if cap is not None:
        printer(f"Virtual equity  : cap={cap} effective={min(account.equity, cap)}")
    printer(
        f"Candle signal   : {proposal.action.value} stop={proposal.stop_pips} pips"
    )
    printer(f"Signal note     : {proposal.rationale}")
    printer(
        f"Overlay         : allowed={safety.allowed} final={safety.final_action.value} "
        f"units={safety.units} overridden={safety.overridden}"
    )
    for reason in safety.reasons:
        printer(f"  - {reason}")
    printer("Probe complete. No order was submitted.")
    return 0
