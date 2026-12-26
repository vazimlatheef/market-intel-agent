"""Authenticated paper-only TradingView webhook handler.

The shared secret is compared in constant time. A valid alert never places a
live order: it enters the same LLM intel → safety overlay → SQLite journal
pipeline used by the CLI.
"""

from __future__ import annotations

import hmac
from datetime import datetime
from decimal import Decimal
from typing import Any, Mapping

from pydantic import ValidationError

from market_intel.adapters.base import BrokerAdapter
from market_intel.exceptions import LiveTradingDisabledError, WebhookAuthError
from market_intel.intel.calendar_port import CalendarPort
from market_intel.journal.port import TradeJournal
from market_intel.llm.pipeline import IntelPipelineResult, run_llm_journaled_paper_check
from market_intel.llm.runner import LLMIntelRunner
from market_intel.models import CalendarEvent
from market_intel.observability.store import SqliteTraceStore
from market_intel.webhook.schema import TradingViewAlert, WebhookHandleResult

SECRET_HEADERS = (
    "x-market-intel-secret",
    "x-webhook-secret",
    "authorization",
)


def constant_time_secret_match(provided: str | None, expected: str) -> bool:
    """Compare secrets without leaking length through an early return alone."""

    if not expected:
        return False
    candidate = provided or ""
    if candidate.lower().startswith("bearer "):
        candidate = candidate[7:].strip()
    left = candidate.encode("utf-8")
    right = expected.encode("utf-8")
    if len(left) != len(right):
        hmac.compare_digest(right, right)
        return False
    return hmac.compare_digest(left, right)


def extract_provided_secret(headers: Mapping[str, str]) -> str | None:
    lowered = {str(key).lower(): str(value) for key, value in headers.items()}
    for name in SECRET_HEADERS:
        if name in lowered and lowered[name]:
            return lowered[name]
    return None


def authenticate_webhook(headers: Mapping[str, str], expected_secret: str) -> None:
    provided = extract_provided_secret(headers)
    if not constant_time_secret_match(provided, expected_secret):
        raise WebhookAuthError("TradingView webhook authentication failed.")


def parse_tradingview_alert(payload: Mapping[str, Any]) -> TradingViewAlert:
    try:
        return TradingViewAlert.model_validate(dict(payload))
    except ValidationError as exc:
        raise ValueError(f"TradingView alert failed schema validation: {exc}") from exc


def handle_tradingview_webhook(
    *,
    payload: Mapping[str, Any],
    headers: Mapping[str, str],
    expected_secret: str,
    broker: BrokerAdapter,
    journal: TradeJournal,
    runner: LLMIntelRunner,
    now: datetime,
    week_start_equity: Decimal,
    pip_value_per_1000_units: Decimal,
    events: tuple[CalendarEvent, ...] | list[CalendarEvent] = (),
    calendar: CalendarPort | None = None,
    trace_store: SqliteTraceStore | None = None,
    place_order: bool = True,
) -> WebhookHandleResult:
    """Authenticate, validate, and route a paper alert through the intel pipeline."""

    if broker.paper_mode is not True:
        raise LiveTradingDisabledError("Webhook handler refuses non-paper brokers.")

    try:
        authenticate_webhook(headers, expected_secret)
    except WebhookAuthError as exc:
        return WebhookHandleResult(
            accepted=False,
            status_code=401,
            reason=str(exc),
        )

    try:
        alert = parse_tradingview_alert(payload)
    except ValueError as exc:
        return WebhookHandleResult(
            accepted=False,
            status_code=400,
            reason=str(exc),
        )

    if alert.paper is not True:
        raise LiveTradingDisabledError("Webhook refuses non-paper alerts.")

    stamp = alert.time or now
    key = alert.idempotency_key or (
        f"tv:{alert.ticker}:{alert.action.value}:{stamp.isoformat()}"
    )
    pipeline: IntelPipelineResult = run_llm_journaled_paper_check(
        broker=broker,
        journal=journal,
        runner=runner,
        idempotency_key=key,
        instrument=alert.ticker,
        now=now,
        week_start_equity=week_start_equity,
        pip_value_per_1000_units=pip_value_per_1000_units,
        events=events,
        untrusted_news=alert.message,
        alert_context=(
            f"strategy={alert.strategy} interval={alert.interval} "
            f"action={alert.action.value} message={alert.message}"
        ),
        calendar=calendar,
        trace_store=trace_store,
        place_order=place_order,
    )
    safety = pipeline.trade_check.safety
    prompt = runner.prompt
    return WebhookHandleResult(
        accepted=True,
        status_code=200,
        reason="Paper alert processed through intel, overlay, and journal.",
        run_id=pipeline.checkpoint.run_id,
        final_action=safety.final_action.value,
        allowed=safety.allowed,
        units=safety.units,
        prompt_id=prompt.prompt_id,
        prompt_version=prompt.version,
        prompt_hash=prompt.content_hash,
    )
