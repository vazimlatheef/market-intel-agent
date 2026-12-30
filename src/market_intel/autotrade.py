"""Module 5: hourly paper autotrade cycle on the OANDA practice account.

The baseline candle signal may propose BUY or SELL. Deterministic gates and
`enforce_safety_overlay` still decide. Live fxtrade hosts are rejected.
Every cycle journals a decision; closed practice trades are reconciled with
R-multiples so win rate and expectancy can be measured over 50+ trades.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable

import httpx
from pydantic import BaseModel, ConfigDict, Field

from market_intel.adapters.oanda import (
    CLIENT_TAG,
    PRACTICE_BASE_URL,
    PRACTICE_HOST,
    OandaPracticeAdapter,
    _reject_live_url,
    bracket_prices,
    discover_practice_account_id,
)
from market_intel.config import (
    autotrade_daily_loss_limit_fraction,
    autotrade_enabled,
    autotrade_journal_path,
    autotrade_kill_switch_path,
    autotrade_max_trades_per_day,
    autotrade_news_blackout_minutes,
    autotrade_take_profit_r,
    autotrade_virtual_equity,
    autotrade_weekly_loss_limit_fraction,
    calendar_cache_path,
    calendar_source,
    calendar_url,
    oanda_account_id,
    oanda_api_token,
    oanda_environment,
    practice_max_spread_pips,
    research_db_path,
)
from market_intel.ml.logging import log_live_candidate
from market_intel.ml.sqlite import SqliteResearchStore
from market_intel.shadow.engine import run_shadow_cycle
from market_intel.exceptions import LiveTradingDisabledError
from market_intel.intel.calendar import NEWS_TAG_LOOKAROUND, news_proximity
from market_intel.intel.calendar_client import ResilientCalendarClient
from market_intel.intel.calendar_port import CalendarPort, fail_closed_result, CalendarFeedStatus
from market_intel.intel.forexfactory import ForexFactoryCalendarClient
from market_intel.journal.metrics import compute_expectancy_metrics
from market_intel.journal.models import (
    JournalDecision,
    JournalTrade,
    OrderIntentStatus,
    OverlayOutcome,
    PaperOrderRecord,
    TradeStatus,
)
from market_intel.journal.runner import r_multiple_from_pnl
from market_intel.journal.sqlite import SqliteTradeJournal
from market_intel.models import (
    ClientExtensions,
    PaperOrderRequest,
    Quote,
    Side,
    completed_candles,
    pip_size_for,
    sanitize_client_id,
    spread_in_pips,
)
from market_intel.observability.redact import redact_payload, redact_text
from market_intel.risk.guardrails import (
    DEFAULT_MAX_SPREAD_PIPS,
    TradeProposal,
    enforce_safety_overlay,
)
from market_intel.risk.sizing import DEFAULT_RISK_FRACTION, size_position
from market_intel.signals.candles import baseline_candle_signal, in_london_ny_session

AUTOTRADE_INSTRUMENT = "GBP_USD"
CANDLE_GRANULARITY = "H1"
CANDLE_COUNT = 60
MAX_OPEN_PER_INSTRUMENT = 1
MAX_NEW_TRADES_PER_UTC_DAY = 3
DAILY_LOSS_LIMIT = Decimal("0.03")
WEEKLY_LOSS_LIMIT = Decimal("0.05")
_DISABLED_WEEKLY_TOKENS = frozenset({"0", "0.0", "0.00", "disabled", "none", "off", "false"})
_UNSET = object()
TARGET_TRADE_COUNT = 50
PIP_VALUE_LOT = Decimal("1000")


class AutotradeResult(BaseModel):
    """One cycle outcome. HOLD/BLOCKED is a normal, non-error result."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ok: bool = True
    paper: bool = True
    host: str = PRACTICE_HOST
    instrument: str = AUTOTRADE_INSTRUMENT
    decision: str
    action: str
    reason: str
    reasons: tuple[str, ...] = ()
    order_id: str | None = None
    units: int = 0
    planned_risk: str | None = None
    stop_loss: str | None = None
    take_profit: str | None = None
    stop_pips: str | None = None
    take_profit_pips: str | None = None
    idempotency_key: str | None = None
    reconciled_closed: int = 0
    skipped_duplicate: bool = False
    exit_code: int = 0
    summary_lines: tuple[str, ...] = Field(default_factory=tuple)


class AutotradeStatus(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    open_trade: dict[str, Any] | None = None
    today_trades: int = 0
    week_trades: int = 0
    realized_r: str = "0"
    win_rate: str = "0"
    average_r: str = "0"
    expectancy_r: str = "0"
    closed_trades: int = 0
    target_trades: int = TARGET_TRADE_COUNT
    weekly_stop_active: bool = False
    daily_stop_active: bool = False
    weekly_loss_limit: str = "0.05"
    journal_path: str = ""
    paper: bool = True


def utc_day_bounds(when: datetime) -> tuple[datetime, datetime]:
    stamp = when.astimezone(timezone.utc)
    start = stamp.replace(hour=0, minute=0, second=0, microsecond=0)
    return start, start + timedelta(days=1)


def iso_week_bounds(when: datetime) -> tuple[datetime, datetime]:
    stamp = when.astimezone(timezone.utc)
    start = (stamp - timedelta(days=stamp.weekday())).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    return start, start + timedelta(days=7)


def resolve_weekly_loss_limit(
    override: str | Decimal | None = None,
    *,
    base_url: str = PRACTICE_BASE_URL,
) -> Decimal | None:
    """Return the practice weekly loss fraction, or None when the halt is off.

    Live fxtrade hosts are rejected before any override is applied. Unset
    values keep the default 5% cap.
    """

    _reject_live_url(base_url)
    if isinstance(override, Decimal):
        if override < 0:
            raise ValueError("Weekly loss limit fraction cannot be negative.")
        return None if override == 0 else override
    raw = autotrade_weekly_loss_limit_fraction(
        None if override is None else str(override)
    )
    if raw is None:
        return None
    if str(raw).strip().lower() in _DISABLED_WEEKLY_TOKENS:
        return None
    value = Decimal(str(raw))
    if value < 0:
        raise ValueError("Weekly loss limit fraction cannot be negative.")
    if value == 0:
        return None
    return value


def resolve_daily_loss_limit(
    override: str | Decimal | None = None,
    *,
    base_url: str = PRACTICE_BASE_URL,
) -> Decimal | None:
    """Return the practice daily loss fraction, or None when the halt is off."""

    _reject_live_url(base_url)
    if isinstance(override, Decimal):
        if override < 0:
            raise ValueError("Daily loss limit fraction cannot be negative.")
        return None if override == 0 else override
    raw = autotrade_daily_loss_limit_fraction(None if override is None else str(override))
    if raw is None:
        return None
    if str(raw).strip().lower() in _DISABLED_WEEKLY_TOKENS:
        return None
    value = Decimal(str(raw))
    if value < 0:
        raise ValueError("Daily loss limit fraction cannot be negative.")
    if value == 0:
        return None
    return value


def resolve_max_trades_per_day(
    override: str | int | None = None,
    *,
    base_url: str = PRACTICE_BASE_URL,
) -> int | None:
    """Return the practice daily trade cap, or None when the cap is off."""

    _reject_live_url(base_url)
    if isinstance(override, int):
        if override < 0:
            raise ValueError("Max trades per day cannot be negative.")
        return None if override == 0 else override
    raw = autotrade_max_trades_per_day(None if override is None else str(override))
    if raw is None:
        return None
    if str(raw).strip().lower() in _DISABLED_WEEKLY_TOKENS:
        return None
    value = int(str(raw))
    if value < 0:
        raise ValueError("Max trades per day cannot be negative.")
    if value == 0:
        return None
    return value


def resolve_news_blackout_minutes(
    override: str | int | None = None,
    *,
    base_url: str = PRACTICE_BASE_URL,
) -> int | None:
    """Return the practice news blackout minutes, or None when blocking is off."""

    _reject_live_url(base_url)
    if isinstance(override, int):
        if override < 0:
            raise ValueError("News blackout minutes cannot be negative.")
        return None if override == 0 else override
    raw = autotrade_news_blackout_minutes(None if override is None else str(override))
    if raw is None:
        return None
    if str(raw).strip().lower() in _DISABLED_WEEKLY_TOKENS:
        return None
    value = int(str(raw))
    if value < 0:
        raise ValueError("News blackout minutes cannot be negative.")
    if value == 0:
        return None
    return value


def resolve_practice_spread_cap(
    override: str | Decimal | None = None,
    *,
    base_url: str = PRACTICE_BASE_URL,
) -> Decimal | None:
    """Return the practice spread cap in pips, or None when blocking is off."""

    _reject_live_url(base_url)
    if isinstance(override, Decimal):
        if override < 0:
            raise ValueError("Max spread pips cannot be negative.")
        return None if override == 0 else override
    raw = practice_max_spread_pips(None if override is None else str(override))
    if raw is None:
        return None
    if str(raw).strip().lower() in _DISABLED_WEEKLY_TOKENS:
        return None
    value = Decimal(str(raw))
    if value < 0:
        raise ValueError("Max spread pips cannot be negative.")
    if value == 0:
        return None
    return value


def gbp_pip_value_per_1000(quote: Quote) -> Decimal:
    """Convert GBP_USD pip value into GBP using the live mid quote.

    1,000 units × 0.0001 USD/pip = 0.10 USD per pip. Divide by GBPUSD mid
    to quote that pip in pounds.
    """

    mid = Decimal(quote.mid)
    if mid <= 0:
        raise ValueError("GBP/USD mid must be positive to convert pip value.")
    usd_per_pip = PIP_VALUE_LOT * pip_size_for(quote.instrument)
    return usd_per_pip / mid


def order_idempotency_key(instrument: str, candle_time: datetime, side: Side) -> str:
    stamp = candle_time.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return sanitize_client_id(f"{instrument}-{stamp}-{side.value}")


def _in_range(stamp: datetime | None, start: datetime, end: datetime) -> bool:
    if stamp is None:
        return False
    aware = stamp if stamp.tzinfo is not None else stamp.replace(tzinfo=timezone.utc)
    return start <= aware.astimezone(timezone.utc) < end


def realized_pnl_between(
    trades: tuple[JournalTrade, ...],
    *,
    start: datetime,
    end: datetime,
) -> Decimal:
    total = Decimal("0")
    for trade in trades:
        if trade.status is not TradeStatus.CLOSED or trade.pnl is None:
            continue
        if _in_range(trade.exit_at, start, end):
            total += Decimal(trade.pnl)
    return total


def entries_between(
    trades: tuple[JournalTrade, ...],
    *,
    start: datetime,
    end: datetime,
) -> int:
    return sum(1 for trade in trades if _in_range(trade.entry_at, start, end))


def _missing_calendar() -> CalendarPort:
    class _Missing:
        def fetch_events(self, *, start, end, instrument=None):
            del start, end, instrument
            return fail_closed_result(
                status=CalendarFeedStatus.UNAVAILABLE,
                reason=(
                    "Calendar feed unavailable: no calendar source is configured. "
                    "Fail closed so a HIGH-impact blackout cannot be bypassed."
                ),
            )

    return _Missing()


def build_calendar_port(
    *,
    transport: httpx.BaseTransport | None = None,
    cache_path: str | Path | None = None,
) -> tuple[CalendarPort, Any]:
    """Return (port, closable_client_or_None). URL wins; otherwise ForexFactory."""

    url = calendar_url()
    if url:
        client = ResilientCalendarClient(base_url=url, transport=transport)
        return client, client
    source = calendar_source()
    if source in {"forexfactory", "ff", "faireconomy"}:
        client = ForexFactoryCalendarClient(
            transport=transport,
            cache_path=calendar_cache_path(cache_path),
            sleep=lambda _delay: None,
        )
        return client, client
    return _missing_calendar(), None


def _print(printer: Callable[[str], None], text: str, *, secrets: tuple[str, ...]) -> None:
    printer(redact_text(text, extra_secrets=secrets))


def _journal_decision(
    journal: SqliteTradeJournal,
    *,
    now: datetime,
    instrument: str,
    action: Side,
    allowed: bool,
    units: int,
    reasons: tuple[str, ...],
    equity: Decimal,
    week_start_equity: Decimal,
    snapshot: dict[str, Any],
    cycle_key: str,
) -> JournalDecision:
    run = journal.start_or_resume_run(
        idempotency_key=cycle_key,
        now=now,
        instrument=instrument,
    )
    decision_key = f"{cycle_key}:decision"
    stored = journal.record_decision(
        JournalDecision(
            decision_id=str(uuid.uuid4()),
            run_id=run.run_id,
            idempotency_key=decision_key,
            instrument=instrument,
            agent_action=action,
            final_action=action if allowed else Side.HOLD,
            allowed=allowed,
            units=units if allowed else 0,
            overridden=not allowed and action in {Side.BUY, Side.SELL},
            overlay_outcome=OverlayOutcome.ALLOWED if allowed else OverlayOutcome.BLOCKED,
            reasons=reasons,
            signal_snapshot=snapshot,
            intel_snapshot={"module": "autotrade", "paper": True},
            equity=equity,
            week_start_equity=week_start_equity,
            created_at=now,
        )
    )
    journal.complete_run(idempotency_key=cycle_key, now=now)
    return stored


def reconcile_closed_trades(
    *,
    broker: OandaPracticeAdapter,
    journal: SqliteTradeJournal,
    now: datetime,
    default_risk: Decimal,
) -> int:
    """Write newly closed tagged practice trades into the journal. Idempotent."""

    written = 0
    for remote in broker.list_closed_trades(tag=CLIENT_TAG):
        key = remote.client_id or f"oanda-trade-{remote.trade_id}"
        existing = journal.get_trade_by_client_id(key)
        if existing is not None and existing.status is TradeStatus.CLOSED:
            continue
        risk = default_risk
        if existing is not None and existing.risk_amount is not None:
            risk = Decimal(existing.risk_amount)
        elif existing is None:
            run = journal.start_or_resume_run(
                idempotency_key=f"reconcile:{key}",
                now=now,
                instrument=remote.instrument,
            )
            side = Side.BUY if remote.units >= 0 else Side.SELL
            journal.record_trade_entry(
                JournalTrade(
                    trade_id=remote.trade_id,
                    run_id=run.run_id,
                    decision_id=None,
                    idempotency_key=key,
                    instrument=remote.instrument,
                    side=side,
                    units=abs(remote.units),
                    entry_price=remote.entry_price,
                    entry_at=remote.opened_at,
                    risk_amount=risk,
                    status=TradeStatus.OPEN,
                )
            )
            journal.complete_run(idempotency_key=f"reconcile:{key}", now=now)
            existing = journal.get_trade(key)
        if existing is None:
            continue
        exit_price = remote.exit_price or remote.entry_price
        exit_at = remote.closed_at or now
        pnl = Decimal(remote.realized_pnl)
        r_multiple = r_multiple_from_pnl(pnl, risk if risk > 0 else default_risk)
        journal.close_trade(
            idempotency_key=existing.idempotency_key,
            exit_price=exit_price,
            exit_at=exit_at,
            pnl=pnl,
            r_multiple=r_multiple,
        )
        written += 1
    return written


def _blocked_result(
    *,
    reason: str,
    reasons: tuple[str, ...] | None = None,
    action: str = "HOLD",
    reconciled: int = 0,
    extra: dict[str, Any] | None = None,
) -> AutotradeResult:
    payload = extra or {}
    lines = (
        "Market-intel autotrade — PAPER/PRACTICE ONLY",
        "Live trading is impossible. fxtrade hosts are rejected.",
        f"Decision     : HOLD/BLOCKED",
        f"Reason       : {reason}",
        f"Reconciled   : {reconciled} newly closed trade(s)",
    )
    return AutotradeResult(
        decision="BLOCKED",
        action=action,
        reason=reason,
        reasons=reasons or (reason,),
        reconciled_closed=reconciled,
        summary_lines=lines,
        **payload,
    )


def run_autotrade_cycle(
    *,
    once: bool = True,
    journal_file: str | None = None,
    research_file: str | None = None,
    api_token: str | None = None,
    account_id: str | None = None,
    transport: httpx.BaseTransport | None = None,
    calendar: CalendarPort | None = None,
    calendar_transport: httpx.BaseTransport | None = None,
    calendar_cache_path: str | Path | None = None,
    now: datetime | None = None,
    enabled: bool | None = None,
    kill_switch_path: str | Path | None = None,
    virtual_equity: Decimal | None = None,
    take_profit_r: Decimal | None = None,
    max_spread_pips: Decimal | None | object = _UNSET,
    base_url: str = PRACTICE_BASE_URL,
    out: Callable[[str], None] | None = None,
    emit_json: bool = False,
) -> AutotradeResult:
    """Run one practice autotrade cycle. `once` must stay True (no daemon loop)."""

    del once
    printer = out or (lambda _line: None)
    token = (api_token if api_token is not None else oanda_api_token()).strip()
    secrets = (token,) if token else ()
    when = now or datetime.now(timezone.utc)
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    journal_path = autotrade_journal_path(journal_file)
    research_path = research_db_path(research_file)
    stop_path = autotrade_kill_switch_path(kill_switch_path)
    equity_cap = (
        Decimal(virtual_equity)
        if virtual_equity is not None
        else Decimal(autotrade_virtual_equity())
    )
    tp_r = (
        Decimal(take_profit_r)
        if take_profit_r is not None
        else Decimal(autotrade_take_profit_r())
    )
    cycle_key = (
        f"autotrade:{AUTOTRADE_INSTRUMENT}:{when.strftime('%Y%m%dT%H%M%S%fZ')}:{uuid.uuid4()}"
    )

    def finish(result: AutotradeResult) -> AutotradeResult:
        for line in result.summary_lines:
            _print(printer, line, secrets=secrets)
        if emit_json:
            dumped = redact_payload(result.model_dump(mode="json"), extra_secrets=secrets)
            _print(printer, json.dumps(dumped, indent=2, default=str), secrets=secrets)
        return result

    try:
        _reject_live_url(base_url)
    except LiveTradingDisabledError as exc:
        return finish(
            AutotradeResult(
                ok=False,
                decision="ERROR",
                action="HOLD",
                reason=str(exc),
                reasons=(str(exc),),
                exit_code=1,
                summary_lines=(
                    "Market-intel autotrade — refused",
                    str(exc),
                    "Only api-fxpractice.oanda.com is allowed.",
                ),
            )
        )

    environment = oanda_environment()
    if environment not in {"practice", "fxpractice", ""}:
        reason = "autotrade refuses non-practice OANDA_ENVIRONMENT values."
        return finish(
            AutotradeResult(
                ok=False,
                decision="ERROR",
                action="HOLD",
                reason=reason,
                reasons=(reason,),
                exit_code=1,
                summary_lines=("Market-intel autotrade — refused", reason),
            )
        )

    flag_on = autotrade_enabled() if enabled is None else bool(enabled)
    if not flag_on:
        reason = "AUTOTRADE_ENABLED is not 'true'; refusing to place practice orders."
        journal = SqliteTradeJournal(journal_path)
        try:
            _journal_decision(
                journal,
                now=when,
                instrument=AUTOTRADE_INSTRUMENT,
                action=Side.HOLD,
                allowed=False,
                units=0,
                reasons=(reason,),
                equity=equity_cap,
                week_start_equity=equity_cap,
                snapshot={"gate": "disabled"},
                cycle_key=cycle_key,
            )
        finally:
            journal.close()
        return finish(_blocked_result(reason=reason))

    if stop_path.exists():
        reason = f"Kill-switch file present at {stop_path}; new entries halted."
        journal = SqliteTradeJournal(journal_path)
        try:
            _journal_decision(
                journal,
                now=when,
                instrument=AUTOTRADE_INSTRUMENT,
                action=Side.HOLD,
                allowed=False,
                units=0,
                reasons=(reason,),
                equity=equity_cap,
                week_start_equity=equity_cap,
                snapshot={"gate": "kill_switch"},
                cycle_key=cycle_key,
            )
        finally:
            journal.close()
        return finish(_blocked_result(reason=reason))

    if not token:
        reason = "OANDA_API_TOKEN is required for autotrade. No request was sent."
        return finish(
            AutotradeResult(
                ok=False,
                decision="ERROR",
                action="HOLD",
                reason=reason,
                reasons=(reason,),
                exit_code=1,
                summary_lines=("Market-intel autotrade — refused", reason),
            )
        )

    journal = SqliteTradeJournal(journal_path)
    calendar_client: Any = None
    broker: OandaPracticeAdapter | None = None
    research: SqliteResearchStore | None = None
    try:
        try:
            research = SqliteResearchStore(research_path)
        except Exception:  # noqa: BLE001 — research logging must not halt paper trading
            research = None
        resolved_account = (account_id if account_id is not None else oanda_account_id()).strip()
        if not resolved_account:
            resolved_account = discover_practice_account_id(
                token,
                transport=transport,
                base_url=base_url,
            )
        broker = OandaPracticeAdapter(
            account_id=resolved_account,
            api_token=token,
            transport=transport,
            base_url=base_url,
        )
        weekly_limit = resolve_weekly_loss_limit(base_url=base_url)
        daily_limit = resolve_daily_loss_limit(base_url=base_url)
        max_trades = resolve_max_trades_per_day(base_url=base_url)
        news_minutes = resolve_news_blackout_minutes(base_url=base_url)
        if max_spread_pips is _UNSET:
            spread_cap = resolve_practice_spread_cap(base_url=base_url)
        elif max_spread_pips is None:
            spread_cap = None
        else:
            spread_cap = Decimal(max_spread_pips)
            if spread_cap <= 0:
                spread_cap = None
        default_risk = equity_cap * DEFAULT_RISK_FRACTION
        reconciled = reconcile_closed_trades(
            broker=broker,
            journal=journal,
            now=when,
            default_risk=default_risk,
        )

        quote = broker.get_quote(AUTOTRADE_INSTRUMENT)
        candles = broker.get_candles(
            AUTOTRADE_INSTRUMENT,
            CANDLE_GRANULARITY,
            CANDLE_COUNT,
            price="M",
        )
        done = completed_candles(candles)
        spread = spread_in_pips(quote)
        pip_value = gbp_pip_value_per_1000(quote)

        resolved_calendar = calendar
        if resolved_calendar is None:
            resolved_calendar, calendar_client = build_calendar_port(
                transport=calendar_transport,
                cache_path=calendar_cache_path,
            )
        fetched = resolved_calendar.fetch_events(
            start=when - NEWS_TAG_LOOKAROUND,
            end=when + NEWS_TAG_LOOKAROUND,
            instrument=AUTOTRADE_INSTRUMENT,
        )
        calendar_available = not fetched.fail_closed
        calendar_reason = fetched.reason
        news_tags = (
            news_proximity(fetched.events, AUTOTRADE_INSTRUMENT, when)
            if calendar_available
            else news_proximity((), AUTOTRADE_INSTRUMENT, when)
        )

        open_remote = tuple(
            trade
            for trade in broker.list_open_trades(tag=CLIENT_TAG)
            if trade.instrument == AUTOTRADE_INSTRUMENT
        )
        journal_trades = journal.list_trades()
        day_start, day_end = utc_day_bounds(when)
        week_start, week_end = iso_week_bounds(when)
        day_pnl = realized_pnl_between(journal.list_closed_trades(), start=day_start, end=day_end)
        week_pnl = realized_pnl_between(journal.list_closed_trades(), start=week_start, end=week_end)
        day_entries = entries_between(journal_trades, start=day_start, end=day_end)
        week_equity = equity_cap + week_pnl
        daily_limit_cash = None if daily_limit is None else equity_cap * daily_limit
        weekly_limit_cash = (
            None if weekly_limit is None else equity_cap * weekly_limit
        )

        proposal = baseline_candle_signal(
            candles,
            instrument=AUTOTRADE_INSTRUMENT,
            now=when,
        )
        snapshot = {
            "bid": str(quote.bid),
            "ask": str(quote.ask),
            "spread_pips": str(spread),
            "tradeable": quote.tradeable,
            "completed_candles": len(done),
            "signal": proposal.action.value,
            "stop_pips": str(proposal.stop_pips),
            "pip_value_per_1000": str(pip_value),
            "day_pnl": str(day_pnl),
            "week_pnl": str(week_pnl),
            "open_tagged": len(open_remote),
        }

        def maybe_log_candidate(
            *,
            decision_id: str | None = None,
            trade_id: str | None = None,
        ) -> None:
            if research is None or proposal.action not in {Side.BUY, Side.SELL}:
                return
            try:
                log_live_candidate(
                    research,
                    candles=candles,
                    quote=quote,
                    side=proposal.action,
                    stop_pips=proposal.stop_pips,
                    decision_time=when,
                    decision_id=decision_id,
                    trade_id=trade_id,
                    take_profit_r=tp_r,
                    minutes_to_nearest_news=news_tags.minutes_to_nearest_news,
                    in_news_blackout_30m=news_tags.in_news_blackout_30m,
                    in_news_blackout_15m=news_tags.in_news_blackout_15m,
                )
            except Exception:  # noqa: BLE001 — never let research I/O change the paper decision
                return

        def maybe_run_shadow() -> None:
            if research is None or broker is None:
                return
            try:
                run_shadow_cycle(
                    broker=broker,
                    store=research,
                    now=when,
                    virtual_equity=equity_cap,
                    take_profit_r=tp_r,
                    minutes_to_nearest_news=news_tags.minutes_to_nearest_news,
                    in_news_blackout_30m=news_tags.in_news_blackout_30m,
                    in_news_blackout_15m=news_tags.in_news_blackout_15m,
                )
            except Exception:  # noqa: BLE001 — shadow evaluation must not change the paper decision
                return

        maybe_run_shadow()

        def block(reason: str, *, action: Side = Side.HOLD) -> AutotradeResult:
            stored = _journal_decision(
                journal,
                now=when,
                instrument=AUTOTRADE_INSTRUMENT,
                action=action if action is not Side.HOLD else proposal.action,
                allowed=False,
                units=0,
                reasons=(reason,),
                equity=week_equity,
                week_start_equity=equity_cap,
                snapshot=snapshot,
                cycle_key=cycle_key,
            )
            maybe_log_candidate(decision_id=stored.decision_id)
            return _blocked_result(reason=reason, reconciled=reconciled)

        if news_minutes is not None and not calendar_available:
            return finish(
                block(
                    calendar_reason
                    or (
                        "Calendar feed unavailable or malformed; fail closed to HOLD so a "
                        "HIGH-impact blackout cannot be bypassed."
                    )
                )
            )
        if not in_london_ny_session(when):
            return finish(
                block(
                    "Session gate: outside London/NY hours "
                    "(08:00-20:00 Europe/London, weekdays)."
                )
            )
        if quote.tradeable is not True:
            return finish(
                block(
                    "Market-open guard: instrument is not tradeable "
                    "(weekend, holiday, or session close); entry blocked."
                )
            )
        if spread_cap is not None and spread > spread_cap:
            return finish(
                block(
                    f"Max spread guard: live spread {spread} pips exceeds "
                    f"the {spread_cap} pip cap; entry blocked."
                )
            )
        if len(open_remote) >= MAX_OPEN_PER_INSTRUMENT:
            return finish(
                block(
                    f"Max open positions: already {len(open_remote)} open "
                    f"{AUTOTRADE_INSTRUMENT} practice trade(s); cap is "
                    f"{MAX_OPEN_PER_INSTRUMENT}."
                )
            )
        if max_trades is not None and day_entries >= max_trades:
            return finish(
                block(
                    f"Daily trade cap: {day_entries} new trades already opened this UTC day; "
                    f"cap is {max_trades}."
                )
            )
        if weekly_limit is not None and weekly_limit_cash is not None and week_pnl <= -weekly_limit_cash:
            return finish(
                block(
                    f"Weekly drawdown stop: realized P/L {week_pnl} this ISO week "
                    f"meets or exceeds the {weekly_limit:.0%} halt "
                    f"({weekly_limit_cash} of virtual equity {equity_cap}). "
                    "New entries stay blocked until Monday."
                )
            )
        if daily_limit is not None and daily_limit_cash is not None and day_pnl <= -daily_limit_cash:
            return finish(
                block(
                    f"Daily loss stop: realized P/L {day_pnl} today "
                    f"meets or exceeds the {daily_limit:.0%} halt "
                    f"({daily_limit_cash} of virtual equity {equity_cap})."
                )
            )

        overlay_proposal = TradeProposal(
            instrument=proposal.instrument,
            action=proposal.action,
            risk_fraction=DEFAULT_RISK_FRACTION,
            stop_pips=proposal.stop_pips,
            rationale=proposal.rationale,
            source=proposal.source,
        )
        safety = enforce_safety_overlay(
            overlay_proposal,
            equity=week_equity,
            week_start_equity=equity_cap,
            now=when,
            events=fetched.events,
            pip_value_per_1000_units=pip_value,
            paper_mode=True,
            calendar_available=True if news_minutes is None else calendar_available,
            tradeable=quote.tradeable,
            spread_pips=None if spread_cap is None else spread,
            max_spread_pips=spread_cap if spread_cap is not None else DEFAULT_MAX_SPREAD_PIPS,
            virtual_equity_cap=equity_cap,
            weekly_drawdown_limit=weekly_limit,
            news_blackout_minutes=news_minutes,
        )
        if not safety.allowed or safety.final_action is Side.HOLD:
            reason = safety.reasons[0] if safety.reasons else proposal.rationale
            return finish(block(reason, action=proposal.action))

        if not done:
            return finish(block("Need a completed H1 candle before placing a practice order."))

        last_completed = done[-1]
        idem_key = order_idempotency_key(
            AUTOTRADE_INSTRUMENT,
            last_completed.time,
            safety.final_action,
        )
        existing_order = journal.get_order(idem_key)
        existing_remote = broker.find_trade_by_client_id(idem_key)
        if existing_order is not None or existing_remote is not None:
            reason = (
                f"Idempotent skip: a practice order for {idem_key} already exists; "
                "rerunning this hour cannot open a second trade."
            )
            result = block(reason, action=safety.final_action)
            return finish(
                result.model_copy(
                    update={
                        "skipped_duplicate": True,
                        "idempotency_key": idem_key,
                    }
                )
            )

        sized = size_position(
            equity=equity_cap,
            stop_pips=proposal.stop_pips,
            pip_value_per_1000_units=pip_value,
            risk_fraction=DEFAULT_RISK_FRACTION,
        )
        units = sized.units if safety.units <= 0 else min(safety.units, sized.units)
        if units <= 0:
            return finish(block("Sized units floored to zero; trade skipped to stay inside risk."))
        signed = units if safety.final_action is Side.BUY else -units
        take_profit_pips = (Decimal(proposal.stop_pips) * tp_r).quantize(Decimal("0.1"))
        stop_price, take_price = bracket_prices(
            instrument=AUTOTRADE_INSTRUMENT,
            units=signed,
            bid=quote.bid,
            ask=quote.ask,
            stop_pips=proposal.stop_pips,
            take_profit_pips=take_profit_pips,
        )

        run = journal.start_or_resume_run(
            idempotency_key=idem_key,
            now=when,
            instrument=AUTOTRADE_INSTRUMENT,
        )
        decision = _journal_decision(
            journal,
            now=when,
            instrument=AUTOTRADE_INSTRUMENT,
            action=safety.final_action,
            allowed=True,
            units=units,
            reasons=safety.reasons,
            equity=week_equity,
            week_start_equity=equity_cap,
            snapshot={
                **snapshot,
                "units": units,
                "planned_risk": str(sized.risk_amount),
                "stop_loss": stop_price,
                "take_profit": take_price,
                "take_profit_pips": str(take_profit_pips),
                "idempotency_key": idem_key,
            },
            cycle_key=cycle_key,
        )
        journal.record_order_intent(
            PaperOrderRecord(
                order_row_id=str(uuid.uuid4()),
                run_id=run.run_id,
                decision_id=decision.decision_id,
                idempotency_key=idem_key,
                instrument=AUTOTRADE_INSTRUMENT,
                units=signed,
                status=OrderIntentStatus.INTENT,
                created_at=when,
            )
        )
        order = broker.place_paper_order(
            PaperOrderRequest(
                instrument=AUTOTRADE_INSTRUMENT,
                units=signed,
                stop_pips=proposal.stop_pips,
                take_profit_pips=take_profit_pips,
                client_extensions=ClientExtensions(
                    id=idem_key,
                    tag=CLIENT_TAG,
                    comment=sanitize_client_id(cycle_key)[:128],
                ),
            )
        )
        journal.mark_order_submitted(
            idempotency_key=idem_key,
            broker_order_id=order.order_id,
            fill_price=order.fill_price,
        )
        trade_id = str(uuid.uuid4())
        journal.record_trade_entry(
            JournalTrade(
                trade_id=trade_id,
                run_id=run.run_id,
                decision_id=decision.decision_id,
                idempotency_key=idem_key,
                instrument=AUTOTRADE_INSTRUMENT,
                side=safety.final_action,
                units=units,
                entry_price=order.fill_price,
                entry_at=when,
                stop_pips=proposal.stop_pips,
                risk_amount=sized.risk_amount,
                status=TradeStatus.OPEN,
            )
        )
        journal.complete_run(idempotency_key=idem_key, now=when)
        maybe_log_candidate(decision_id=decision.decision_id, trade_id=trade_id)

        lines = (
            "Market-intel autotrade — PAPER/PRACTICE ONLY",
            "Live trading is impossible. fxtrade hosts are rejected.",
            f"Decision     : {safety.final_action.value}",
            f"Instrument   : {AUTOTRADE_INSTRUMENT}",
            f"Units        : {units}",
            f"Planned risk : £{sized.risk_amount}",
            f"Stop / TP    : {stop_price} / {take_price} ({proposal.stop_pips} pips, {tp_r}R)",
            f"Order id     : {order.order_id}",
            f"Idempotency  : {idem_key}",
            f"Reconciled   : {reconciled} newly closed trade(s)",
            f"Signal       : {proposal.rationale}",
        )
        return finish(
            AutotradeResult(
                decision="TRADE",
                action=safety.final_action.value,
                reason=safety.reasons[-1] if safety.reasons else "Overlay approved paper order.",
                reasons=safety.reasons,
                order_id=order.order_id,
                units=units,
                planned_risk=str(sized.risk_amount),
                stop_loss=stop_price,
                take_profit=take_price,
                stop_pips=str(proposal.stop_pips),
                take_profit_pips=str(take_profit_pips),
                idempotency_key=idem_key,
                reconciled_closed=reconciled,
                summary_lines=lines,
            )
        )
    except LiveTradingDisabledError as exc:
        reason = redact_text(str(exc), extra_secrets=secrets)
        return finish(
            AutotradeResult(
                ok=False,
                decision="ERROR",
                action="HOLD",
                reason=reason,
                reasons=(reason,),
                exit_code=1,
                summary_lines=("Market-intel autotrade — refused", reason),
            )
        )
    except Exception as exc:  # noqa: BLE001 — never leak the token
        reason = redact_text(f"autotrade failed: {exc}", extra_secrets=secrets)
        return finish(
            AutotradeResult(
                ok=False,
                decision="ERROR",
                action="HOLD",
                reason=reason,
                reasons=(reason,),
                exit_code=1,
                summary_lines=("Market-intel autotrade — error", reason),
            )
        )
    finally:
        if broker is not None:
            broker.close()
        if calendar_client is not None:
            calendar_client.close()
        if research is not None:
            research.close()
        journal.close()


def collect_autotrade_status(
    *,
    journal_file: str | None = None,
    api_token: str | None = None,
    account_id: str | None = None,
    transport: httpx.BaseTransport | None = None,
    now: datetime | None = None,
    virtual_equity: Decimal | None = None,
    base_url: str = PRACTICE_BASE_URL,
) -> AutotradeStatus:
    when = now or datetime.now(timezone.utc)
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    path = autotrade_journal_path(journal_file)
    equity_cap = (
        Decimal(virtual_equity)
        if virtual_equity is not None
        else Decimal(autotrade_virtual_equity())
    )
    journal = SqliteTradeJournal(path)
    try:
        closed = journal.list_closed_trades()
        metrics = compute_expectancy_metrics(
            closed,
            week_start_equity=equity_cap,
            current_equity=equity_cap,
            starting_equity=equity_cap,
        )
        day_start, day_end = utc_day_bounds(when)
        week_start, week_end = iso_week_bounds(when)
        trades = journal.list_trades()
        week_pnl = realized_pnl_between(closed, start=week_start, end=week_end)
        day_pnl = realized_pnl_between(closed, start=day_start, end=day_end)
        weekly_limit = resolve_weekly_loss_limit(base_url=base_url)
        daily_limit = resolve_daily_loss_limit(base_url=base_url)
        realized_r = sum((Decimal(trade.r_multiple) for trade in closed if trade.r_multiple is not None), Decimal("0"))
        open_trade: dict[str, Any] | None = None
        token = (api_token if api_token is not None else oanda_api_token()).strip()
        if token:
            _reject_live_url(base_url)
            resolved = (account_id if account_id is not None else oanda_account_id()).strip()
            if not resolved:
                resolved = discover_practice_account_id(token, transport=transport, base_url=base_url)
            with OandaPracticeAdapter(
                account_id=resolved,
                api_token=token,
                transport=transport,
                base_url=base_url,
            ) as broker:
                tagged = [
                    trade
                    for trade in broker.list_open_trades(tag=CLIENT_TAG)
                    if trade.instrument == AUTOTRADE_INSTRUMENT
                ]
                if tagged:
                    current = tagged[0]
                    open_trade = {
                        "trade_id": current.trade_id,
                        "instrument": current.instrument,
                        "units": current.units,
                        "entry_price": str(current.entry_price),
                        "client_id": current.client_id,
                    }
        if open_trade is None:
            journal_open = [
                trade
                for trade in journal.list_open_trades()
                if trade.instrument == AUTOTRADE_INSTRUMENT
            ]
            if journal_open:
                current_j = journal_open[0]
                open_trade = {
                    "trade_id": current_j.trade_id,
                    "instrument": current_j.instrument,
                    "units": current_j.units,
                    "entry_price": None if current_j.entry_price is None else str(current_j.entry_price),
                    "client_id": current_j.idempotency_key,
                }
        average_r = metrics.expectancy_r
        return AutotradeStatus(
            open_trade=open_trade,
            today_trades=entries_between(trades, start=day_start, end=day_end),
            week_trades=entries_between(trades, start=week_start, end=week_end),
            realized_r=str(realized_r),
            win_rate=f"{metrics.win_rate:.2%}",
            average_r=str(average_r),
            expectancy_r=str(metrics.expectancy_r),
            closed_trades=metrics.total_trades,
            weekly_stop_active=(
                False
                if weekly_limit is None
                else week_pnl <= -(equity_cap * weekly_limit)
            ),
            daily_stop_active=(
                False
                if daily_limit is None
                else day_pnl <= -(equity_cap * daily_limit)
            ),
            weekly_loss_limit="disabled" if weekly_limit is None else str(weekly_limit),
            journal_path=path,
        )
    finally:
        journal.close()


def format_status(status: AutotradeStatus) -> tuple[str, ...]:
    open_line = "none"
    if status.open_trade:
        open_line = (
            f"{status.open_trade.get('instrument')} units={status.open_trade.get('units')} "
            f"entry={status.open_trade.get('entry_price')} id={status.open_trade.get('trade_id')}"
        )
    return (
        "Market-intel autotrade status — PAPER/PRACTICE ONLY",
        f"Journal      : {status.journal_path}",
        f"Open trade   : {open_line}",
        f"Today trades : {status.today_trades}",
        f"Week trades  : {status.week_trades}",
        f"Closed       : {status.closed_trades} / {status.target_trades} toward the sample",
        f"Realized R   : {status.realized_r}",
        f"Win rate     : {status.win_rate}",
        f"Average R    : {status.average_r}",
        f"Expectancy R : {status.expectancy_r}",
        f"Weekly stop  : {'ACTIVE' if status.weekly_stop_active else 'clear'} "
        f"(limit {status.weekly_loss_limit})",
        f"Daily stop   : {'ACTIVE' if status.daily_stop_active else 'clear'}",
    )


def run_autotrade_status(
    *,
    journal_file: str | None = None,
    api_token: str | None = None,
    account_id: str | None = None,
    transport: httpx.BaseTransport | None = None,
    now: datetime | None = None,
    emit_json: bool = False,
    out: Callable[[str], None] | None = None,
    base_url: str = PRACTICE_BASE_URL,
) -> int:
    printer = out or print
    token = (api_token if api_token is not None else oanda_api_token()).strip()
    secrets = (token,) if token else ()
    try:
        status = collect_autotrade_status(
            journal_file=journal_file,
            api_token=token or None,
            account_id=account_id,
            transport=transport,
            now=now,
            base_url=base_url,
        )
    except Exception as exc:  # noqa: BLE001
        printer(redact_text(f"autotrade-status failed: {exc}", extra_secrets=secrets))
        return 1
    for line in format_status(status):
        printer(redact_text(line, extra_secrets=secrets))
    if emit_json:
        printer(
            redact_text(
                json.dumps(redact_payload(status.model_dump(mode="json"), extra_secrets=secrets), indent=2),
                extra_secrets=secrets,
            )
        )
    return 0
