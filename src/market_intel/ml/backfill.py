"""Historical practice-only backfill: MBA H1 candles → features + labels."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Callable

import httpx

from market_intel.adapters.oanda import (
    PRACTICE_BASE_URL,
    OandaPracticeAdapter,
    _reject_live_url,
    bracket_prices,
    discover_practice_account_id,
)
from market_intel.config import oanda_account_id, oanda_api_token, research_db_path
from market_intel.exceptions import LiveTradingDisabledError
from market_intel.intel.calendar import NEWS_TAG_LOOKAROUND, news_proximity
from market_intel.intel.calendar_port import CalendarPort
from market_intel.ml.features import (
    FEATURE_VERSION,
    MIN_FEATURE_CANDLES,
    STRATEGY_NAME,
    STRATEGY_VERSION,
    extract_setup_features,
    feature_idempotency_key,
)
from market_intel.ml.labeler import LABEL_VERSION, label_setup
from market_intel.ml.models import CandleFeature, FeatureSource
from market_intel.ml.sqlite import SqliteResearchStore
from market_intel.models import Candle, MbaCandle, Side, pip_size_for
from market_intel.observability.redact import redact_text
from market_intel.signals.candles import baseline_candle_signal

BACKFILL_INSTRUMENT = "GBP_USD"
BACKFILL_GRANULARITY = "H1"
WARMUP_DAYS = 14
LABEL_TAIL_DAYS = 3
TAKE_PROFIT_R = Decimal("2")


def mba_to_mid_candles(rows: tuple[MbaCandle, ...]) -> tuple[Candle, ...]:
    return tuple(
        Candle(
            instrument=row.instrument,
            granularity=row.granularity,
            time=row.time,
            open=row.mid_open,
            high=row.mid_high,
            low=row.mid_low,
            close=row.mid_close,
            volume=row.volume,
            complete=row.complete,
            price="M",
        )
        for row in rows
    )


def _decision_time(candle: MbaCandle) -> datetime:
    return candle.time + timedelta(hours=1)


def run_ml_backfill(
    *,
    days: int = 180,
    research_file: str | None = None,
    api_token: str | None = None,
    account_id: str | None = None,
    transport: httpx.BaseTransport | None = None,
    now: datetime | None = None,
    base_url: str = PRACTICE_BASE_URL,
    calendar: CalendarPort | None = None,
    out: Callable[[str], None] | None = None,
) -> int:
    printer = out or print
    token = (api_token if api_token is not None else oanda_api_token()).strip()
    secrets = (token,) if token else ()
    when = now or datetime.now(timezone.utc)
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    if days <= 0:
        printer("ml-backfill requires --days to be a positive integer.")
        return 1
    try:
        _reject_live_url(base_url)
    except LiveTradingDisabledError as exc:
        printer(redact_text(str(exc), extra_secrets=secrets))
        return 1
    if not token:
        printer("OANDA_API_TOKEN is required for ml-backfill. No request was sent.")
        return 1

    path = research_db_path(research_file)
    window_start = when - timedelta(days=days)
    fetch_start = window_start - timedelta(days=WARMUP_DAYS)
    # OANDA v20 rejects candle `to` values in the future. LABEL_TAIL_DAYS is
    # the labeling horizon we *want*, but those bars do not exist yet, so the
    # fetch stops at `when`. Recent setups stay unlabeled until later bars print.
    fetch_end = when
    store = SqliteResearchStore(path)
    broker: OandaPracticeAdapter | None = None
    written_features = 0
    written_outcomes = 0
    skipped_unlabeled = 0
    try:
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
        mba = broker.get_mba_candles(
            BACKFILL_INSTRUMENT,
            BACKFILL_GRANULARITY,
            start=fetch_start,
            end=fetch_end,
            now=when,
        )
        completed = tuple(row for row in mba if row.complete is True)
        mids = mba_to_mid_candles(completed)
        calendar_events = ()
        if calendar is not None:
            try:
                fetched = calendar.fetch_events(
                    start=window_start - NEWS_TAG_LOOKAROUND,
                    end=when + NEWS_TAG_LOOKAROUND,
                    instrument=BACKFILL_INSTRUMENT,
                )
                if not fetched.fail_closed:
                    calendar_events = fetched.events
            except Exception:  # noqa: BLE001 — missing news tags must not fail the backfill
                calendar_events = ()
        for index, bar in enumerate(completed):
            decision_at = _decision_time(bar)
            if decision_at < window_start or decision_at > when:
                continue
            history_mid = mids[: index + 1]
            if len(history_mid) < MIN_FEATURE_CANDLES:
                continue
            proposal = baseline_candle_signal(
                history_mid,
                instrument=BACKFILL_INSTRUMENT,
                now=decision_at,
            )
            if proposal.action not in {Side.BUY, Side.SELL}:
                continue
            spread = (bar.ask_close - bar.bid_close) / pip_size_for(BACKFILL_INSTRUMENT)
            features = extract_setup_features(
                history_mid,
                side=proposal.action,
                spread_pips=spread,
                stop_pips=proposal.stop_pips,
                decision_time=decision_at,
            )
            signed = 1 if proposal.action is Side.BUY else -1
            stop_price, target_price = bracket_prices(
                instrument=BACKFILL_INSTRUMENT,
                units=signed,
                bid=bar.bid_close,
                ask=bar.ask_close,
                stop_pips=proposal.stop_pips,
                take_profit_pips=(proposal.stop_pips * TAKE_PROFIT_R).quantize(Decimal("0.1")),
            )
            key = feature_idempotency_key(
                instrument=BACKFILL_INSTRUMENT,
                timeframe=BACKFILL_GRANULARITY,
                candle_open_time=bar.time,
                strategy_name=STRATEGY_NAME,
                strategy_version=STRATEGY_VERSION,
                feature_version=FEATURE_VERSION,
                side=proposal.action,
                source=FeatureSource.BACKTEST.value,
            )
            already = store.get_feature_by_key(key)
            tags = news_proximity(calendar_events, BACKFILL_INSTRUMENT, decision_at)
            stored = store.record_feature(
                CandleFeature(
                    feature_id=str(uuid.uuid4()),
                    idempotency_key=key,
                    instrument=BACKFILL_INSTRUMENT,
                    timeframe=BACKFILL_GRANULARITY,
                    candle_open_time=bar.time,
                    decision_time=decision_at,
                    strategy_name=STRATEGY_NAME,
                    strategy_version=STRATEGY_VERSION,
                    feature_version=FEATURE_VERSION,
                    side=proposal.action,
                    source=FeatureSource.BACKTEST,
                    features=features,
                    entry_bid=bar.bid_close,
                    entry_ask=bar.ask_close,
                    stop_price=Decimal(stop_price),
                    target_price=Decimal(target_price),
                    stop_pips=proposal.stop_pips,
                    minutes_to_nearest_news=tags.minutes_to_nearest_news,
                    in_news_blackout_30m=tags.in_news_blackout_30m,
                    in_news_blackout_15m=tags.in_news_blackout_15m,
                )
            )
            if already is None:
                written_features += 1
            future = completed[index + 1 :]
            outcome = label_setup(
                feature_id=stored.feature_id,
                side=proposal.action,
                instrument=BACKFILL_INSTRUMENT,
                stop_pips=proposal.stop_pips,
                future_candles=future,
            )
            if outcome is None:
                skipped_unlabeled += 1
                continue
            before = store.get_outcome(stored.feature_id, LABEL_VERSION)
            store.record_outcome(outcome)
            if before is None:
                written_outcomes += 1
        printer("Market-intel ML backfill — PRACTICE CANDLES ONLY")
        printer(f"Research DB     : {path}")
        printer(f"Window days     : {days}")
        printer(f"MBA candles     : {len(completed)} completed")
        printer(f"Features stored : {written_features} new / {len(store.list_features(source='backtest'))} backtest total")
        printer(f"Outcomes stored : {written_outcomes} new")
        printer(f"Unlabeled yet   : {skipped_unlabeled}")
        return 0
    except LiveTradingDisabledError as exc:
        printer(redact_text(str(exc), extra_secrets=secrets))
        return 1
    except Exception as exc:  # noqa: BLE001 — never leak the token
        printer(redact_text(f"ml-backfill failed: {exc}", extra_secrets=secrets))
        return 1
    finally:
        if broker is not None:
            broker.close()
        store.close()
