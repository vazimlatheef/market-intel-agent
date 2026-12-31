"""Collect, persist, and print the practice leverage replay report."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Callable

from market_intel.config import research_db_path
from market_intel.leverage.engine import news_window_stats, simulate_all_tiers
from market_intel.leverage.models import ClosedSimTrade, LeverageReport, LeverageTierSummary
from market_intel.ml.labeler import LABEL_VERSION
from market_intel.ml.sqlite import SqliteResearchStore
from market_intel.shadow.invariants import is_legacy_shadow_version
from market_intel.shadow.models import ShadowTradeStatus


def _mid(bid: Decimal, ask: Decimal) -> Decimal:
    mid = (Decimal(bid) + Decimal(ask)) / Decimal("2")
    return mid if mid > 0 else Decimal("1.27")


def collect_closed_sim_trades(
    store: SqliteResearchStore,
    *,
    now: datetime,
    days: int | None = None,
    include_legacy: bool = False,
) -> tuple[ClosedSimTrade, ...]:
    cutoff = None if days is None else now - timedelta(days=days)
    rows: list[ClosedSimTrade] = []

    features = {feature.feature_id: feature for feature in store.list_features()}
    for outcome in store.list_outcomes(label_version=LABEL_VERSION):
        feature = features.get(outcome.feature_id)
        if feature is None:
            continue
        stamp = feature.decision_time
        if cutoff is not None and stamp < cutoff:
            continue
        rows.append(
            ClosedSimTrade(
                source=f"backfill:{feature.source.value}",
                strategy_name=feature.strategy_name,
                source_trade_id=feature.feature_id,
                entry_time=stamp,
                exit_time=outcome.exit_time,
                net_r=outcome.net_r,
                stop_pips=feature.stop_pips,
                mid_price=_mid(feature.entry_bid, feature.entry_ask),
                minutes_to_nearest_news=feature.minutes_to_nearest_news,
                in_news_blackout_30m=feature.in_news_blackout_30m,
                in_news_blackout_15m=feature.in_news_blackout_15m,
            )
        )

    for trade in store.list_shadow_trades():
        if not include_legacy and is_legacy_shadow_version(trade.strategy_version):
            continue
        if trade.status is ShadowTradeStatus.OPEN or trade.net_r is None:
            continue
        stamp = trade.entry_time
        if cutoff is not None and stamp < cutoff:
            continue
        rows.append(
            ClosedSimTrade(
                source="shadow",
                strategy_name=trade.strategy_name,
                source_trade_id=trade.trade_id,
                entry_time=stamp,
                exit_time=trade.exit_time,
                net_r=trade.net_r,
                stop_pips=trade.stop_pips,
                mid_price=_mid(trade.entry_bid, trade.entry_ask),
                minutes_to_nearest_news=trade.minutes_to_nearest_news,
                in_news_blackout_30m=trade.in_news_blackout_30m,
                in_news_blackout_15m=trade.in_news_blackout_15m,
            )
        )
    return tuple(rows)


def collect_leverage_report(
    store: SqliteResearchStore,
    *,
    research_path: str,
    now: datetime | None = None,
    days: int | None = None,
    include_legacy: bool = False,
) -> LeverageReport:
    when = now or datetime.now(timezone.utc)
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    trades = collect_closed_sim_trades(
        store,
        now=when,
        days=days,
        include_legacy=include_legacy,
    )
    grouped: dict[tuple[str, str], list[ClosedSimTrade]] = {}
    for trade in trades:
        grouped.setdefault((trade.source, trade.strategy_name), []).append(trade)

    persisted: list = []
    summaries: list[LeverageTierSummary] = []
    for key in sorted(grouped):
        subset = tuple(grouped[key])
        rows, tier_summaries = simulate_all_tiers(subset)
        persisted.extend(rows)
        summaries.extend(tier_summaries)
    store.replace_leverage_simulations(tuple(persisted))
    return LeverageReport(
        research_path=research_path,
        days=days,
        summaries=tuple(summaries),
        news_windows=news_window_stats(trades),
    )


def format_leverage_report(report: LeverageReport) -> tuple[str, ...]:
    window = "all history" if report.days is None else f"last {report.days} day(s)"
    lines = [
        "Market-intel leverage report — PAPER/PRACTICE ONLY",
        "Live trading is impossible. This is a virtual £100 replay.",
        f"Research DB : {report.research_path}",
        f"Window      : {window}",
        "Shadow fills: live-quote rows only unless --include-legacy is set",
        "FCA cap     : 30:1 notional / 50% margin floor",
        "Strategy                     Tier  Final £   Net £    DD%    Avg lev  Result",
    ]
    if not report.summaries:
        lines.append("No closed shadow or labeled backfill trades in this window.")
    for row in report.summaries:
        result = "BLOWN" if row.blown_up else "SURVIVED"
        name = f"{row.strategy_name[:20]:<20} {row.source[:8]:<8}"
        lines.append(
            f"{name} {row.tier:<5} {row.final_equity:>8.2f} {row.net_pnl:>7.2f} "
            f"{(row.max_drawdown * 100):>6.1f} {row.average_leverage:>7.2f}x {result}"
        )
    if report.news_windows:
        lines.append("News windows (tagged trades only):")
        for row in report.news_windows:
            lines.append(
                f"  {row.label:<24} n={row.trades:<4} win={row.win_rate:.0%} "
                f"R={row.total_r} exp={row.expectancy_r}"
            )
    return tuple(lines)


def run_leverage_report(
    *,
    research_file: str | None = None,
    days: int | None = None,
    emit_json: bool = False,
    now: datetime | None = None,
    include_legacy: bool = False,
    out: Callable[[str], None] | None = None,
) -> int:
    printer = out or print
    if days is not None and days <= 0:
        printer("leverage-report requires --days to be a positive integer.")
        return 1
    path = research_db_path(research_file)
    store = SqliteResearchStore(path)
    try:
        report = collect_leverage_report(
            store,
            research_path=path,
            now=now,
            days=days,
            include_legacy=include_legacy,
        )
        for line in format_leverage_report(report):
            printer(line)
        if emit_json:
            printer(json.dumps(report.model_dump(mode="json"), indent=2, default=str))
        return 0
    finally:
        store.close()
