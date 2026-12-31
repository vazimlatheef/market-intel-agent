"""Print a per-strategy shadow comparison from research.sqlite."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Callable

from market_intel.config import research_db_path
from market_intel.ml.sqlite import SqliteResearchStore
from market_intel.shadow.invariants import (
    count_stored_shadow_violations,
    is_legacy_shadow_version,
)
from market_intel.shadow.models import (
    SHADOW_STRATEGIES,
    ShadowNewsWindowStats,
    ShadowStatus,
    ShadowStrategyStats,
    ShadowTrade,
    ShadowTradeStatus,
)


def _closed_stats(label: str, trades: tuple[ShadowTrade, ...]) -> ShadowNewsWindowStats:
    closed = tuple(
        trade
        for trade in trades
        if trade.status is not ShadowTradeStatus.OPEN and trade.net_r is not None
    )
    wins = sum(1 for trade in closed if trade.net_r is not None and trade.net_r > 0)
    total_r = sum((trade.net_r or Decimal("0") for trade in closed), Decimal("0"))
    closed_count = len(closed)
    win_rate = (Decimal(wins) / Decimal(closed_count)) if closed_count else Decimal("0")
    expectancy = (total_r / Decimal(closed_count)) if closed_count else Decimal("0")
    return ShadowNewsWindowStats(
        label=label,
        closed_count=closed_count,
        win_rate=win_rate,
        total_r=total_r,
        expectancy_r=expectancy,
    )


def _visible_trades(
    trades: tuple[ShadowTrade, ...],
    *,
    include_legacy: bool,
) -> tuple[tuple[ShadowTrade, ...], int]:
    if include_legacy:
        return trades, 0
    visible = tuple(trade for trade in trades if not is_legacy_shadow_version(trade.strategy_version))
    return visible, len(trades) - len(visible)


def collect_shadow_status(
    store: SqliteResearchStore,
    *,
    research_path: str,
    include_legacy: bool = False,
) -> ShadowStatus:
    stored = store.list_shadow_trades()
    trades, excluded = _visible_trades(stored, include_legacy=include_legacy)
    rows: list[ShadowStrategyStats] = []
    for name in SHADOW_STRATEGIES:
        subset = tuple(trade for trade in trades if trade.strategy_name == name)
        opened = tuple(trade for trade in subset if trade.status is ShadowTradeStatus.OPEN)
        closed = tuple(trade for trade in subset if trade.status is not ShadowTradeStatus.OPEN)
        wins = sum(1 for trade in closed if trade.net_r is not None and trade.net_r > 0)
        total_r = sum((trade.net_r or Decimal("0") for trade in closed), Decimal("0"))
        closed_count = len(closed)
        win_rate = (Decimal(wins) / Decimal(closed_count)) if closed_count else Decimal("0")
        expectancy = (total_r / Decimal(closed_count)) if closed_count else Decimal("0")
        spread_values = tuple(trade.spread_cost_r for trade in subset)
        avg_spread = (
            sum(spread_values, Decimal("0")) / Decimal(len(spread_values))
            if spread_values
            else Decimal("0")
        )
        rows.append(
            ShadowStrategyStats(
                strategy_name=name,
                open_count=len(opened),
                closed_count=closed_count,
                win_rate=win_rate,
                total_r=total_r,
                expectancy_r=expectancy,
                average_spread_cost_r=avg_spread,
            )
        )
    tagged = tuple(
        trade
        for trade in trades
        if trade.in_news_blackout_30m is not None or trade.in_news_blackout_15m is not None
    )
    news_windows: tuple[ShadowNewsWindowStats, ...] = ()
    if tagged:
        news_windows = (
            _closed_stats("inside ±30m", tuple(trade for trade in tagged if trade.in_news_blackout_30m)),
            _closed_stats(
                "outside ±30m",
                tuple(trade for trade in tagged if trade.in_news_blackout_30m is False),
            ),
            _closed_stats("inside ±15m", tuple(trade for trade in tagged if trade.in_news_blackout_15m)),
            _closed_stats(
                "outside ±15m",
                tuple(trade for trade in tagged if trade.in_news_blackout_15m is False),
            ),
        )
    return ShadowStatus(
        research_path=research_path,
        strategies=tuple(rows),
        news_windows=news_windows,
        include_legacy=include_legacy,
        excluded_legacy_count=excluded,
        invariant_violations=count_stored_shadow_violations(store),
    )


def format_shadow_status(status: ShadowStatus) -> tuple[str, ...]:
    scope = (
        "including legacy 1.0.0 candle-close fills"
        if status.include_legacy
        else "live-quote fills only (legacy 1.0.0 rows excluded)"
    )
    lines = [
        "Market-intel shadow status — PAPER/PRACTICE ONLY",
        f"Research DB : {status.research_path}",
        f"Fill model  : {scope}",
        f"Legacy rows : {status.excluded_legacy_count} excluded"
        if not status.include_legacy
        else "Legacy rows : included by --include-legacy",
        f"Invariant violations : {status.invariant_violations} stored shadow row(s)",
        "Strategy                         Open  Closed  Win rate  Total R  Expectancy R  Avg spread R",
    ]
    for row in status.strategies:
        lines.append(
            f"{row.strategy_name:<32} {row.open_count:>4}  {row.closed_count:>6}  "
            f"{row.win_rate:>7.2%}  {row.total_r:>7}  {row.expectancy_r:>12}  "
            f"{row.average_spread_cost_r:>12}"
        )
    if status.news_windows:
        lines.append("News windows (tagged closed trades):")
        for row in status.news_windows:
            lines.append(
                f"  {row.label:<16} closed={row.closed_count:<4} win={row.win_rate:.0%} "
                f"R={row.total_r} exp={row.expectancy_r}"
            )
    return tuple(lines)


def run_shadow_status(
    *,
    research_file: str | None = None,
    emit_json: bool = False,
    include_legacy: bool = False,
    out: Callable[[str], None] | None = None,
) -> int:
    printer = out or print
    path = research_db_path(research_file)
    store = SqliteResearchStore(path)
    try:
        status = collect_shadow_status(
            store,
            research_path=path,
            include_legacy=include_legacy,
        )
        for line in format_shadow_status(status):
            printer(line)
        if emit_json:
            printer(json.dumps(status.model_dump(mode="json"), indent=2, default=str))
        return 0
    finally:
        store.close()
