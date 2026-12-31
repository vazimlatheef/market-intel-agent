"""Data-quality checks for shadow fills.

A shadow trade is a virtual market order. Its entry_time must be the
decision time, and its recorded spread must match the live quote used
to price that order. Rows that fail these invariants are look-ahead or
stale-price artefacts and must not be treated as executable results.
"""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal

from market_intel.ml.models import CandleFeature, FeatureSource
from market_intel.models import Quote, Side, pip_size_for, spread_in_pips
from market_intel.shadow.models import (
    SHADOW_LEGACY_VERSION,
    SHADOW_STRATEGY_VERSION,
    ShadowTrade,
)

ENTRY_TIME_TOLERANCE = timedelta(seconds=2)
SPREAD_MATCH_TOLERANCE_PIPS = Decimal("0.05")
LIVE_SPREAD_TOLERANCE_PIPS = Decimal("0.5")
DEMO_QUOTE_MATCH_WINDOW = timedelta(minutes=2)


def parse_strategy_version(version: str) -> tuple[int, int, int]:
    parts = version.strip().split(".")
    numbers = [int(part) for part in parts[:3]]
    while len(numbers) < 3:
        numbers.append(0)
    return numbers[0], numbers[1], numbers[2]


def is_legacy_shadow_version(version: str) -> bool:
    """True for pre-fix rows that filled at the completed candle close."""

    try:
        return parse_strategy_version(version) < parse_strategy_version(SHADOW_STRATEGY_VERSION)
    except ValueError:
        return version == SHADOW_LEGACY_VERSION or version != SHADOW_STRATEGY_VERSION


def implied_spread_pips(trade: ShadowTrade) -> Decimal:
    width = Decimal(trade.entry_ask) - Decimal(trade.entry_bid)
    if width < 0:
        width = Decimal("0")
    return width / pip_size_for(trade.instrument)


def feature_spread_pips(feature: CandleFeature) -> Decimal:
    width = Decimal(feature.entry_ask) - Decimal(feature.entry_bid)
    if width < 0:
        width = Decimal("0")
    return width / pip_size_for(feature.instrument)


def matching_demo_feature(
    trade: ShadowTrade,
    features: tuple[CandleFeature, ...],
) -> CandleFeature | None:
    """Return the demo feature logged in the same autotrade cycle, if any."""

    best: CandleFeature | None = None
    best_delta: timedelta | None = None
    for feature in features:
        if feature.source is not FeatureSource.DEMO:
            continue
        if feature.instrument != trade.instrument:
            continue
        delta = abs(feature.decision_time - trade.decision_time)
        if delta > DEMO_QUOTE_MATCH_WINDOW:
            continue
        if best is None or best_delta is None or delta < best_delta:
            best = feature
            best_delta = delta
    return best


def shadow_invariant_violations(
    trade: ShadowTrade,
    *,
    live_quote: Quote | None = None,
    live_spread_pips: Decimal | None = None,
) -> tuple[str, ...]:
    """Return human-readable invariant failures for one shadow trade."""

    reasons: list[str] = []
    if trade.entry_time < trade.decision_time - ENTRY_TIME_TOLERANCE:
        reasons.append(
            "entry_time is earlier than decision_time; a market order cannot "
            "fill before the decision that placed it"
        )
    implied = implied_spread_pips(trade)
    if abs(Decimal(trade.spread_pips) - implied) > SPREAD_MATCH_TOLERANCE_PIPS:
        reasons.append("spread_pips does not match recorded entry_bid/entry_ask")
    quoted_spread = live_spread_pips
    if live_quote is not None:
        quoted_spread = spread_in_pips(live_quote)
        expected_entry = live_quote.ask if trade.side is Side.BUY else live_quote.bid
        if Decimal(trade.entry_bid) != Decimal(live_quote.bid) or Decimal(trade.entry_ask) != Decimal(
            live_quote.ask
        ):
            reasons.append("entry bid/ask does not match the live quote at decision time")
        if Decimal(trade.entry_price) != Decimal(expected_entry):
            reasons.append("entry_price is not the live executable side of the quote")
    if quoted_spread is not None and abs(Decimal(trade.spread_pips) - Decimal(quoted_spread)) > (
        LIVE_SPREAD_TOLERANCE_PIPS
    ):
        reasons.append("recorded spread is implausible versus the live quote")
    return tuple(reasons)


def require_shadow_invariants(
    trade: ShadowTrade,
    *,
    live_quote: Quote | None = None,
) -> None:
    violations = shadow_invariant_violations(trade, live_quote=live_quote)
    if violations:
        joined = "; ".join(violations)
        raise ValueError(f"Shadow trade {trade.trade_id} failed data-quality invariants: {joined}")


def stored_shadow_violations(store: object) -> tuple[tuple[ShadowTrade, tuple[str, ...]], ...]:
    """Scan persisted shadow rows, joining demo live quotes when they exist."""

    features = store.list_features(source=FeatureSource.DEMO.value)  # type: ignore[attr-defined]
    found: list[tuple[ShadowTrade, tuple[str, ...]]] = []
    for trade in store.list_shadow_trades():  # type: ignore[attr-defined]
        feature = matching_demo_feature(trade, features)
        live_spread = None if feature is None else feature_spread_pips(feature)
        reasons = shadow_invariant_violations(trade, live_spread_pips=live_spread)
        if reasons:
            found.append((trade, reasons))
    return tuple(found)


def count_stored_shadow_violations(store: object) -> int:
    return len(stored_shadow_violations(store))
