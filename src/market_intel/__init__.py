"""Paper-only market intelligence and automated paper-trading system.

Module 1 ships a hexagonal core: broker adapters at the edge, deterministic
risk and calendar rules in the centre, and an intel agent that may advise
but never place orders or bypass safety limits.

Module 2 adds a SQLite trade journal with resumable idempotent paper runs,
a resilient economic-calendar client, expectancy metrics, and golden evals.

Module 3 adds an OpenAI-compatible LLM runner, versioned prompts, model
routing/fallback, token/cost/latency traces, and paper-only TradingView intake.

Module 4 adds OANDA atomic brackets, clientExtensions idempotency, native
candles, execution-time spread/market-open guards, a virtual equity cap,
and a read-only practice probe.

Module 5 adds an hourly paper autotrade cycle on the OANDA practice host,
journaled gates, closed-trade reconciliation, and expectancy tracking.

Module 6 adds a separate SQLite research store, shared candle features,
historical backfill with conservative labels, and live demo feature logging.

Practice testing clamps OANDA candle windows, allows a practice-only weekly
loss-cap override, and scores five GBP/USD strategies in shadow mode.

Module 8 adds a practice-only rule-testing lab: optional demo overrides for
daily loss, trade count, spread, and news blackout, news-window tags on
research rows, and a virtual multi-tier leverage replay. Default safety
gates stay unchanged when the new environment variables are unset.
"""

from market_intel.exceptions import LiveTradingDisabledError, MarketIntelError, RiskLimitError

__all__ = [
    "LiveTradingDisabledError",
    "MarketIntelError",
    "RiskLimitError",
]

__version__ = "0.8.0"
