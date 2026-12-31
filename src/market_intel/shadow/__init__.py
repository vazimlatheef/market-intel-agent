"""Multi-strategy shadow evaluation for practice-only GBP/USD comparison.

Shadow trades never reach OANDA. Each candidate strategy is scored on
completed candles, filled at the live decision-time bid/ask, and
persisted in the research SQLite file.
"""

from market_intel.shadow.models import SHADOW_STRATEGIES, ShadowStatus, ShadowTrade

__all__ = [
    "SHADOW_STRATEGIES",
    "ShadowStatus",
    "ShadowTrade",
]
