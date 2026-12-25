"""Paper-only market intelligence and automated paper-trading system.

Module 1 ships a hexagonal core: broker adapters at the edge, deterministic
risk and calendar rules in the centre, and an intel agent that may advise
but never place orders or bypass safety limits.
"""

from market_intel.exceptions import LiveTradingDisabledError, MarketIntelError, RiskLimitError

__all__ = [
    "LiveTradingDisabledError",
    "MarketIntelError",
    "RiskLimitError",
]

__version__ = "0.1.0"
