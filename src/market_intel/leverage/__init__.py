"""Practice-only multi-tier leverage simulation for research.sqlite.

The live paper path stays at 1% risk and a 2% hard cap. These helpers only
replay closed shadow trades and labeled backfill outcomes against a virtual
£100 account so demo testing can see what higher risk or 30:1 sizing would
have done, including losses and blow-ups.
"""

from market_intel.leverage.models import LeverageReport, LeverageTradeSim
from market_intel.leverage.report import run_leverage_report

__all__ = [
    "LeverageReport",
    "LeverageTradeSim",
    "run_leverage_report",
]
