"""Dual-adapter broker port.

OANDA UK forex is the Module 1 implementation. Alpaca stocks/ETFs implement
the same protocol in Phase 2, so the engine, risk overlay, and intel agent
stay broker-agnostic.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from market_intel.models import (
    AccountSnapshot,
    Candle,
    PaperOrderRequest,
    PaperOrderResult,
    Quote,
)


@runtime_checkable
class BrokerAdapter(Protocol):
    """Practice/paper broker port. Every implementation must refuse live trading."""

    @property
    def name(self) -> str:
        """Short adapter name for logs and the CLI."""

    @property
    def paper_mode(self) -> bool:
        """Must be True. Live trading is out of scope for this project."""

    def get_account(self) -> AccountSnapshot:
        """Return the practice-account snapshot."""

    def get_quote(self, instrument: str) -> Quote:
        """Return the current bid/ask for an instrument."""

    def get_candles(
        self,
        instrument: str,
        granularity: str,
        count: int,
        price: str = "M",
    ) -> tuple[Candle, ...]:
        """Return recent candles. Callers must ignore incomplete bars."""

    def place_paper_order(self, request: PaperOrderRequest) -> PaperOrderResult:
        """Submit a paper/practice order. Must never route to a live venue."""
