"""Alpaca paper adapter placeholder (Phase 2).

US stocks/ETFs will implement BrokerAdapter here. Module 1 keeps the type
and method surface so the core can swap brokers later without a rewrite.
Every method fails closed until Phase 2 lands.
"""

from __future__ import annotations

from market_intel.models import (
    AccountSnapshot,
    Candle,
    PaperOrderRequest,
    PaperOrderResult,
    Quote,
)

PHASE = 2
PHASE_LABEL = "Phase 2"


class AlpacaPaperAdapter:
    """Phase 2 stub. Instantiating it is allowed; calling the broker is not."""

    def __init__(self, *, api_key: str = "", secret_key: str = "", paper: bool = True) -> None:
        if paper is not True:
            raise ValueError("Alpaca adapter is paper-only. Live keys/mode are forbidden.")
        self._api_key = api_key
        self._secret_key = secret_key

    @property
    def name(self) -> str:
        return "alpaca-paper-phase-2"

    @property
    def paper_mode(self) -> bool:
        return True

    def get_account(self) -> AccountSnapshot:
        raise NotImplementedError(
            "Alpaca paper adapter is Phase 2 and is not wired in Module 1."
        )

    def get_quote(self, instrument: str) -> Quote:
        raise NotImplementedError(
            "Alpaca paper adapter is Phase 2 and is not wired in Module 1."
        )

    def get_candles(
        self,
        instrument: str,
        granularity: str,
        count: int,
        price: str = "M",
    ) -> tuple[Candle, ...]:
        raise NotImplementedError(
            "Alpaca paper adapter is Phase 2 and is not wired in Module 1."
        )

    def place_paper_order(self, request: PaperOrderRequest) -> PaperOrderResult:
        raise NotImplementedError(
            "Alpaca paper adapter is Phase 2 and is not wired in Module 1."
        )
