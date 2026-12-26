"""Alpaca adapter is a Phase 2 paper stub."""

from decimal import Decimal

import pytest

from market_intel.adapters.alpaca import PHASE, AlpacaPaperAdapter
from market_intel.adapters.base import BrokerAdapter
from market_intel.models import PaperOrderRequest


def test_alpaca_stub_is_phase_2_and_implements_protocol() -> None:
    adapter = AlpacaPaperAdapter()
    assert PHASE == 2
    assert isinstance(adapter, BrokerAdapter)
    assert adapter.paper_mode is True
    assert "phase-2" in adapter.name


def test_alpaca_methods_fail_closed_until_phase_2() -> None:
    adapter = AlpacaPaperAdapter()
    with pytest.raises(NotImplementedError, match="Phase 2"):
        adapter.get_account()
    with pytest.raises(NotImplementedError, match="Phase 2"):
        adapter.get_quote("SPY")
    with pytest.raises(NotImplementedError, match="Phase 2"):
        adapter.get_candles("SPY", "H1", 10)
    with pytest.raises(NotImplementedError, match="Phase 2"):
        adapter.place_paper_order(
            PaperOrderRequest(instrument="SPY", units=1, stop_pips=Decimal("1"))
        )


def test_alpaca_rejects_live_mode() -> None:
    with pytest.raises(ValueError, match="paper-only"):
        AlpacaPaperAdapter(paper=False)
