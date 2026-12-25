"""Broker adapters. Core logic depends on BrokerAdapter, never on a vendor SDK."""

from market_intel.adapters.alpaca import AlpacaPaperAdapter
from market_intel.adapters.base import BrokerAdapter
from market_intel.adapters.oanda import OandaPracticeAdapter

__all__ = ["AlpacaPaperAdapter", "BrokerAdapter", "OandaPracticeAdapter"]
