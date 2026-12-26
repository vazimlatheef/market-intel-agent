"""Illustrative token prices used for hard cost caps.

These figures are engineering defaults for budget enforcement, not a bill.
Unknown models use the conservative fallback rate so a new name cannot
silently skip the cost cap.
"""

from __future__ import annotations

from decimal import Decimal

from market_intel.llm.port import LLMUsage

# USD per 1,000,000 tokens.
MODEL_PRICES_PER_MILLION: dict[str, tuple[Decimal, Decimal]] = {
    "gpt-4o-mini": (Decimal("0.15"), Decimal("0.60")),
    "gpt-4o": (Decimal("2.50"), Decimal("10.00")),
    "offline-small": (Decimal("0.15"), Decimal("0.60")),
    "offline-fallback": (Decimal("2.50"), Decimal("10.00")),
}

CONSERVATIVE_PRICE_PER_MILLION = (Decimal("10.00"), Decimal("30.00"))


def estimate_cost_usd(model: str, usage: LLMUsage) -> Decimal:
    """Return estimated USD cost for one completion."""

    input_rate, output_rate = MODEL_PRICES_PER_MILLION.get(
        model, CONSERVATIVE_PRICE_PER_MILLION
    )
    million = Decimal("1000000")
    cost = (Decimal(usage.input_tokens) * input_rate / million) + (
        Decimal(usage.output_tokens) * output_rate / million
    )
    return cost.quantize(Decimal("0.00000001"))
