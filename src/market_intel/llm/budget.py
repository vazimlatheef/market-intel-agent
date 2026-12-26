"""Hard per-run budget caps. Exceeding any cap fails closed to HOLD."""

from __future__ import annotations

from decimal import Decimal

from pydantic import Field

from market_intel.exceptions import BudgetExceededError
from market_intel.models import FrozenModel

DEFAULT_MAX_TOKENS = 4000
DEFAULT_MAX_COST_USD = Decimal("0.05")
DEFAULT_MAX_TOOL_STEPS = 6
DEFAULT_MAX_LATENCY_SECONDS = 30.0


class RunBudget(FrozenModel):
    """Caps that abort an intel run before any trade can be proposed as allowed."""

    max_tokens: int = Field(default=DEFAULT_MAX_TOKENS, ge=1)
    max_cost_usd: Decimal = Field(default=DEFAULT_MAX_COST_USD, gt=0)
    max_tool_steps: int = Field(default=DEFAULT_MAX_TOOL_STEPS, ge=1)
    max_latency_seconds: float = Field(default=DEFAULT_MAX_LATENCY_SECONDS, gt=0)


class BudgetMeter:
    """Mutable accumulator checked before and after every LLM/tool step."""

    def __init__(self, budget: RunBudget) -> None:
        self.budget = budget
        self.tokens_used = 0
        self.cost_usd = Decimal("0")
        self.tool_steps = 0
        self.latency_ms = 0

    def check_latency(self, elapsed_seconds: float) -> None:
        if elapsed_seconds > self.budget.max_latency_seconds:
            raise BudgetExceededError(
                f"Latency cap exceeded: {elapsed_seconds:.3f}s > "
                f"{self.budget.max_latency_seconds}s. Fail closed to HOLD."
            )

    def add_completion(self, *, tokens: int, cost_usd: Decimal, latency_ms: int) -> None:
        self.tokens_used += tokens
        self.cost_usd += cost_usd
        self.latency_ms += latency_ms
        if self.tokens_used > self.budget.max_tokens:
            raise BudgetExceededError(
                f"Token cap exceeded: {self.tokens_used} > {self.budget.max_tokens}. "
                "Fail closed to HOLD."
            )
        if self.cost_usd > self.budget.max_cost_usd:
            raise BudgetExceededError(
                f"Cost cap exceeded: ${self.cost_usd} > ${self.budget.max_cost_usd}. "
                "Fail closed to HOLD."
            )

    def add_tool_step(self) -> None:
        self.tool_steps += 1
        if self.tool_steps > self.budget.max_tool_steps:
            raise BudgetExceededError(
                f"Tool-step cap exceeded: {self.tool_steps} > "
                f"{self.budget.max_tool_steps}. Fail closed to HOLD."
            )
