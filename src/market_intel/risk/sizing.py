"""Deterministic position sizing.

Risk cash is equity times a risk fraction. Units are chosen so that a full
stop-out loses that cash and no more. Default risk is 1%; 2% is a hard cap.

Invariant used by tests and the README:
    £100 equity, 1% risk (£1.00), 25-pip stop, £0.08/pip per 1,000 units
    => loss per 1,000 units = 25 * £0.08 = £2.00
    => units = (£1.00 / £2.00) * 1,000 = 500
"""

from __future__ import annotations

from decimal import ROUND_DOWN, Decimal

from pydantic import BaseModel, ConfigDict, Field

from market_intel.exceptions import RiskLimitError

DEFAULT_RISK_FRACTION = Decimal("0.01")
MAX_RISK_FRACTION = Decimal("0.02")
PIP_VALUE_LOT = Decimal("1000")


class PositionSize(BaseModel):
    """Exact sizing result. Units are floored so a stop cannot exceed risk cash."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    equity: Decimal
    risk_fraction: Decimal
    risk_amount: Decimal
    stop_pips: Decimal
    pip_value_per_1000_units: Decimal
    units: int = Field(ge=0)
    max_loss_if_stopped: Decimal


def _require_positive(name: str, value: Decimal) -> Decimal:
    if value <= 0:
        raise RiskLimitError(f"{name} must be positive, got {value}.")
    return value


def size_position(
    *,
    equity: Decimal,
    stop_pips: Decimal,
    pip_value_per_1000_units: Decimal,
    risk_fraction: Decimal = DEFAULT_RISK_FRACTION,
) -> PositionSize:
    """Return whole units that risk at most `risk_fraction` of equity.

    `pip_value_per_1000_units` is quoted in account currency so this function
    stays FX-conversion-free and fully deterministic.
    """

    equity = _require_positive("equity", Decimal(equity))
    stop_pips = _require_positive("stop_pips", Decimal(stop_pips))
    pip_value_per_1000_units = _require_positive(
        "pip_value_per_1000_units", Decimal(pip_value_per_1000_units)
    )
    risk_fraction = Decimal(risk_fraction)

    if risk_fraction <= 0:
        raise RiskLimitError(f"risk_fraction must be positive, got {risk_fraction}.")
    if risk_fraction > MAX_RISK_FRACTION:
        raise RiskLimitError(
            f"risk_fraction {risk_fraction} exceeds the hard cap of {MAX_RISK_FRACTION}."
        )

    risk_amount = equity * risk_fraction
    loss_per_1000 = stop_pips * pip_value_per_1000_units
    raw_units = (risk_amount / loss_per_1000) * PIP_VALUE_LOT
    # Floor so rounding never pushes realised risk above the budget.
    units = int(raw_units.to_integral_value(rounding=ROUND_DOWN))
    pip_value_per_unit = pip_value_per_1000_units / PIP_VALUE_LOT
    max_loss_if_stopped = Decimal(units) * stop_pips * pip_value_per_unit

    return PositionSize(
        equity=equity,
        risk_fraction=risk_fraction,
        risk_amount=risk_amount,
        stop_pips=stop_pips,
        pip_value_per_1000_units=pip_value_per_1000_units,
        units=units,
        max_loss_if_stopped=max_loss_if_stopped,
    )
