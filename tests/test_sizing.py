"""Position sizing math, including the documented 500-unit invariant."""

from decimal import Decimal

import pytest

from market_intel.exceptions import RiskLimitError
from market_intel.risk.sizing import MAX_RISK_FRACTION, size_position


def test_one_hundred_pounds_one_percent_twenty_five_pips_is_500_units() -> None:
    sized = size_position(
        equity=Decimal("100"),
        stop_pips=Decimal("25"),
        pip_value_per_1000_units=Decimal("0.08"),
        risk_fraction=Decimal("0.01"),
    )
    assert sized.risk_amount == Decimal("1.00")
    assert sized.units == 500
    assert sized.max_loss_if_stopped == Decimal("1.00")


def test_default_risk_fraction_is_one_percent() -> None:
    sized = size_position(
        equity=Decimal("100"),
        stop_pips=Decimal("25"),
        pip_value_per_1000_units=Decimal("0.08"),
    )
    assert sized.risk_fraction == Decimal("0.01")
    assert sized.units == 500


def test_two_percent_hard_cap_is_allowed_and_doubles_units() -> None:
    sized = size_position(
        equity=Decimal("100"),
        stop_pips=Decimal("25"),
        pip_value_per_1000_units=Decimal("0.08"),
        risk_fraction=MAX_RISK_FRACTION,
    )
    assert sized.units == 1000
    assert sized.risk_amount == Decimal("2.00")


def test_risk_above_two_percent_is_rejected() -> None:
    with pytest.raises(RiskLimitError, match="hard cap"):
        size_position(
            equity=Decimal("100"),
            stop_pips=Decimal("25"),
            pip_value_per_1000_units=Decimal("0.08"),
            risk_fraction=Decimal("0.0201"),
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"equity": Decimal("0"), "stop_pips": Decimal("25"), "pip_value_per_1000_units": Decimal("0.08")},
        {"equity": Decimal("100"), "stop_pips": Decimal("0"), "pip_value_per_1000_units": Decimal("0.08")},
        {"equity": Decimal("100"), "stop_pips": Decimal("25"), "pip_value_per_1000_units": Decimal("0")},
        {"equity": Decimal("-1"), "stop_pips": Decimal("25"), "pip_value_per_1000_units": Decimal("0.08")},
    ],
)
def test_non_positive_inputs_fail_closed(kwargs: dict[str, Decimal]) -> None:
    with pytest.raises(RiskLimitError):
        size_position(**kwargs)


def test_units_are_floored_so_stop_loss_cannot_exceed_risk_budget() -> None:
    sized = size_position(
        equity=Decimal("100"),
        stop_pips=Decimal("25"),
        pip_value_per_1000_units=Decimal("0.08"),
        risk_fraction=Decimal("0.01"),
    )
    # Nudge pip value up so raw units are no longer an integer.
    uneven = size_position(
        equity=Decimal("100"),
        stop_pips=Decimal("25"),
        pip_value_per_1000_units=Decimal("0.081"),
        risk_fraction=Decimal("0.01"),
    )
    assert sized.units == 500
    assert uneven.units < 500
    assert uneven.max_loss_if_stopped <= uneven.risk_amount
