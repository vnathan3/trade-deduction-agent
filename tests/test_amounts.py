from datetime import date
from decimal import Decimal

import pytest

from deductions.amounts import (
    early_pay_amount,
    per_unit_amount,
    pricing_discrepancy_amount,
    resolve,
    units_in_window,
)
from deductions.enums import DeductionStatus


def test_spec_example() -> None:
    """CLAUDE.md: $0.50/unit, 8,000 units sold, $5,000 deducted -> $4,000 valid."""
    owed = per_unit_amount(Decimal("0.50"), 8000)
    assert owed == Decimal("4000.00")
    assert resolve(Decimal("5000.00"), owed) == (DeductionStatus.PARTIAL, Decimal("4000.00"))


def test_rounding_is_half_up_to_the_cent() -> None:
    assert per_unit_amount(Decimal("0.125"), 1) == Decimal("0.13")
    assert per_unit_amount(Decimal("0.1249"), 1) == Decimal("0.12")


def test_units_in_window_is_inclusive() -> None:
    rows = [
        (date(2025, 3, 2), 10),
        (date(2025, 3, 3), 20),
        (date(2025, 3, 30), 30),
        (date(2025, 3, 31), 40),
    ]
    assert units_in_window(rows, date(2025, 3, 3), date(2025, 3, 30)) == 50


def test_pricing_discrepancy_only_counts_overbilling() -> None:
    assert pricing_discrepancy_amount(Decimal("5.29"), Decimal("4.99"), 100) == Decimal("30.00")
    assert pricing_discrepancy_amount(Decimal("4.79"), Decimal("4.99"), 100) == Decimal("0.00")


@pytest.mark.parametrize(("paid_after_days", "owed"), [(10, "200.00"), (11, "0.00")])
def test_early_pay_needs_payment_inside_the_window(paid_after_days: int, owed: str) -> None:
    invoice_date = date(2025, 3, 1)
    paid = date.fromordinal(invoice_date.toordinal() + paid_after_days)
    assert early_pay_amount(Decimal("2.00"), 10, Decimal("10000.00"), invoice_date, paid) == (
        Decimal(owed)
    )


@pytest.mark.parametrize(
    ("claimed", "owed", "status", "approved"),
    [
        ("100.00", "100.00", DeductionStatus.VALID, "100.00"),
        ("100.00", "150.00", DeductionStatus.VALID, "100.00"),  # never approve more than claimed
        ("100.00", "60.00", DeductionStatus.PARTIAL, "60.00"),
        ("100.00", "0.00", DeductionStatus.INVALID, "0.00"),
    ],
)
def test_resolve(claimed: str, owed: str, status: DeductionStatus, approved: str) -> None:
    assert resolve(Decimal(claimed), Decimal(owed)) == (status, Decimal(approved))
