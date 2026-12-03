"""What a deduction is worth, per the "Resolution rules" in CLAUDE.md.

Pure functions over plain values, shared by the data generator (to compute ground
truth), the rules baseline, and the agent's calculation tool, so all three agree
on the math.
"""

from collections.abc import Iterable
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from deductions.enums import DeductionStatus

CENT = Decimal("0.01")


def to_cents(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def units_in_window(rows: Iterable[tuple[date, int]], start: date, end: date) -> int:
    """Total units for rows dated inside [start, end]: shipments by invoice date, or
    weekly sales by week start (promotion windows are whole Monday-to-Sunday weeks)."""
    return sum(units for day, units in rows if start <= day <= end)


def per_unit_amount(rate: Decimal, units: int) -> Decimal:
    return to_cents(rate * units)


def unit_price_amount(unit_price: Decimal, units: int) -> Decimal:
    """Damaged goods and shortages: units times the invoiced price."""
    return to_cents(unit_price * units)


def pricing_discrepancy_amount(unit_price: Decimal, list_price: Decimal, units: int) -> Decimal:
    """Overbilling: what was invoiced above the agreed price. Zero if not overbilled."""
    return to_cents(max(unit_price - list_price, Decimal(0)) * units)


def early_pay_amount(
    discount_pct: Decimal,
    discount_days: int,
    invoice_total: Decimal,
    invoice_date: date,
    payment_date: date,
) -> Decimal:
    """The early-pay discount, or zero if payment came after the discount period."""
    if (payment_date - invoice_date).days > discount_days:
        return Decimal("0.00")
    return to_cents(invoice_total * discount_pct / 100)


def resolve(claimed: Decimal, owed: Decimal) -> tuple[DeductionStatus, Decimal]:
    """Status and approved amount. We never approve more than was claimed."""
    approved = to_cents(min(owed, claimed))
    if approved == to_cents(claimed):
        return DeductionStatus.VALID, approved
    if approved > 0:
        return DeductionStatus.PARTIAL, approved
    return DeductionStatus.INVALID, Decimal("0.00")
