from datetime import date
from decimal import Decimal
from typing import Any

import pytest
from sqlalchemy import func, inspect, select
from sqlalchemy.exc import IntegrityError, StatementError
from sqlalchemy.orm import Session

from deductions.db.models import (
    Base,
    ClaimExtraction,
    Customer,
    Deduction,
    DeductionLabel,
    Delivery,
    DocumentFacts,
    Invoice,
    InvoiceLine,
    Payment,
    Product,
    Promotion,
    Resolution,
    Sale,
)
from deductions.enums import (
    ERROR_STATUS,
    DeductionStatus,
    ErrorType,
    PromoType,
    ReasonCode,
    ResolutionMethod,
)


def _customer(**overrides: Any) -> Customer:
    fields: dict[str, Any] = {
        "name": "Northeast Grocery Co.",
        "region": "Northeast",
        "early_pay_discount_pct": Decimal("2.00"),
        "early_pay_discount_days": 10,
        "net_days": 30,
    }
    return Customer(**(fields | overrides))


def _product(**overrides: Any) -> Product:
    fields: dict[str, Any] = {
        "upc": "0001234567890",
        "name": "Sparkling Water 12pk",
        "brand": "Brookside",
        "category": "Beverages",
        "list_price": Decimal("4.99"),
    }
    return Product(**(fields | overrides))


def _seed(session: Session) -> tuple[Customer, Product, Invoice, Promotion]:
    customer, product = _customer(), _product()
    session.add_all([customer, product])
    session.flush()
    invoice = Invoice(
        customer_id=customer.id,
        invoice_date=date(2026, 3, 1),
        due_date=date(2026, 3, 31),
        total_amount=Decimal("30000.00"),
        lines=[InvoiceLine(product_id=product.id, quantity=6012, unit_price=Decimal("4.99"))],
    )
    promo = Promotion(
        customer_id=customer.id,
        product_id=product.id,
        promo_type=PromoType.FEATURE_DISPLAY,
        rate=Decimal("0.5000"),
        start_date=date(2026, 3, 1),
        end_date=date(2026, 3, 31),
        requires_proof=True,
    )
    session.add_all([invoice, promo])
    session.flush()
    return customer, product, invoice, promo


def test_every_table_round_trips(session: Session) -> None:
    customer, product, invoice, promo = _seed(session)
    deduction = Deduction(
        customer_id=customer.id,
        invoice_id=invoice.id,
        product_id=product.id,
        claimed_amount=Decimal("5000.00"),
        claim_date=date(2026, 4, 10),
        reason_code=ReasonCode.FEATURE_DISPLAY,
        raw_document="Deducting $5,000 for March feature ad, PO 4471",
    )
    session.add_all(
        [
            Delivery(invoice_id=invoice.id, product_id=product.id, quantity_received=6000),
            Payment(
                invoice_id=invoice.id,
                payment_date=date(2026, 3, 9),
                amount_paid=Decimal("25000.00"),
            ),
            Sale(
                customer_id=customer.id,
                product_id=product.id,
                week_start=date(2026, 3, 2),
                units_sold=8000,
            ),
            deduction,
        ]
    )
    session.flush()
    session.add_all(
        [
            DeductionLabel(
                deduction_id=deduction.id,
                true_status=DeductionStatus.PARTIAL,
                true_amount=Decimal("4000.00"),
                error_type=ErrorType.OVERCLAIM,
                true_promotion_id=promo.id,
            ),
            Resolution(
                deduction_id=deduction.id,
                method=ResolutionMethod.RULES,
                status=DeductionStatus.PARTIAL,
                approved_amount=Decimal("4000.00"),
                confidence=1.0,
                reasoning="8,000 units x $0.50 = $4,000 earned; $1,000 overclaimed",
            ),
            DocumentFacts(
                deduction_id=deduction.id,
                retailer_name="Pinecrest Markets",
                invoice_number="INV-000001",
                deduction_amount=Decimal("5000.00"),
                deduction_date=date(2026, 4, 10),
                reason_code=ReasonCode.FEATURE_DISPLAY,
            ),
            ClaimExtraction(
                deduction_id=deduction.id,
                model="claude-opus-5-5",
                prompt_version="extract-v1",
                attempts=1,
                deduction_amount=Decimal("5000.00"),
                discount_pct=Decimal("2.0000"),
                input_tokens=900,
                output_tokens=150,
                cost_usd=Decimal("0.006600"),
                latency_ms=1800,
            ),
        ]
    )
    session.commit()
    session.expunge_all()

    for model in Base.__subclasses__():
        assert session.scalar(select(func.count()).select_from(model)) == 1, model.__name__

    loaded = session.scalars(select(Invoice)).one()
    assert loaded.lines[0].quantity == 6012
    assert session.scalars(select(Promotion)).one().promo_type is PromoType.FEATURE_DISPLAY
    resolution = session.scalars(select(Resolution)).one()
    assert resolution.created_at is not None
    assert resolution.model is None


def test_money_is_exact_decimal(session: Session) -> None:
    session.add(_product(list_price=Decimal("0.10")))
    session.add(_product(upc="0001234567891", list_price=Decimal("0.20")))
    session.commit()

    prices = session.scalars(select(Product.list_price)).all()
    assert all(type(p) is Decimal for p in prices)
    assert sum(prices) == Decimal("0.30")  # 0.1 + 0.2 != 0.3 in float
    # SQL-side SUM goes through the column type too, so it stays exact.
    assert session.scalar(select(func.sum(Product.list_price))) == Decimal("0.30")


def test_rate_keeps_four_decimal_places(session: Session) -> None:
    customer, product = _customer(), _product()
    session.add_all([customer, product])
    session.flush()
    session.add(
        Promotion(
            customer_id=customer.id,
            product_id=product.id,
            promo_type=PromoType.SCAN_DOWN,
            rate=Decimal("0.1234"),
            start_date=date(2026, 1, 1),
            end_date=date(2026, 1, 31),
        )
    )
    session.commit()
    session.expunge_all()
    assert session.scalars(select(Promotion.rate)).one() == Decimal("0.1234")


def test_float_money_is_rejected(session: Session) -> None:
    session.add(_product(list_price=4.99))
    with pytest.raises(StatementError, match="expected Decimal"):
        session.flush()


def test_extra_decimal_places_are_rejected_not_rounded(session: Session) -> None:
    session.add(_product(list_price=Decimal("4.995")))
    with pytest.raises(StatementError, match="more than 2 decimal places"):
        session.flush()


def test_foreign_keys_are_enforced(session: Session) -> None:
    session.add(Payment(invoice_id=999, payment_date=date(2026, 1, 1), amount_paid=Decimal("1.00")))
    with pytest.raises(IntegrityError):
        session.flush()


@pytest.mark.parametrize(
    ("start", "end", "rate", "lump_sum"),
    [
        (date(2026, 3, 31), date(2026, 3, 1), Decimal("0.5000"), None),  # ends before it starts
        (date(2026, 3, 1), date(2026, 3, 31), None, None),  # no rate and no lump sum
    ],
)
def test_promotion_checks(
    session: Session, start: date, end: date, rate: Decimal | None, lump_sum: Decimal | None
) -> None:
    customer, product = _customer(), _product()
    session.add_all([customer, product])
    session.flush()
    session.add(
        Promotion(
            customer_id=customer.id,
            product_id=product.id,
            promo_type=PromoType.LUMP_SUM,
            rate=rate,
            lump_sum_amount=lump_sum,
            start_date=start,
            end_date=end,
        )
    )
    with pytest.raises(IntegrityError):
        session.flush()


def test_one_sales_row_per_customer_product_week(session: Session) -> None:
    customer, product = _customer(), _product()
    session.add_all([customer, product])
    session.flush()
    for units in (100, 200):
        session.add(
            Sale(
                customer_id=customer.id,
                product_id=product.id,
                week_start=date(2026, 3, 2),
                units_sold=units,
            )
        )
    with pytest.raises(IntegrityError):
        session.flush()


def test_unknown_enum_value_is_rejected(session: Session) -> None:
    customer, _, invoice, _ = _seed(session)
    session.add(
        Deduction(
            customer_id=customer.id,
            invoice_id=invoice.id,
            claimed_amount=Decimal("10.00"),
            claim_date=date(2026, 4, 1),
            reason_code="free_money",
        )
    )
    with pytest.raises(StatementError):
        session.flush()


def test_labels_are_not_reachable_from_other_models() -> None:
    """Ground truth must never leak to the agent through an ORM relationship."""
    ground_truth = {DeductionLabel, DocumentFacts}
    for model in Base.__subclasses__():
        if model in ground_truth:
            continue
        targets = {rel.mapper.class_ for rel in inspect(model).relationships}
        assert not targets & ground_truth, model.__name__


def test_every_error_type_has_a_status() -> None:
    assert set(ERROR_STATUS) == set(ErrorType)
    assert ERROR_STATUS[ErrorType.NONE] is DeductionStatus.VALID
