"""SQLAlchemy ORM models for the tables in CLAUDE.md "Data model".

`DeductionLabel` and `DocumentFacts` hold ground truth. Nothing maps a relationship
from the other models to them, so code that loads deductions (the rules baseline, agent tools)
cannot reach ground truth by navigating objects; it has to query the table on purpose.
"""

from datetime import UTC, date, datetime
from decimal import Decimal

from sqlalchemy import (
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    MetaData,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from deductions.db.types import Cost, Money, Rate, str_enum
from deductions.enums import (
    DeductionStatus,
    ErrorType,
    PromoType,
    ReasonCode,
    ResolutionMethod,
)

# Deterministic constraint names, so Postgres migrations later produce stable diffs.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class Customer(Base):
    __tablename__ = "customers"
    __table_args__ = (
        CheckConstraint(
            "early_pay_discount_days >= 0 AND net_days >= early_pay_discount_days",
            name="terms_order",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120), unique=True)
    region: Mapped[str] = mapped_column(String(40))
    # "2/10 net 30" -> early_pay_discount_pct=2.00, early_pay_discount_days=10, net_days=30
    early_pay_discount_pct: Mapped[Decimal] = mapped_column(Money())
    early_pay_discount_days: Mapped[int]
    net_days: Mapped[int]


class Product(Base):
    __tablename__ = "products"

    id: Mapped[int] = mapped_column(primary_key=True)
    upc: Mapped[str] = mapped_column(String(14), unique=True)
    name: Mapped[str] = mapped_column(String(200))
    brand: Mapped[str] = mapped_column(String(120))
    category: Mapped[str] = mapped_column(String(120))
    list_price: Mapped[Decimal] = mapped_column(Money())  # the agreed price


class Promotion(Base):
    __tablename__ = "promotions"
    __table_args__ = (
        CheckConstraint("end_date >= start_date", name="date_order"),
        CheckConstraint(
            "rate IS NOT NULL OR lump_sum_amount IS NOT NULL", name="has_rate_or_lump_sum"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id"), index=True)
    promo_type: Mapped[PromoType] = mapped_column(str_enum(PromoType))
    rate: Mapped[Decimal | None] = mapped_column(Rate())
    lump_sum_amount: Mapped[Decimal | None] = mapped_column(Money())
    start_date: Mapped[date] = mapped_column(Date)
    end_date: Mapped[date] = mapped_column(Date)
    requires_proof: Mapped[bool] = mapped_column(default=False)


class Invoice(Base):
    __tablename__ = "invoices"
    __table_args__ = (CheckConstraint("due_date >= invoice_date", name="date_order"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    invoice_date: Mapped[date] = mapped_column(Date)
    due_date: Mapped[date] = mapped_column(Date)
    total_amount: Mapped[Decimal] = mapped_column(Money())

    lines: Mapped[list["InvoiceLine"]] = relationship(
        back_populates="invoice", cascade="all, delete-orphan", order_by="InvoiceLine.id"
    )


class InvoiceLine(Base):
    __tablename__ = "invoice_lines"
    __table_args__ = (CheckConstraint("quantity > 0", name="positive_quantity"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    invoice_id: Mapped[int] = mapped_column(ForeignKey("invoices.id"), index=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id"))
    quantity: Mapped[int]  # units shipped
    unit_price: Mapped[Decimal] = mapped_column(Money())

    invoice: Mapped[Invoice] = relationship(back_populates="lines")


class Delivery(Base):
    """Proof of delivery: what actually arrived, per invoice line product."""

    __tablename__ = "deliveries"
    __table_args__ = (
        UniqueConstraint("invoice_id", "product_id"),
        CheckConstraint(
            "quantity_received >= 0 AND quantity_damaged >= 0 "
            "AND quantity_damaged <= quantity_received",
            name="quantities",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    invoice_id: Mapped[int] = mapped_column(ForeignKey("invoices.id"), index=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id"))
    quantity_received: Mapped[int]
    quantity_damaged: Mapped[int] = mapped_column(default=0)


class Payment(Base):
    __tablename__ = "payments"

    id: Mapped[int] = mapped_column(primary_key=True)
    invoice_id: Mapped[int] = mapped_column(ForeignKey("invoices.id"), index=True)
    payment_date: Mapped[date] = mapped_column(Date)
    amount_paid: Mapped[Decimal] = mapped_column(Money())


class Sale(Base):
    """Weekly point-of-sale units: proof of performance for scan and feature promos."""

    __tablename__ = "sales"
    __table_args__ = (
        UniqueConstraint("customer_id", "product_id", "week_start"),
        CheckConstraint("units_sold >= 0", name="nonnegative_units"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"))
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id"))
    week_start: Mapped[date] = mapped_column(Date)
    units_sold: Mapped[int]


class Deduction(Base):
    __tablename__ = "deductions"
    __table_args__ = (CheckConstraint("claimed_amount > 0", name="positive_claim"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    invoice_id: Mapped[int] = mapped_column(ForeignKey("invoices.id"), index=True)
    product_id: Mapped[int | None] = mapped_column(ForeignKey("products.id"))
    claimed_amount: Mapped[Decimal] = mapped_column(Money())
    claim_date: Mapped[date] = mapped_column(Date)
    reason_code: Mapped[ReasonCode] = mapped_column(str_enum(ReasonCode))
    raw_document: Mapped[str | None] = mapped_column(Text)
    document_path: Mapped[str | None] = mapped_column(String(500))


class DeductionLabel(Base):
    """Ground truth for one deduction. Never expose to the agent's tools or prompts."""

    __tablename__ = "deduction_labels"
    __table_args__ = (CheckConstraint("true_amount >= 0", name="nonnegative_amount"),)

    deduction_id: Mapped[int] = mapped_column(ForeignKey("deductions.id"), primary_key=True)
    true_status: Mapped[DeductionStatus] = mapped_column(str_enum(DeductionStatus))
    true_amount: Mapped[Decimal] = mapped_column(Money())
    error_type: Mapped[ErrorType] = mapped_column(str_enum(ErrorType))
    true_promotion_id: Mapped[int | None] = mapped_column(ForeignKey("promotions.id"))


class ClaimFieldsMixin:
    """The `ClaimExtract` fields as columns. Nullable: an extraction can fail."""

    retailer_name: Mapped[str | None] = mapped_column(String(200))
    invoice_number: Mapped[str | None] = mapped_column(String(20))
    deduction_amount: Mapped[Decimal | None] = mapped_column(Money())
    deduction_date: Mapped[date | None] = mapped_column(Date)
    reason_code: Mapped[ReasonCode | None] = mapped_column(str_enum(ReasonCode))
    reference_invoice_number: Mapped[str | None] = mapped_column(String(20))
    product_upc: Mapped[str | None] = mapped_column(String(13))
    period_start: Mapped[date | None] = mapped_column(Date)
    period_end: Mapped[date | None] = mapped_column(Date)
    units: Mapped[int | None]
    unit_rate: Mapped[Decimal | None] = mapped_column(Money())
    discount_pct: Mapped[Decimal | None] = mapped_column(Rate())


class DocumentFacts(ClaimFieldsMixin, Base):
    """What a deduction's document states: ground truth for scoring extraction.
    Never expose to the agent's tools or prompts."""

    __tablename__ = "document_facts"

    deduction_id: Mapped[int] = mapped_column(ForeignKey("deductions.id"), primary_key=True)


class ClaimExtraction(ClaimFieldsMixin, Base):
    """Fields Claude extracted from a deduction's raw document (Phase 2)."""

    __tablename__ = "claim_extractions"

    deduction_id: Mapped[int] = mapped_column(ForeignKey("deductions.id"), primary_key=True)
    model: Mapped[str] = mapped_column(String(64))
    prompt_version: Mapped[str] = mapped_column(String(32))
    attempts: Mapped[int]
    error: Mapped[str | None] = mapped_column(Text)  # set when no valid extract came back
    input_tokens: Mapped[int]
    output_tokens: Mapped[int]
    cost_usd: Mapped[Decimal] = mapped_column(Cost())
    latency_ms: Mapped[int]


class Resolution(Base):
    """One resolver's decision on one deduction (rules baseline or agent)."""

    __tablename__ = "resolutions"
    __table_args__ = (
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="confidence_range"),
        CheckConstraint("approved_amount >= 0", name="nonnegative_amount"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    deduction_id: Mapped[int] = mapped_column(ForeignKey("deductions.id"), index=True)
    method: Mapped[ResolutionMethod] = mapped_column(str_enum(ResolutionMethod))
    status: Mapped[DeductionStatus] = mapped_column(str_enum(DeductionStatus))
    approved_amount: Mapped[Decimal] = mapped_column(Money())
    confidence: Mapped[float]  # a probability, not money, so float is fine
    reasoning: Mapped[str] = mapped_column(Text)
    needs_review: Mapped[bool] = mapped_column(default=False)
    model: Mapped[str | None] = mapped_column(String(64))  # None for the rules baseline
    cost_usd: Mapped[Decimal | None] = mapped_column(Rate())
    latency_ms: Mapped[int | None]
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
