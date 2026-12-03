"""Deductions with ground-truth labels, built on a generated `World`.

1. Every claim the retailer could legitimately take is listed as a *candidate*, with
   the amount actually owed (computed with `deductions.amounts`):
   - off-invoice: one claim per shipment of the deal product inside the window
   - scan-down and per-unit feature: one claim per 4-week slice of the window
   - lump-sum and flat-fee feature: one claim per promotion
   - damaged goods, shortages, overbilling: one claim per affected invoice line
   - early-pay discount: one claim per invoice paid inside the discount period
2. Error injectors (one function per `ErrorType`) turn candidates, or new
   situations, into claims that are partly or wholly wrong.
3. Each claim is taken as a short-payment on an invoice: line-level claims on their
   own invoice, period claims on the customer's first invoice after the period that
   can absorb them. Payment amounts are then invoice total minus deductions.

Labels are written beside the deductions and never into the claim text.
"""

import random
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from decimal import Decimal

from deductions.amounts import (
    early_pay_amount,
    per_unit_amount,
    pricing_discrepancy_amount,
    to_cents,
    unit_price_amount,
    units_in_window,
)
from deductions.enums import ERROR_STATUS, DeductionStatus, ErrorType, PromoType, ReasonCode
from deductions.extraction.schema import ClaimExtract
from deductions.generator.world import (
    InvoiceLineRec,
    InvoiceRec,
    PromotionRec,
    World,
    stage_rng,
)

# Target share of each error type; the remainder are valid claims.
# 15% partial (first three) and 15% invalid (the rest), per CLAUDE.md.
DEFAULT_ERROR_RATES: dict[ErrorType, float] = {
    ErrorType.OVERCLAIM: 0.05,
    ErrorType.WRONG_RATE: 0.05,
    ErrorType.PARTIAL_WINDOW: 0.05,
    ErrorType.OUTSIDE_WINDOW: 0.03,
    ErrorType.NO_MATCHING_PROMO: 0.03,
    ErrorType.DUPLICATE: 0.04,
    ErrorType.LATE_EARLY_PAY: 0.02,
    ErrorType.NO_SUPPORTING_RECORD: 0.03,
}

PROMO_REASON = {
    PromoType.OFF_INVOICE: ReasonCode.OFF_INVOICE,
    PromoType.SCAN_DOWN: ReasonCode.SCAN_DOWN,
    PromoType.FEATURE_DISPLAY: ReasonCode.FEATURE_DISPLAY,
    PromoType.LUMP_SUM: ReasonCode.LUMP_SUM,
}
SLICE_WEEKS = 4


@dataclass(frozen=True)
class Claim:
    """A deduction before it is placed on an invoice."""

    customer_id: int
    product_id: int | None
    reason_code: ReasonCode
    claimed_amount: Decimal
    true_amount: Decimal
    error_type: ErrorType
    promotion_id: int | None = None
    period: tuple[date, date] | None = None  # the period the claim says it covers
    units: int | None = None
    rate: Decimal | None = None  # the per-unit rate the claim says it applies
    invoice_id: int | None = None  # fixed for line-level claims; else placed later
    not_before: date | None = None  # earliest invoice date to deduct on
    ref_invoice_id: int | None = None  # the invoice the claim is about, if not the one paid
    key: tuple[object, ...] = field(default=(), compare=False)  # identifies the source


@dataclass(frozen=True)
class DeductionRec:
    id: int
    customer_id: int
    invoice_id: int
    product_id: int | None
    claimed_amount: Decimal
    claim_date: date
    reason_code: ReasonCode
    raw_document: str
    document_path: str | None = None


@dataclass(frozen=True)
class LabelRec:
    deduction_id: int
    true_status: DeductionStatus
    true_amount: Decimal
    error_type: ErrorType
    true_promotion_id: int | None


@dataclass(frozen=True)
class PaymentRec:
    id: int
    invoice_id: int
    payment_date: date
    amount_paid: Decimal


@dataclass(frozen=True)
class DeductionSet:
    deductions: list[DeductionRec]
    labels: list[LabelRec]
    payments: list[PaymentRec]
    # What each deduction's document states, in the same order: ground truth for extraction.
    facts: list[ClaimExtract]


# --- indexes over the world ----------------------------------------------------------


class Index:
    """Lookups the candidate builders and injectors share."""

    def __init__(self, world: World) -> None:
        self.world = world
        self.customers = {c.id: c for c in world.customers}
        self.products = {p.id: p for p in world.products}
        self.products_by_upc = {p.upc: p for p in world.products}
        self.invoices = {i.id: i for i in world.invoices}
        self.lines_by_invoice: dict[int, list[InvoiceLineRec]] = defaultdict(list)
        self.shipments: dict[tuple[int, int], list[tuple[date, int]]] = defaultdict(list)
        for line in world.invoice_lines:
            self.lines_by_invoice[line.invoice_id].append(line)
            invoice = self.invoices[line.invoice_id]
            self.shipments[(invoice.customer_id, line.product_id)].append(
                (invoice.invoice_date, line.quantity)
            )
        self.sales: dict[tuple[int, int], list[tuple[date, int]]] = defaultdict(list)
        for sale in world.sales:
            self.sales[(sale.customer_id, sale.product_id)].append(
                (sale.week_start, sale.units_sold)
            )
        self.invoices_by_customer: dict[int, list[InvoiceRec]] = defaultdict(list)
        for invoice in world.invoices:
            self.invoices_by_customer[invoice.customer_id].append(invoice)
        for invoices in self.invoices_by_customer.values():
            invoices.sort(key=lambda i: (i.invoice_date, i.id))
        self.promoted = {(p.customer_id, p.product_id) for p in world.promotions}
        self.end = world.config.start + timedelta(weeks=world.config.weeks)

    def units_sold(self, customer_id: int, product_id: int, start: date, end: date) -> int:
        return units_in_window(self.sales[(customer_id, product_id)], start, end)

    def paid_on(self, invoice_id: int) -> date:
        return self.world.payment_dates[invoice_id]


def _slices(promo: PromotionRec) -> list[tuple[date, date]]:
    """The window cut into 4-week slices (the last may be shorter)."""
    slices = []
    start = promo.start_date
    while start <= promo.end_date:
        end = min(start + timedelta(weeks=SLICE_WEEKS, days=-1), promo.end_date)
        slices.append((start, end))
        start = end + timedelta(days=1)
    return slices


# --- valid candidates ----------------------------------------------------------------


def _valid(**fields: object) -> Claim:
    amount = fields["claimed_amount"]
    return Claim(true_amount=amount, error_type=ErrorType.NONE, **fields)  # type: ignore[arg-type]


def promo_candidates(idx: Index) -> list[Claim]:
    claims: list[Claim] = []
    for promo in idx.world.promotions:
        reason = PROMO_REASON[promo.promo_type]
        window = (promo.start_date, promo.end_date)
        common = {
            "customer_id": promo.customer_id,
            "product_id": promo.product_id,
            "reason_code": reason,
            "promotion_id": promo.id,
        }
        if promo.promo_type is PromoType.OFF_INVOICE:
            assert promo.rate is not None
            for invoice in idx.invoices_by_customer[promo.customer_id]:
                if not promo.start_date <= invoice.invoice_date <= promo.end_date:
                    continue
                for line in idx.lines_by_invoice[invoice.id]:
                    if line.product_id == promo.product_id:
                        claims.append(
                            _valid(
                                **common,
                                claimed_amount=per_unit_amount(promo.rate, line.quantity),
                                period=window,
                                units=line.quantity,
                                rate=promo.rate,
                                invoice_id=invoice.id,
                                key=("promo", promo.id, invoice.id),
                            )
                        )
        elif promo.rate is not None:  # scan-down or per-unit feature: paid on units sold
            for start, end in _slices(promo):
                units = idx.units_sold(promo.customer_id, promo.product_id, start, end)
                if units:
                    claims.append(
                        _valid(
                            **common,
                            claimed_amount=per_unit_amount(promo.rate, units),
                            period=(start, end),
                            units=units,
                            rate=promo.rate,
                            not_before=end,
                            key=("promo", promo.id, start),
                        )
                    )
        else:  # lump sum or flat-fee feature
            assert promo.lump_sum_amount is not None
            claims.append(
                _valid(
                    **common,
                    claimed_amount=promo.lump_sum_amount,
                    period=window,
                    not_before=promo.end_date,
                    key=("promo", promo.id),
                )
            )
    return claims


def line_candidates(idx: Index) -> list[Claim]:
    """Damaged goods, shortages, and overbilling, each on the invoice they happened on."""
    claims: list[Claim] = []
    deliveries = {(d.invoice_id, d.product_id): d for d in idx.world.deliveries}
    for line in idx.world.invoice_lines:
        invoice = idx.invoices[line.invoice_id]
        delivery = deliveries[(line.invoice_id, line.product_id)]
        common = {
            "customer_id": invoice.customer_id,
            "product_id": line.product_id,
            "invoice_id": invoice.id,
        }
        if delivery.quantity_damaged:
            claims.append(
                _valid(
                    **common,
                    reason_code=ReasonCode.DAMAGED_GOODS,
                    claimed_amount=unit_price_amount(line.unit_price, delivery.quantity_damaged),
                    units=delivery.quantity_damaged,
                    rate=line.unit_price,
                    key=("damaged", line.id),
                )
            )
        short = line.quantity - delivery.quantity_received
        if short:
            claims.append(
                _valid(
                    **common,
                    reason_code=ReasonCode.SHORTAGE,
                    claimed_amount=unit_price_amount(line.unit_price, short),
                    units=short,
                    rate=line.unit_price,
                    key=("shortage", line.id),
                )
            )
        list_price = idx.products[line.product_id].list_price
        overbilled = pricing_discrepancy_amount(line.unit_price, list_price, line.quantity)
        if overbilled:
            claims.append(
                _valid(
                    **common,
                    reason_code=ReasonCode.PRICING_DISCREPANCY,
                    claimed_amount=overbilled,
                    units=line.quantity,
                    rate=line.unit_price - list_price,
                    key=("pricing", line.id),
                )
            )
    return claims


def early_pay_candidates(idx: Index, *, late: bool) -> list[Claim]:
    """Early-pay discounts taken on invoices paid inside (late=False) or after
    (late=True) the discount period. Late ones are owed nothing."""
    claims: list[Claim] = []
    for invoice in idx.world.invoices:
        c = idx.customers[invoice.customer_id]
        if not c.early_pay_discount_pct:
            continue
        paid = idx.paid_on(invoice.id)
        is_late = (paid - invoice.invoice_date).days > c.early_pay_discount_days
        if is_late != late:
            continue
        discount = to_cents(invoice.total_amount * c.early_pay_discount_pct / 100)
        owed = early_pay_amount(
            c.early_pay_discount_pct,
            c.early_pay_discount_days,
            invoice.total_amount,
            invoice.invoice_date,
            paid,
        )
        claims.append(
            Claim(
                customer_id=invoice.customer_id,
                product_id=None,
                reason_code=ReasonCode.EARLY_PAY_DISCOUNT,
                claimed_amount=discount,
                true_amount=owed,
                error_type=ErrorType.LATE_EARLY_PAY if late else ErrorType.NONE,
                invoice_id=invoice.id,
                rate=c.early_pay_discount_pct,
                key=("early_pay", invoice.id),
            )
        )
    return claims


# --- error injectors -----------------------------------------------------------------
# Each takes a valid candidate (or builds a new situation) and returns a wrong claim,
# or None if it can't apply to that source.


def inject_overclaim(claim: Claim, rng: random.Random, idx: Index) -> Claim | None:
    """Claims more than was earned: inflated units or a padded total."""
    claimed = to_cents(claim.true_amount * Decimal(rng.randint(110, 160)) / 100)
    if claimed <= claim.true_amount:
        return None
    units = claim.units
    if claim.units is not None and claim.rate:
        units = round(claim.units * claimed / claim.true_amount)
        claimed = per_unit_amount(claim.rate, units)
        if claimed <= claim.true_amount:
            return None
    return replace(claim, claimed_amount=claimed, units=units, error_type=ErrorType.OVERCLAIM)


def inject_wrong_rate(claim: Claim, rng: random.Random, idx: Index) -> Claim | None:
    """Applies a higher per-unit rate than the promotion's."""
    if claim.promotion_id is None or claim.rate is None or claim.units is None:
        return None
    bump = max(to_cents(claim.rate * Decimal(rng.randint(20, 60)) / 100), Decimal("0.01"))
    wrong_rate = claim.rate + bump
    return replace(
        claim,
        claimed_amount=per_unit_amount(wrong_rate, claim.units),
        rate=wrong_rate,
        error_type=ErrorType.WRONG_RATE,
    )


def inject_partial_window(claim: Claim, rng: random.Random, idx: Index) -> Claim | None:
    """Stretches the last slice of a sales-based promo past its end date."""
    promo = _promo(idx, claim)
    if promo is None or promo.promo_type is PromoType.OFF_INVOICE or claim.rate is None:
        return None
    if claim.period is None or claim.period[1] != promo.end_date:
        return None
    start = claim.period[0]
    end = promo.end_date + timedelta(weeks=rng.randint(1, 3))
    if end >= idx.end:
        return None
    units = idx.units_sold(claim.customer_id, promo.product_id, start, end)
    return replace(
        claim,
        claimed_amount=per_unit_amount(claim.rate, units),
        period=(start, end),
        units=units,
        not_before=end,
        error_type=ErrorType.PARTIAL_WINDOW,
    )


def inject_outside_window(claim: Claim, rng: random.Random, idx: Index) -> Claim | None:
    """Claims a per-unit promotion for a period after it ended."""
    promo = _promo(idx, claim)
    if promo is None or promo.rate is None:
        return None
    gap = timedelta(weeks=rng.randint(1, 6))
    start = promo.end_date + timedelta(days=1) + gap
    end = start + timedelta(weeks=rng.randint(2, 4), days=-1)
    if end >= idx.end:
        return None
    if promo.promo_type is PromoType.OFF_INVOICE:
        units = units_in_window(idx.shipments[(promo.customer_id, promo.product_id)], start, end)
    else:
        units = idx.units_sold(promo.customer_id, promo.product_id, start, end)
    if not units:
        return None
    return replace(
        claim,
        claimed_amount=per_unit_amount(promo.rate, units),
        true_amount=Decimal("0.00"),
        period=(start, end),
        units=units,
        rate=promo.rate,
        invoice_id=None,
        not_before=end,
        error_type=ErrorType.OUTSIDE_WINDOW,
    )


def inject_no_matching_promo(idx: Index, rng: random.Random) -> Claim | None:
    """A scan-down claim on a product the customer has no promotion for."""
    customer = rng.choice(idx.world.customers)
    unpromoted = [
        p for p in idx.world.assortments[customer.id] if (customer.id, p) not in idx.promoted
    ]
    if not unpromoted:
        return None
    product_id = rng.choice(unpromoted)
    weeks = rng.randint(2, 4)
    first_week = rng.randint(0, idx.world.config.weeks - weeks - 2)
    start = idx.world.config.start + timedelta(weeks=first_week)
    end = start + timedelta(weeks=weeks, days=-1)
    units = idx.units_sold(customer.id, product_id, start, end)
    price = idx.products[product_id].list_price
    rate = max(to_cents(price * Decimal(rng.randint(5, 20)) / 100), Decimal("0.01"))
    return Claim(
        customer_id=customer.id,
        product_id=product_id,
        reason_code=ReasonCode.SCAN_DOWN,
        claimed_amount=per_unit_amount(rate, units),
        true_amount=Decimal("0.00"),
        error_type=ErrorType.NO_MATCHING_PROMO,
        period=(start, end),
        units=units,
        rate=rate,
        not_before=end,
        key=("no_match", customer.id, product_id, start),
    )


def make_duplicate(original: Claim, original_invoice: InvoiceRec, rng: random.Random) -> Claim:
    """The same claim, taken again on a later invoice."""
    return replace(
        original,
        true_amount=Decimal("0.00"),
        error_type=ErrorType.DUPLICATE,
        invoice_id=None,
        not_before=original_invoice.invoice_date + timedelta(days=rng.randint(14, 60)),
        # A claim about one invoice (a shipment, a delivery, an early payment) was taken on
        # that invoice; its duplicate is taken on a later one and names the original.
        ref_invoice_id=original_invoice.id
        if original.not_before is None
        else original.ref_invoice_id,
        key=("duplicate", *original.key),
    )


UNSUPPORTED_REASONS = (
    ReasonCode.DAMAGED_GOODS,
    ReasonCode.SHORTAGE,
    ReasonCode.PRICING_DISCREPANCY,
)


def unsupported_candidates(idx: Index, rng: random.Random) -> list[Claim]:
    """Damage, shortage or overbilling claimed on invoice lines whose records show none:
    nothing damaged, everything received, billed at the agreed price."""
    deliveries = {(d.invoice_id, d.product_id): d for d in idx.world.deliveries}
    pools: dict[ReasonCode, list[Claim]] = {reason: [] for reason in UNSUPPORTED_REASONS}
    for line in idx.world.invoice_lines:
        invoice = idx.invoices[line.invoice_id]
        delivery = deliveries[(line.invoice_id, line.product_id)]
        list_price = idx.products[line.product_id].list_price
        common = {
            "customer_id": invoice.customer_id,
            "product_id": line.product_id,
            "invoice_id": invoice.id,
            "true_amount": Decimal("0.00"),
            "error_type": ErrorType.NO_SUPPORTING_RECORD,
        }
        units = max(1, round(line.quantity * rng.uniform(0.01, 0.06)))
        if delivery.quantity_damaged == 0:
            pools[ReasonCode.DAMAGED_GOODS].append(
                Claim(
                    **common,  # type: ignore[arg-type]
                    reason_code=ReasonCode.DAMAGED_GOODS,
                    claimed_amount=unit_price_amount(line.unit_price, units),
                    units=units,
                    rate=line.unit_price,
                    key=("unsupported", "damaged", line.id),
                )
            )
        if delivery.quantity_received == line.quantity:
            pools[ReasonCode.SHORTAGE].append(
                Claim(
                    **common,  # type: ignore[arg-type]
                    reason_code=ReasonCode.SHORTAGE,
                    claimed_amount=unit_price_amount(line.unit_price, units),
                    units=units,
                    rate=line.unit_price,
                    key=("unsupported", "shortage", line.id),
                )
            )
        if line.unit_price <= list_price:
            claimed_gap = to_cents(list_price * Decimal(rng.randint(3, 10)) / 100)
            pools[ReasonCode.PRICING_DISCREPANCY].append(
                Claim(
                    **common,  # type: ignore[arg-type]
                    reason_code=ReasonCode.PRICING_DISCREPANCY,
                    claimed_amount=per_unit_amount(claimed_gap, line.quantity),
                    units=line.quantity,
                    rate=claimed_gap,
                    key=("unsupported", "pricing", line.id),
                )
            )
    for pool in pools.values():
        rng.shuffle(pool)
    return _round_robin(pools)


SOURCE_INJECTORS: dict[ErrorType, Callable[[Claim, random.Random, Index], Claim | None]] = {
    ErrorType.WRONG_RATE: inject_wrong_rate,
    ErrorType.PARTIAL_WINDOW: inject_partial_window,
    ErrorType.OVERCLAIM: inject_overclaim,
    ErrorType.OUTSIDE_WINDOW: inject_outside_window,
}


def _promo(idx: Index, claim: Claim) -> PromotionRec | None:
    if claim.promotion_id is None:
        return None
    return idx.world.promotions[claim.promotion_id - 1]


# --- placing claims on invoices ------------------------------------------------------


class Ledger:
    """Tracks how much of each invoice is still unpaid, to place deductions."""

    def __init__(self, idx: Index) -> None:
        self.idx = idx
        self.remaining = {i.id: i.total_amount for i in idx.world.invoices}

    def place(self, claim: Claim) -> Claim | None:
        if claim.claimed_amount <= 0:
            return None
        if claim.invoice_id is not None:
            if self.remaining[claim.invoice_id] < claim.claimed_amount:
                return None
            self.remaining[claim.invoice_id] -= claim.claimed_amount
            return claim
        assert claim.not_before is not None
        for invoice in self.idx.invoices_by_customer[claim.customer_id]:
            if invoice.invoice_date > claim.not_before and (
                self.remaining[invoice.id] >= claim.claimed_amount
            ):
                self.remaining[invoice.id] -= claim.claimed_amount
                return replace(claim, invoice_id=invoice.id)
        return None


# --- claim documents -----------------------------------------------------------------

REASON_TEXT = {
    ReasonCode.OFF_INVOICE: "off-invoice allowance",
    ReasonCode.SCAN_DOWN: "scan-down allowance",
    ReasonCode.FEATURE_DISPLAY: "feature/display allowance",
    ReasonCode.LUMP_SUM: "slotting / lump-sum allowance",
    ReasonCode.DAMAGED_GOODS: "damaged goods",
    ReasonCode.SHORTAGE: "shortage",
    ReasonCode.PRICING_DISCREPANCY: "pricing discrepancy",
    ReasonCode.EARLY_PAY_DISCOUNT: "early payment discount",
}


def invoice_number(invoice_id: int) -> str:
    return f"INV-{invoice_id:06d}"


def claim_facts(claim: Claim, claim_date: date, idx: Index) -> ClaimExtract:
    """What the retailer's document says about the claim (not what is owed)."""
    assert claim.invoice_id is not None
    early_pay = claim.reason_code is ReasonCode.EARLY_PAY_DISCOUNT
    per_unit = not early_pay and claim.units is not None and claim.rate is not None
    return ClaimExtract(
        retailer_name=idx.customers[claim.customer_id].name,
        invoice_number=invoice_number(claim.invoice_id),
        deduction_amount=claim.claimed_amount,
        deduction_date=claim_date,
        reason_code=claim.reason_code,
        reference_invoice_number=None
        if claim.ref_invoice_id is None
        else invoice_number(claim.ref_invoice_id),
        product_upc=None if claim.product_id is None else idx.products[claim.product_id].upc,
        period_start=None if claim.period is None else claim.period[0],
        period_end=None if claim.period is None else claim.period[1],
        units=claim.units if per_unit else None,
        unit_rate=claim.rate if per_unit else None,
        discount_pct=claim.rate if early_pay else None,
    )


def render_document(facts: ClaimExtract, idx: Index) -> str:
    """A plain, templated remittance note. Phase 2 rewrites it as messy LLM text."""
    lines = [
        f"Remittance advice from {facts.retailer_name}",
        f"Invoice {facts.invoice_number} short-paid by "
        f"${facts.deduction_amount:,.2f} on {facts.deduction_date.isoformat()}",
        f"Reason: {REASON_TEXT[facts.reason_code]}",
    ]
    if facts.reference_invoice_number is not None:
        lines.append(f"Re: invoice {facts.reference_invoice_number}")
    if facts.product_upc is not None:
        product = idx.products_by_upc[facts.product_upc]
        lines.append(f"Product: {product.brand} {product.name} (UPC {product.upc})")
    if facts.period_start is not None and facts.period_end is not None:
        lines.append(f"Period: {facts.period_start.isoformat()} to {facts.period_end.isoformat()}")
    if facts.discount_pct is not None:
        lines.append(f"Discount: {facts.discount_pct}% of invoice total")
    elif facts.units is not None and facts.unit_rate is not None:
        lines.append(f"Units: {facts.units:,} @ ${facts.unit_rate:,.2f}/unit")
    return "\n".join(lines)


# --- putting it together -------------------------------------------------------------


def _targets(n: int, rates: dict[ErrorType, float]) -> dict[ErrorType, int]:
    targets = {error: round(n * rate) for error, rate in rates.items()}
    targets[ErrorType.NONE] = n - sum(targets.values())
    if targets[ErrorType.NONE] < 0:
        raise ValueError("error rates add up to more than 100%")
    return targets


def _round_robin(pools: dict[ReasonCode, list[Claim]]) -> list[Claim]:
    """Interleave pools so valid claims spread evenly over reason codes."""
    queues = [list(pools[r]) for r in sorted(pools)]
    out: list[Claim] = []
    while any(queues):
        for queue in queues:
            if queue:
                out.append(queue.pop())
    return out


def generate_deductions(
    world: World,
    n: int,
    seed: int,
    error_rates: dict[ErrorType, float] | None = None,
) -> DeductionSet:
    rng = stage_rng(seed, "deductions")
    idx = Index(world)
    ledger = Ledger(idx)
    targets = _targets(n, error_rates or DEFAULT_ERROR_RATES)
    chosen: list[Claim] = []
    used: set[tuple[object, ...]] = set()

    def take(claim: Claim | None) -> bool:
        if claim is None or claim.key in used:
            return False
        placed = ledger.place(claim)
        if placed is None:
            return False
        used.add(claim.key)
        chosen.append(placed)
        return True

    sources = promo_candidates(idx) + line_candidates(idx) + early_pay_candidates(idx, late=False)
    rng.shuffle(sources)

    # Errors that need a particular kind of source go first, so valid claims don't
    # use those sources up. Each source is used at most once.
    for error in (ErrorType.WRONG_RATE, ErrorType.PARTIAL_WINDOW):
        made = 0
        for source in sources:
            if made == targets[error]:
                break
            if source.key not in used and take(SOURCE_INJECTORS[error](source, rng, idx)):
                used.add(source.key)
                made += 1

    pools: dict[ReasonCode, list[Claim]] = defaultdict(list)
    for source in sources:
        if source.key not in used:
            pools[source.reason_code].append(source)
    valid_made = 0
    valid_claims: list[Claim] = []
    for source in _round_robin(pools):
        if valid_made == targets[ErrorType.NONE]:
            break
        if take(source):
            valid_made += 1
            valid_claims.append(chosen[-1])

    made = 0
    for source in sources:
        if made == targets[ErrorType.OVERCLAIM]:
            break
        if source.key not in used:
            claim = inject_overclaim(source, rng, idx)
            if claim is not None and take(claim):
                used.add(source.key)
                made += 1

    # These describe new situations, so they may reuse a promotion already claimed.
    promo_sources = [s for s in sources if s.promotion_id is not None]
    made = 0
    for source in promo_sources:
        if made == targets[ErrorType.OUTSIDE_WINDOW]:
            break
        claim = inject_outside_window(source, rng, idx)
        if claim is not None and take(replace(claim, key=("outside", source.promotion_id))):
            made += 1

    made = 0
    for _ in range(targets[ErrorType.NO_MATCHING_PROMO] * 50):
        if made == targets[ErrorType.NO_MATCHING_PROMO]:
            break
        if take(inject_no_matching_promo(idx, rng)):
            made += 1

    made = 0
    for original in valid_claims:  # interleaved by reason code, so duplicates vary too
        if made == targets[ErrorType.DUPLICATE]:
            break
        assert original.invoice_id is not None
        if take(make_duplicate(original, idx.invoices[original.invoice_id], rng)):
            made += 1

    late = early_pay_candidates(idx, late=True)
    rng.shuffle(late)
    made = 0
    for claim in late:
        if made == targets[ErrorType.LATE_EARLY_PAY]:
            break
        if take(claim):
            made += 1

    made = 0
    for claim in unsupported_candidates(idx, rng):
        if made == targets[ErrorType.NO_SUPPORTING_RECORD]:
            break
        if take(claim):
            made += 1

    return _finish(chosen, idx, ledger)


def _finish(claims: list[Claim], idx: Index, ledger: Ledger) -> DeductionSet:
    """Number the claims in date order and write deductions, labels and payments."""
    dated = sorted(
        claims,
        key=lambda c: (idx.paid_on(c.invoice_id or 0), c.invoice_id, c.reason_code, repr(c.key)),
    )
    deductions: list[DeductionRec] = []
    labels: list[LabelRec] = []
    facts: list[ClaimExtract] = []
    for i, claim in enumerate(dated, start=1):
        assert claim.invoice_id is not None
        claim_date = idx.paid_on(claim.invoice_id)
        facts.append(claim_facts(claim, claim_date, idx))
        deductions.append(
            DeductionRec(
                id=i,
                customer_id=claim.customer_id,
                invoice_id=claim.invoice_id,
                product_id=claim.product_id,
                claimed_amount=claim.claimed_amount,
                claim_date=claim_date,
                reason_code=claim.reason_code,
                raw_document=render_document(facts[-1], idx),
            )
        )
        labels.append(
            LabelRec(
                deduction_id=i,
                true_status=ERROR_STATUS[claim.error_type],
                true_amount=claim.true_amount,
                error_type=claim.error_type,
                true_promotion_id=claim.promotion_id,
            )
        )
    payments = [
        PaymentRec(
            id=n,
            invoice_id=invoice.id,
            payment_date=idx.paid_on(invoice.id),
            amount_paid=ledger.remaining[invoice.id],
        )
        for n, invoice in enumerate(idx.world.invoices, start=1)
    ]
    return DeductionSet(deductions, labels, payments, facts)
