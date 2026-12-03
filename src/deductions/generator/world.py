"""The synthetic business world that deductions are checked against.

Everything here is a pure function of (config, seed): customers, their product
assortments, promotions, invoices with lines, deliveries, weekly sales, and the
date each invoice gets paid. Payment *amounts* depend on the deductions the
retailer takes, so the deduction generator sets those later.

Records carry explicit ids, so the same seed always produces the same rows with
the same keys, and determinism can be checked by plain equality.
"""

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal

from deductions.enums import PromoType
from deductions.generator.products import CatalogEntry, ProductSpec, sample_products

CENT = Decimal("0.01")


@dataclass(frozen=True)
class WorldConfig:
    n_customers: int = 10
    n_products: int = 100
    n_promotions: int = 150
    assortment_size: int = 40  # products each customer carries
    start: date = date(2025, 1, 6)  # a Monday, so sales weeks line up
    weeks: int = 52
    invoice_every_days: int = 14
    pricing_error_rate: float = 0.06  # invoice lines billed above list price
    shortage_rate: float = 0.08  # deliveries that arrive short
    damage_rate: float = 0.08  # deliveries with damaged units
    forward_buy_lift: tuple[float, float] = (1.5, 2.5)  # extra ordering on off-invoice deals


@dataclass(frozen=True)
class CustomerRec:
    id: int
    name: str
    region: str
    early_pay_discount_pct: Decimal
    early_pay_discount_days: int
    net_days: int


@dataclass(frozen=True)
class ProductRec:
    id: int
    upc: str
    name: str
    brand: str
    category: str
    list_price: Decimal


@dataclass(frozen=True)
class PromotionRec:
    id: int
    customer_id: int
    product_id: int
    promo_type: PromoType
    rate: Decimal | None
    lump_sum_amount: Decimal | None
    start_date: date
    end_date: date
    requires_proof: bool


@dataclass(frozen=True)
class InvoiceLineRec:
    id: int
    invoice_id: int
    product_id: int
    quantity: int
    unit_price: Decimal


@dataclass(frozen=True)
class InvoiceRec:
    id: int
    customer_id: int
    invoice_date: date
    due_date: date
    total_amount: Decimal


@dataclass(frozen=True)
class DeliveryRec:
    id: int
    invoice_id: int
    product_id: int
    quantity_received: int
    quantity_damaged: int


@dataclass(frozen=True)
class SaleRec:
    id: int
    customer_id: int
    product_id: int
    week_start: date
    units_sold: int


@dataclass(frozen=True)
class World:
    config: WorldConfig
    customers: list[CustomerRec]
    products: list[ProductRec]
    assortments: dict[int, list[int]]  # customer id -> product ids carried
    promotions: list[PromotionRec]
    invoices: list[InvoiceRec]
    invoice_lines: list[InvoiceLineRec]
    deliveries: list[DeliveryRec]
    sales: list[SaleRec]
    payment_dates: dict[int, date] = field(default_factory=dict)  # invoice id -> date


# --- helpers -------------------------------------------------------------------------


def stage_rng(seed: int, stage: str) -> random.Random:
    """A separate random stream per stage, so changing one stage leaves the others alone."""
    return random.Random(f"{seed}:{stage}")


def money_between(rng: random.Random, low: Decimal, high: Decimal) -> Decimal:
    return Decimal(rng.randint(int(low * 100), int(high * 100))).scaleb(-2)


def to_cents(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


# --- customers -----------------------------------------------------------------------

RETAILERS: list[tuple[str, str]] = [
    ("Northeast Grocery Co.", "Northeast"),
    ("Harborview Markets", "Northeast"),
    ("Blue Ridge Foods", "Southeast"),
    ("Sunbelt Supermarkets", "Southeast"),
    ("Prairie Fresh Grocers", "Midwest"),
    ("Lakeshore Food Stores", "Midwest"),
    ("Mesa Valley Markets", "Southwest"),
    ("Red Rock Grocery", "Southwest"),
    ("Cascade Pantry", "West"),
    ("Golden Coast Foods", "West"),
    ("Riverbend Co-op", "Midwest"),
    ("Pinecrest Markets", "Northeast"),
]

# (discount %, discount days, net days). "0/0 net 30" means no early-pay discount.
PAYMENT_TERMS: list[tuple[Decimal, int, int]] = [
    (Decimal("2.00"), 10, 30),
    (Decimal("2.00"), 10, 30),
    (Decimal("1.00"), 10, 30),
    (Decimal("1.00"), 15, 45),
    (Decimal("0.00"), 0, 30),
]


def generate_customers(config: WorldConfig, seed: int) -> list[CustomerRec]:
    if config.n_customers > len(RETAILERS):
        raise ValueError(f"at most {len(RETAILERS)} customers are available")
    rng = stage_rng(seed, "customers")
    picked = rng.sample(RETAILERS, config.n_customers)
    customers = []
    for i, (name, region) in enumerate(picked, start=1):
        pct, days, net = rng.choice(PAYMENT_TERMS)
        customers.append(CustomerRec(i, name, region, pct, days, net))
    return customers


# --- products and assortments ----------------------------------------------------------


def build_products(catalog: list[CatalogEntry], config: WorldConfig, seed: int) -> list[ProductRec]:
    specs: list[ProductSpec] = sample_products(catalog, config.n_products, seed)
    return [ProductRec(id=i, **spec.model_dump()) for i, spec in enumerate(specs, start=1)]


def generate_assortments(
    customers: list[CustomerRec], products: list[ProductRec], config: WorldConfig, seed: int
) -> dict[int, list[int]]:
    rng = stage_rng(seed, "assortments")
    product_ids = [p.id for p in products]
    size = min(config.assortment_size, len(product_ids))
    return {c.id: sorted(rng.sample(product_ids, size)) for c in customers}


def generate_base_demand(
    assortments: dict[int, list[int]], seed: int
) -> dict[tuple[int, int], float]:
    """Typical weekly units per (customer, product), before seasonality and promo lift."""
    rng = stage_rng(seed, "demand")
    return {
        (customer_id, product_id): rng.lognormvariate(5.0, 0.6)  # median ~150 units/week
        for customer_id, product_ids in sorted(assortments.items())
        for product_id in product_ids
    }


# --- promotions ----------------------------------------------------------------------

PROMO_TYPE_WEIGHTS: dict[PromoType, int] = {
    PromoType.OFF_INVOICE: 30,
    PromoType.SCAN_DOWN: 30,
    PromoType.FEATURE_DISPLAY: 25,
    PromoType.LUMP_SUM: 15,
}


def _per_unit_rate(rng: random.Random, list_price: Decimal, low_pct: int, high_pct: int) -> Decimal:
    pct = Decimal(rng.randint(low_pct, high_pct)) / 100
    return max(to_cents(list_price * pct), CENT)


def generate_promotions(
    customers: list[CustomerRec],
    products: list[ProductRec],
    assortments: dict[int, list[int]],
    config: WorldConfig,
    seed: int,
) -> list[PromotionRec]:
    """Promotions spread evenly over customers. A customer never has two promotions on
    the same product at the same time, so every claim has at most one matching promo."""
    rng = stage_rng(seed, "promotions")
    price = {p.id: p.list_price for p in products}
    types = list(PROMO_TYPE_WEIGHTS)
    weights = list(PROMO_TYPE_WEIGHTS.values())
    booked: dict[tuple[int, int], list[tuple[date, date]]] = {}
    promotions: list[PromotionRec] = []

    attempts = 0
    while len(promotions) < config.n_promotions:
        attempts += 1
        if attempts > config.n_promotions * 50:
            raise RuntimeError("could not place promotions without overlaps; add weeks")
        customer = customers[len(promotions) % len(customers)]
        product_id = rng.choice(assortments[customer.id])
        promo_type = rng.choices(types, weights)[0]

        weeks = 4 if promo_type is PromoType.LUMP_SUM else rng.randint(2, 8)
        first_week = rng.randint(0, config.weeks - weeks)
        start = config.start + timedelta(weeks=first_week)
        end = start + timedelta(weeks=weeks, days=-1)
        existing = booked.setdefault((customer.id, product_id), [])
        if any(start <= e_end and s_start <= end for s_start, e_end in existing):
            continue

        rate: Decimal | None = None
        lump_sum: Decimal | None = None
        if promo_type in (PromoType.OFF_INVOICE, PromoType.SCAN_DOWN):
            rate = _per_unit_rate(rng, price[product_id], 5, 20)
        elif promo_type is PromoType.FEATURE_DISPLAY:
            if rng.random() < 0.5:
                rate = _per_unit_rate(rng, price[product_id], 5, 15)
            else:
                lump_sum = Decimal(rng.randint(20, 100) * 50).quantize(CENT)  # $1,000-$5,000
        else:
            lump_sum = Decimal(rng.randint(25, 150) * 100).quantize(CENT)  # $2,500-$15,000 slotting

        existing.append((start, end))
        promotions.append(
            PromotionRec(
                id=len(promotions) + 1,
                customer_id=customer.id,
                product_id=product_id,
                promo_type=promo_type,
                rate=rate,
                lump_sum_amount=lump_sum,
                start_date=start,
                end_date=end,
                requires_proof=promo_type in (PromoType.SCAN_DOWN, PromoType.FEATURE_DISPLAY),
            )
        )
    return promotions


# --- sales ---------------------------------------------------------------------------

# Promotions that drive shelf sales, and how much they lift weekly units.
LIFT_RANGE: dict[PromoType, tuple[float, float]] = {
    PromoType.SCAN_DOWN: (1.2, 1.6),
    PromoType.FEATURE_DISPLAY: (1.4, 2.2),
}


def generate_sales(
    base_demand: dict[tuple[int, int], float],
    promotions: list[PromotionRec],
    config: WorldConfig,
    seed: int,
) -> list[SaleRec]:
    rng = stage_rng(seed, "sales")
    lifted: dict[tuple[int, int], list[PromotionRec]] = {}
    for promo in promotions:
        if promo.promo_type in LIFT_RANGE:
            lifted.setdefault((promo.customer_id, promo.product_id), []).append(promo)
    lift_factor = {
        p.id: rng.uniform(*LIFT_RANGE[p.promo_type])
        for p in promotions
        if p.promo_type in LIFT_RANGE
    }

    sales: list[SaleRec] = []
    for (customer_id, product_id), base in sorted(base_demand.items()):
        for week in range(config.weeks):
            week_start = config.start + timedelta(weeks=week)
            units = base * rng.uniform(0.85, 1.15)
            for promo in lifted.get((customer_id, product_id), []):
                if promo.start_date <= week_start <= promo.end_date:
                    units *= lift_factor[promo.id]
            sales.append(SaleRec(len(sales) + 1, customer_id, product_id, week_start, round(units)))
    return sales


# --- invoices, deliveries, payment dates ---------------------------------------------


def generate_invoices(
    customers: list[CustomerRec],
    products: list[ProductRec],
    assortments: dict[int, list[int]],
    base_demand: dict[tuple[int, int], float],
    promotions: list[PromotionRec],
    config: WorldConfig,
    seed: int,
) -> tuple[list[InvoiceRec], list[InvoiceLineRec]]:
    """A shipment to each customer every `invoice_every_days`, covering that stretch's
    expected sales in cases of 12. A few lines are billed above list price.

    During an off-invoice deal the retailer forward-buys: the deal product is on every
    shipment in the window, in larger quantities."""
    rng = stage_rng(seed, "invoices")
    price = {p.id: p.list_price for p in products}
    off_invoice = [p for p in promotions if p.promo_type is PromoType.OFF_INVOICE]
    end = config.start + timedelta(weeks=config.weeks)
    invoices: list[InvoiceRec] = []
    lines: list[InvoiceLineRec] = []

    for customer in customers:
        day = config.start + timedelta(days=rng.randint(0, config.invoice_every_days - 1))
        while day < end:
            invoice_id = len(invoices) + 1
            deals = {
                p.product_id
                for p in off_invoice
                if p.customer_id == customer.id and p.start_date <= day <= p.end_date
            }
            picked = set(rng.sample(assortments[customer.id], rng.randint(3, 8)))
            total = Decimal(0)
            for product_id in sorted(picked | deals):
                expected = base_demand[(customer.id, product_id)] * config.invoice_every_days / 7
                if product_id in deals:
                    expected *= rng.uniform(*config.forward_buy_lift)
                cases = max(1, round(expected * rng.uniform(0.9, 1.2) / 12))
                unit_price = price[product_id]
                if rng.random() < config.pricing_error_rate:
                    unit_price = to_cents(unit_price * Decimal(rng.randint(103, 110)) / 100)
                quantity = cases * 12
                lines.append(
                    InvoiceLineRec(len(lines) + 1, invoice_id, product_id, quantity, unit_price)
                )
                total += unit_price * quantity
            invoices.append(
                InvoiceRec(
                    invoice_id,
                    customer.id,
                    day,
                    day + timedelta(days=customer.net_days),
                    total,
                )
            )
            day += timedelta(days=config.invoice_every_days)
    return invoices, lines


def generate_deliveries(
    lines: list[InvoiceLineRec], config: WorldConfig, seed: int
) -> list[DeliveryRec]:
    rng = stage_rng(seed, "deliveries")
    deliveries: list[DeliveryRec] = []
    for line in lines:
        received = line.quantity
        if rng.random() < config.shortage_rate:
            received -= max(1, round(line.quantity * rng.uniform(0.01, 0.10)))
        damaged = 0
        if rng.random() < config.damage_rate:
            damaged = max(1, round(received * rng.uniform(0.01, 0.05)))
        deliveries.append(
            DeliveryRec(len(deliveries) + 1, line.invoice_id, line.product_id, received, damaged)
        )
    return deliveries


def generate_payment_dates(
    invoices: list[InvoiceRec], customers: list[CustomerRec], seed: int
) -> dict[int, date]:
    """When each invoice is paid: inside the early-pay window, on terms, or late."""
    rng = stage_rng(seed, "payments")
    terms = {c.id: c for c in customers}
    dates: dict[int, date] = {}
    for invoice in invoices:
        c = terms[invoice.customer_id]
        roll = rng.random()
        if c.early_pay_discount_days and roll < 0.30:
            days = rng.randint(1, c.early_pay_discount_days)
        elif roll < 0.85:
            days = rng.randint(c.early_pay_discount_days + 1, c.net_days)
        else:
            days = rng.randint(c.net_days + 1, c.net_days + 20)
        dates[invoice.id] = invoice.invoice_date + timedelta(days=days)
    return dates


# --- everything ----------------------------------------------------------------------


def generate_world(
    catalog: list[CatalogEntry], seed: int, config: WorldConfig | None = None
) -> World:
    config = config or WorldConfig()
    customers = generate_customers(config, seed)
    products = build_products(catalog, config, seed)
    assortments = generate_assortments(customers, products, config, seed)
    base_demand = generate_base_demand(assortments, seed)
    promotions = generate_promotions(customers, products, assortments, config, seed)
    invoices, lines = generate_invoices(
        customers, products, assortments, base_demand, promotions, config, seed
    )
    return World(
        config=config,
        customers=customers,
        products=products,
        assortments=assortments,
        promotions=promotions,
        invoices=invoices,
        invoice_lines=lines,
        deliveries=generate_deliveries(lines, config, seed),
        sales=generate_sales(base_demand, promotions, config, seed),
        payment_dates=generate_payment_dates(invoices, customers, seed),
    )
