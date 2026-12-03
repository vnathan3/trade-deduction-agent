from collections import defaultdict
from dataclasses import replace
from decimal import Decimal
from itertools import pairwise

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from deductions.db.models import Delivery, InvoiceLine, Sale
from deductions.enums import PromoType
from deductions.generator.persist import save_world
from deductions.generator.products import bundled_catalog
from deductions.generator.world import World, WorldConfig, generate_world


@pytest.fixture(scope="module")
def world() -> World:
    return generate_world(bundled_catalog(), seed=42)


def test_same_seed_same_world(world: World) -> None:
    assert generate_world(bundled_catalog(), seed=42) == world


def test_different_seed_different_world(world: World) -> None:
    other = generate_world(bundled_catalog(), seed=7)
    assert other.promotions != world.promotions
    assert other.invoices != world.invoices


def test_sizes_match_config(world: World) -> None:
    config = world.config
    assert len(world.customers) == config.n_customers
    assert len(world.products) == config.n_products
    assert len(world.promotions) == config.n_promotions
    assert all(len(ids) == config.assortment_size for ids in world.assortments.values())
    assert len(world.sales) == config.n_customers * config.assortment_size * config.weeks
    assert len(world.deliveries) == len(world.invoice_lines)
    assert set(world.payment_dates) == {i.id for i in world.invoices}


def test_every_promo_type_appears(world: World) -> None:
    assert {p.promo_type for p in world.promotions} == set(PromoType)


def test_promotions_are_well_formed(world: World) -> None:
    by_pair = defaultdict(list)
    for promo in world.promotions:
        assert promo.product_id in world.assortments[promo.customer_id]
        assert promo.start_date <= promo.end_date
        assert promo.start_date.weekday() == 0  # windows start on Mondays
        if promo.promo_type in (PromoType.OFF_INVOICE, PromoType.SCAN_DOWN):
            assert promo.rate is not None and promo.rate > 0
            assert promo.lump_sum_amount is None
        if promo.promo_type is PromoType.LUMP_SUM:
            assert promo.lump_sum_amount is not None and promo.rate is None
        assert (promo.rate is None) != (promo.lump_sum_amount is None)
        by_pair[(promo.customer_id, promo.product_id)].append(promo)

    for promos in by_pair.values():  # no overlapping windows on the same customer/product
        promos.sort(key=lambda p: p.start_date)
        for earlier, later in pairwise(promos):
            assert earlier.end_date < later.start_date


def test_invoice_totals_match_lines(world: World) -> None:
    totals: dict[int, Decimal] = defaultdict(Decimal)
    for line in world.invoice_lines:
        assert line.quantity > 0 and line.quantity % 12 == 0
        totals[line.invoice_id] += line.unit_price * line.quantity
    for invoice in world.invoices:
        assert invoice.total_amount == totals[invoice.id]


def test_some_lines_are_billed_above_list_price(world: World) -> None:
    price = {p.id: p.list_price for p in world.products}
    over = [line for line in world.invoice_lines if line.unit_price > price[line.product_id]]
    assert over, "pricing-discrepancy claims need lines billed above list"
    assert all(line.unit_price >= price[line.product_id] for line in world.invoice_lines)


def test_deliveries_have_shortages_and_damage(world: World) -> None:
    shipped = {(line.invoice_id, line.product_id): line.quantity for line in world.invoice_lines}
    for d in world.deliveries:
        assert (
            0 <= d.quantity_damaged <= d.quantity_received <= shipped[(d.invoice_id, d.product_id)]
        )
    assert any(
        d.quantity_received < shipped[(d.invoice_id, d.product_id)] for d in world.deliveries
    )
    assert any(d.quantity_damaged > 0 for d in world.deliveries)


def test_payment_dates_cover_early_on_time_and_late(world: World) -> None:
    customers = {c.id: c for c in world.customers}
    kinds = set()
    for invoice in world.invoices:
        c = customers[invoice.customer_id]
        days = (world.payment_dates[invoice.id] - invoice.invoice_date).days
        assert days > 0
        if days <= c.early_pay_discount_days:
            kinds.add("early")
        elif days <= c.net_days:
            kinds.add("on_time")
        else:
            kinds.add("late")
    assert kinds == {"early", "on_time", "late"}


def test_promotions_lift_sales(world: World) -> None:
    weekly = {(s.customer_id, s.product_id, s.week_start): s.units_sold for s in world.sales}
    lifts = []
    for promo in world.promotions:
        if promo.promo_type is not PromoType.FEATURE_DISPLAY:
            continue
        key = (promo.customer_id, promo.product_id)
        during = [
            u
            for (c, p, w), u in weekly.items()
            if (c, p) == key and promo.start_date <= w <= promo.end_date
        ]
        before_after = [
            u
            for (c, p, w), u in weekly.items()
            if (c, p) == key and not promo.start_date <= w <= promo.end_date
        ]
        lifts.append(sum(during) / len(during) / (sum(before_after) / len(before_after)))
    assert sum(lifts) / len(lifts) > 1.3


def test_world_saves_to_database(world: World, session: Session) -> None:
    save_world(session, world)
    session.commit()
    assert session.scalar(select(func.count()).select_from(Sale)) == len(world.sales)
    assert session.scalar(select(func.count()).select_from(InvoiceLine)) == len(world.invoice_lines)
    assert session.scalar(select(func.count()).select_from(Delivery)) == len(world.deliveries)


def test_config_controls_size() -> None:
    small = replace(
        WorldConfig(), n_customers=3, n_products=30, n_promotions=12, assortment_size=10, weeks=26
    )
    world = generate_world(bundled_catalog(), seed=1, config=small)
    assert len(world.customers) == 3
    assert len(world.promotions) == 12
    assert max(s.week_start for s in world.sales) < small.start.replace(year=small.start.year + 1)
