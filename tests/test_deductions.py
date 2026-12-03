"""Phase 1 checks on the generated deductions and their ground-truth labels."""

import re
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from deductions.amounts import resolve
from deductions.db.models import Deduction, DeductionLabel, Payment
from deductions.db.session import make_engine, make_session_factory
from deductions.enums import ERROR_STATUS, DeductionStatus, ErrorType, PromoType, ReasonCode
from deductions.generator.cli import main
from deductions.generator.deductions import (
    DeductionRec,
    DeductionSet,
    LabelRec,
    generate_deductions,
)
from deductions.generator.persist import save_deductions, save_world
from deductions.generator.products import bundled_catalog
from deductions.generator.world import World, generate_world

SEED = 42
N = 500


@pytest.fixture(scope="module")
def world() -> World:
    return generate_world(bundled_catalog(), seed=SEED)


@pytest.fixture(scope="module")
def dataset(world: World) -> DeductionSet:
    return generate_deductions(world, N, seed=SEED)


# --- determinism ----------------------------------------------------------------------


def test_same_seed_same_deductions(world: World, dataset: DeductionSet) -> None:
    again = generate_deductions(generate_world(bundled_catalog(), seed=SEED), N, seed=SEED)
    assert again == dataset


def test_different_seed_different_deductions(dataset: DeductionSet) -> None:
    other = generate_deductions(generate_world(bundled_catalog(), seed=7), N, seed=7)
    assert other.deductions != dataset.deductions


# --- mix -------------------------------------------------------------------------------


def test_requested_count_and_status_mix(dataset: DeductionSet) -> None:
    assert len(dataset.deductions) == len(dataset.labels) == N
    shares = Counter(label.true_status for label in dataset.labels)
    assert shares[DeductionStatus.VALID] / N == pytest.approx(0.70, abs=0.03)
    assert shares[DeductionStatus.PARTIAL] / N == pytest.approx(0.15, abs=0.03)
    assert shares[DeductionStatus.INVALID] / N == pytest.approx(0.15, abs=0.03)


def test_every_error_type_appears(dataset: DeductionSet) -> None:
    assert {label.error_type for label in dataset.labels} == set(ErrorType)


def test_every_reason_code_appears_as_valid(dataset: DeductionSet) -> None:
    valid = {
        d.reason_code
        for d, label in zip(dataset.deductions, dataset.labels, strict=True)
        if label.true_status is DeductionStatus.VALID
    }
    assert valid == set(ReasonCode)


# --- label consistency ------------------------------------------------------------------


def test_labels_follow_resolution_rules(dataset: DeductionSet) -> None:
    for deduction, label in zip(dataset.deductions, dataset.labels, strict=True):
        assert label.deduction_id == deduction.id
        assert label.true_status is ERROR_STATUS[label.error_type]
        status, approved = resolve(deduction.claimed_amount, label.true_amount)
        assert status is label.true_status, deduction.raw_document
        assert approved == label.true_amount
        if label.true_status is DeductionStatus.VALID:
            assert deduction.claimed_amount == label.true_amount


def test_valid_amounts_recomputed_from_world(world: World, dataset: DeductionSet) -> None:
    """Re-derive what each valid claim is owed from the world tables alone."""
    promos = {p.id: p for p in world.promotions}
    customers = {c.id: c for c in world.customers}
    invoices = {i.id: i for i in world.invoices}
    products = {p.id: p for p in world.products}
    lines = {(line.invoice_id, line.product_id): line for line in world.invoice_lines}
    deliveries = {(d.invoice_id, d.product_id): d for d in world.deliveries}
    sales = {(s.customer_id, s.product_id, s.week_start): s.units_sold for s in world.sales}

    def doc_field(doc: str, name: str) -> str:
        match = re.search(rf"^{name}: (.+)$", doc, re.M)
        assert match, f"{name} missing from:\n{doc}"
        return match.group(1)

    checked: Counter[ReasonCode] = Counter()
    for d, label in zip(dataset.deductions, dataset.labels, strict=True):
        if label.error_type is not ErrorType.NONE:
            continue
        reason = d.reason_code
        if reason in (
            ReasonCode.DAMAGED_GOODS,
            ReasonCode.SHORTAGE,
            ReasonCode.PRICING_DISCREPANCY,
        ):
            assert d.product_id is not None
            line = lines[(d.invoice_id, d.product_id)]
            delivery = deliveries[(d.invoice_id, d.product_id)]
            if reason is ReasonCode.DAMAGED_GOODS:
                expected = line.unit_price * delivery.quantity_damaged
            elif reason is ReasonCode.SHORTAGE:
                expected = line.unit_price * (line.quantity - delivery.quantity_received)
            else:
                expected = (line.unit_price - products[d.product_id].list_price) * line.quantity
        elif reason is ReasonCode.EARLY_PAY_DISCOUNT:
            invoice, c = invoices[d.invoice_id], customers[d.customer_id]
            assert (d.claim_date - invoice.invoice_date).days <= c.early_pay_discount_days
            expected = (invoice.total_amount * c.early_pay_discount_pct / 100).quantize(
                Decimal("0.01")
            )
        else:
            promo = promos[label.true_promotion_id or 0]
            assert (promo.customer_id, promo.product_id) == (d.customer_id, d.product_id)
            start, end = (
                date.fromisoformat(x) for x in doc_field(d.raw_document, "Period").split(" to ")
            )
            assert promo.start_date <= start <= end <= promo.end_date
            if promo.rate is None:
                expected = promo.lump_sum_amount or Decimal(0)
            elif promo.promo_type is PromoType.OFF_INVOICE:
                expected = promo.rate * lines[(d.invoice_id, promo.product_id)].quantity
            else:
                units = sum(
                    u
                    for (c, p, w), u in sales.items()
                    if (c, p) == (d.customer_id, d.product_id) and start <= w <= end
                )
                expected = promo.rate * units
        assert label.true_amount == expected.quantize(Decimal("0.01")), d.raw_document
        checked[reason] += 1
    assert set(checked) == set(ReasonCode)


# --- error types ------------------------------------------------------------------------


def _by_error(dataset: DeductionSet, error: ErrorType) -> list[tuple[DeductionRec, LabelRec]]:
    return [
        (d, label)
        for d, label in zip(dataset.deductions, dataset.labels, strict=True)
        if label.error_type is error
    ]


def test_no_matching_promo_has_no_promotion(world: World, dataset: DeductionSet) -> None:
    promoted = {(p.customer_id, p.product_id) for p in world.promotions}
    for d, label in _by_error(dataset, ErrorType.NO_MATCHING_PROMO):
        assert label.true_promotion_id is None
        assert (d.customer_id, d.product_id) not in promoted


def test_duplicates_repeat_an_earlier_valid_claim(dataset: DeductionSet) -> None:
    valid = [
        (d, label)
        for d, label in zip(dataset.deductions, dataset.labels, strict=True)
        if label.error_type is ErrorType.NONE
    ]
    for dup, label in _by_error(dataset, ErrorType.DUPLICATE):
        originals = [
            d
            for d, lb in valid
            if lb.true_promotion_id == label.true_promotion_id
            and (d.reason_code, d.product_id) == (dup.reason_code, dup.product_id)
            and d.claimed_amount == dup.claimed_amount
            and d.claim_date < dup.claim_date
            and d.invoice_id != dup.invoice_id
        ]
        assert originals, dup.raw_document


def test_duplicates_cover_non_promo_claims(dataset: DeductionSet) -> None:
    reasons = {d.reason_code for d, _ in _by_error(dataset, ErrorType.DUPLICATE)}
    assert reasons & {ReasonCode.DAMAGED_GOODS, ReasonCode.SHORTAGE, ReasonCode.PRICING_DISCREPANCY}


def test_unsupported_claims_have_no_supporting_record(world: World, dataset: DeductionSet) -> None:
    lines = {(line.invoice_id, line.product_id): line for line in world.invoice_lines}
    deliveries = {(d.invoice_id, d.product_id): d for d in world.deliveries}
    products = {p.id: p for p in world.products}
    found = _by_error(dataset, ErrorType.NO_SUPPORTING_RECORD)
    assert found
    for d, label in found:
        assert d.product_id is not None
        assert label.true_amount == 0 and label.true_promotion_id is None
        line, delivery = (
            lines[(d.invoice_id, d.product_id)],
            deliveries[(d.invoice_id, d.product_id)],
        )
        if d.reason_code is ReasonCode.DAMAGED_GOODS:
            assert delivery.quantity_damaged == 0
        elif d.reason_code is ReasonCode.SHORTAGE:
            assert delivery.quantity_received == line.quantity
        else:
            assert d.reason_code is ReasonCode.PRICING_DISCREPANCY
            assert line.unit_price <= products[d.product_id].list_price


def test_line_level_reasons_can_be_invalid(dataset: DeductionSet) -> None:
    """A rules baseline must not be able to approve every damage, shortage or pricing claim."""
    invalid = Counter(
        d.reason_code
        for d, label in zip(dataset.deductions, dataset.labels, strict=True)
        if label.true_status is DeductionStatus.INVALID
    )
    for reason in (ReasonCode.DAMAGED_GOODS, ReasonCode.SHORTAGE, ReasonCode.PRICING_DISCREPANCY):
        assert invalid[reason] >= 2, invalid


def test_late_early_pay_was_paid_late(world: World, dataset: DeductionSet) -> None:
    customers = {c.id: c for c in world.customers}
    invoices = {i.id: i for i in world.invoices}
    for d, _ in _by_error(dataset, ErrorType.LATE_EARLY_PAY):
        days = (d.claim_date - invoices[d.invoice_id].invoice_date).days
        assert days > customers[d.customer_id].early_pay_discount_days


def test_window_errors_fall_outside_the_promotion(world: World, dataset: DeductionSet) -> None:
    promos = {p.id: p for p in world.promotions}
    for error in (ErrorType.PARTIAL_WINDOW, ErrorType.OUTSIDE_WINDOW):
        for d, label in _by_error(dataset, error):
            promo = promos[label.true_promotion_id or 0]
            match = re.search(r"^Period: (\S+) to (\S+)$", d.raw_document, re.M)
            assert match
            start, end = (date.fromisoformat(x) for x in match.groups())
            assert end > promo.end_date
            if error is ErrorType.OUTSIDE_WINDOW:
                assert start > promo.end_date
            else:
                assert start <= promo.end_date


# --- documents and payments -------------------------------------------------------------


def test_documents_never_mention_labels(dataset: DeductionSet) -> None:
    banned = re.compile(r"valid|invalid|partial|duplicate|overclaim|error|wrong", re.I)
    for d in dataset.deductions:
        assert not banned.search(d.raw_document), d.raw_document


def test_payments_net_out_deductions(world: World, dataset: DeductionSet) -> None:
    deducted: defaultdict[int, Decimal] = defaultdict(Decimal)
    for d in dataset.deductions:
        deducted[d.invoice_id] += d.claimed_amount
        assert d.claim_date == world.payment_dates[d.invoice_id]
    assert len(dataset.payments) == len(world.invoices)
    for payment, invoice in zip(dataset.payments, world.invoices, strict=True):
        assert payment.invoice_id == invoice.id
        assert payment.amount_paid == invoice.total_amount - deducted[invoice.id]
        assert payment.amount_paid >= 0


# --- database and CLI -------------------------------------------------------------------


def test_dataset_saves_to_database(world: World, dataset: DeductionSet, session: Session) -> None:
    save_world(session, world)
    save_deductions(session, dataset)
    session.commit()
    assert session.scalar(select(func.count()).select_from(Deduction)) == N
    assert session.scalar(select(func.count()).select_from(DeductionLabel)) == N
    assert session.scalar(select(func.count()).select_from(Payment)) == len(world.invoices)


def _dump(url: str) -> list[tuple[object, ...]]:
    engine = make_engine(url)
    with make_session_factory(engine)() as s:
        rows: list[tuple[object, ...]] = [
            (d.id, d.invoice_id, d.claimed_amount, d.raw_document, lb.true_status, lb.true_amount)
            for d, lb in s.execute(
                select(Deduction, DeductionLabel)
                .join(DeductionLabel, DeductionLabel.deduction_id == Deduction.id)
                .order_by(Deduction.id)
            )
        ]
    engine.dispose()
    return rows


def test_cli_builds_identical_databases(tmp_path: Path) -> None:
    urls = []
    for name in ("a", "b"):
        url = f"sqlite:///{tmp_path / name}.db"
        report = tmp_path / f"{name}.md"
        main(
            ["--seed", "3", "--n-deductions", "200", "--database-url", url, "--report", str(report)]
        )
        assert "| valid |" in report.read_text()
        urls.append(url)
    first = _dump(urls[0])
    assert len(first) == 200
    assert first == _dump(urls[1])
