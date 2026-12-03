"""Write generated records to the database, keeping their ids."""

from dataclasses import asdict

from sqlalchemy.orm import Session

from deductions.db.models import (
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
    Sale,
)
from deductions.generator.deductions import DeductionSet
from deductions.generator.world import World


def save_world(session: Session, world: World) -> None:
    """Insert the world in foreign-key order. Payments come later, with the deductions."""
    session.add_all(Customer(**asdict(c)) for c in world.customers)
    session.add_all(Product(**asdict(p)) for p in world.products)
    session.flush()
    session.add_all(Promotion(**asdict(p)) for p in world.promotions)
    session.add_all(Invoice(**asdict(i)) for i in world.invoices)
    session.flush()
    session.add_all(InvoiceLine(**asdict(line)) for line in world.invoice_lines)
    session.add_all(Delivery(**asdict(d)) for d in world.deliveries)
    session.add_all(Sale(**asdict(s)) for s in world.sales)
    session.flush()


def save_deductions(session: Session, deduction_set: DeductionSet) -> None:
    """Insert deductions, their ground truth (labels and document facts), and payments."""
    session.add_all(Deduction(**asdict(d)) for d in deduction_set.deductions)
    session.add_all(Payment(**asdict(p)) for p in deduction_set.payments)
    session.flush()
    session.add_all(DeductionLabel(**asdict(label)) for label in deduction_set.labels)
    session.add_all(
        DocumentFacts(deduction_id=d.id, **facts.model_dump())
        for d, facts in zip(deduction_set.deductions, deduction_set.facts, strict=True)
    )
    session.flush()
