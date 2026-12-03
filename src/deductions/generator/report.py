"""A short markdown summary of a generated dataset: what's in it and how it's labeled."""

from collections import Counter
from decimal import Decimal

from deductions.enums import DeductionStatus, ErrorType, ReasonCode
from deductions.generator.deductions import DeductionSet
from deductions.generator.world import World


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(row) + " |" for row in rows]
    return out


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "0.0%"


def summarize(
    world: World, deduction_set: DeductionSet, seed: int, messy_documents: int = 0
) -> str:
    labels = deduction_set.labels
    n = len(labels)
    reasons = {d.id: d.reason_code for d in deduction_set.deductions}
    claimed = {d.id: d.claimed_amount for d in deduction_set.deductions}
    status_counts = Counter(label.true_status for label in labels)
    error_counts = Counter(label.error_type for label in labels)
    total_claimed = sum(claimed.values(), Decimal(0))
    total_owed = sum((label.true_amount for label in labels), Decimal(0))

    lines = [
        "# Generated dataset summary",
        "",
        f"Seed `{seed}`. Regenerate with `uv run generate --seed {seed} --n-deductions {n}`.",
        "",
        "## World",
        "",
        *_table(
            ["Table", "Rows"],
            [
                ["customers", str(len(world.customers))],
                ["products", str(len(world.products))],
                ["promotions", str(len(world.promotions))],
                ["invoices", str(len(world.invoices))],
                ["invoice_lines", str(len(world.invoice_lines))],
                ["deliveries", str(len(world.deliveries))],
                ["payments", str(len(deduction_set.payments))],
                ["sales", str(len(world.sales))],
                ["deductions", str(n)],
            ],
        ),
        "",
        f"Documents: {messy_documents} of {n} are messy LLM-written text "
        "(`uv run messify`); the rest are plain templates.",
        "",
        "## Deductions by status",
        "",
        *_table(
            ["Status", "Count", "Share"],
            [[s.value, str(status_counts[s]), _pct(status_counts[s], n)] for s in DeductionStatus],
        ),
        "",
        f"Claimed ${total_claimed:,.2f} in total, of which ${total_owed:,.2f} is owed "
        f"({_pct(int(total_owed * 100), int(total_claimed * 100))}).",
        "",
        "## Deductions by error type",
        "",
        *_table(
            ["Error type", "Count", "Share"],
            [[e.value, str(error_counts[e]), _pct(error_counts[e], n)] for e in ErrorType],
        ),
        "",
        "## Status by reason code",
        "",
        *_table(
            ["Reason code", *[s.value for s in DeductionStatus], "Total"],
            [
                [
                    reason.value,
                    *[
                        str(
                            sum(
                                1
                                for lb in labels
                                if reasons[lb.deduction_id] is reason and lb.true_status is s
                            )
                        )
                        for s in DeductionStatus
                    ],
                    str(sum(1 for lb in labels if reasons[lb.deduction_id] is reason)),
                ]
                for reason in ReasonCode
            ],
        ),
        "",
    ]
    return "\n".join(lines)
