"""Score extracted fields against the facts each document was written from."""

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal

from deductions.extraction.schema import FIELDS, ClaimExtract


def _name_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.casefold())


def field_matches(name: str, truth: ClaimExtract, got: ClaimExtract) -> bool:
    expected, actual = getattr(truth, name), getattr(got, name)
    if name == "retailer_name":
        return _name_key(expected) == _name_key(actual)
    return bool(expected == actual)


@dataclass(frozen=True)
class Miss:
    deduction_id: int
    field: str
    expected: object
    got: object


@dataclass
class ExtractionScore:
    n: int = 0
    failed: int = 0  # no valid extract at all
    fully_correct: int = 0
    correct: Counter[str] = field(default_factory=Counter)
    stated: Counter[str] = field(default_factory=Counter)  # truth is not null
    stated_correct: Counter[str] = field(default_factory=Counter)
    misses: list[Miss] = field(default_factory=list)

    def accuracy(self, name: str) -> float:
        return self.correct[name] / self.n if self.n else 0.0

    @property
    def field_accuracy(self) -> float:
        total = self.n * len(FIELDS)
        return sum(self.correct.values()) / total if total else 0.0


def score(pairs: Sequence[tuple[int, ClaimExtract, ClaimExtract | None]]) -> ExtractionScore:
    """`pairs` is (deduction id, truth, extract or None if extraction failed)."""
    result = ExtractionScore()
    for deduction_id, truth, got in pairs:
        result.n += 1
        if got is None:
            result.failed += 1
        all_right = got is not None
        for name in FIELDS:
            stated = getattr(truth, name) is not None
            result.stated[name] += stated
            ok = got is not None and field_matches(name, truth, got)
            result.correct[name] += ok
            result.stated_correct[name] += stated and ok
            if got is not None and not ok:
                all_right = False
                result.misses.append(
                    Miss(deduction_id, name, getattr(truth, name), getattr(got, name))
                )
        result.fully_correct += all_right
    return result


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "n/a"


def render_report(
    result: ExtractionScore,
    model: str,
    total_cost: Decimal,
    total_latency_ms: int,
    attempts: int,
    messy_documents: int,
) -> str:
    n = result.n
    lines = [
        "# Extraction eval",
        "",
        f"Model `{model}` on {n} deductions ({messy_documents} messy LLM-written documents, "
        f"{n - messy_documents} templates).",
        "",
        f"- Every field right: **{result.fully_correct}/{n} ({_pct(result.fully_correct, n)})**",
        f"- Field-level accuracy: **{100 * result.field_accuracy:.1f}%**",
        f"- No valid extract after retries: {result.failed}",
        f"- Calls per document: {attempts / n:.2f}" if n else "- Calls per document: n/a",
        f"- Cost: ${total_cost:.4f} total, ${total_cost / n:.5f} per document"
        if n
        else "- Cost: n/a",
        f"- Mean latency: {total_latency_ms / n / 1000:.1f}s per document"
        if n
        else "- Mean latency: n/a",
        "",
        "## By field",
        "",
        "Accuracy counts a null as right when the document states no such value. "
        "*When stated* is accuracy on just the documents that state it.",
        "",
        "| Field | Accuracy | When stated | Stated in |",
        "|---|---|---|---|",
    ]
    for name in FIELDS:
        lines.append(
            f"| {name} | {_pct(result.correct[name], n)} | "
            f"{_pct(result.stated_correct[name], result.stated[name])} | "
            f"{result.stated[name]} |"
        )
    if result.misses:
        lines += ["", "## Misses (first 25)", "", "| Deduction | Field | Expected | Got |"]
        lines.append("|---|---|---|---|")
        for miss in result.misses[:25]:
            lines.append(f"| {miss.deduction_id} | {miss.field} | {miss.expected} | {miss.got} |")
    lines.append("")
    return "\n".join(lines)
