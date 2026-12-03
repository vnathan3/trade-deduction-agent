"""Phase 2 checks: the extract schema, messify, extraction with retries, and scoring.

Every LLM call goes to a scripted fake, so these tests are free and deterministic.
"""

import json
from collections.abc import Callable, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy.orm import Session

from deductions.enums import ReasonCode
from deductions.evals.extraction import render_report, score
from deductions.extraction.cli import (
    extraction_key,
    load_truth,
    run_extractions,
    save_extractions,
)
from deductions.extraction.extract import extract_document
from deductions.extraction.schema import CLAIM_EXTRACT_SCHEMA, FIELDS, ClaimExtract
from deductions.generator.cli import main as generate_main
from deductions.generator.deductions import DeductionSet, generate_deductions
from deductions.generator.messify import (
    apply_documents,
    check_document,
    document_key,
    document_style,
    messify_all,
    messify_one,
    pending,
)
from deductions.generator.persist import save_deductions, save_world
from deductions.generator.products import bundled_catalog
from deductions.generator.world import World, generate_world
from deductions.llm import (
    CallLog,
    LLMError,
    LLMResult,
    Message,
    ResponseCache,
    Usage,
    cost_usd,
)

SEED = 42
N = 120


class FakeLLM:
    """Replies with `reply(messages)`; records every request."""

    def __init__(self, reply: Callable[[Sequence[Message]], str], model: str = "fake") -> None:
        self.model = model
        self.reply = reply
        self.requests: list[list[Message]] = []

    def complete(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        max_tokens: int,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResult:
        self.requests.append(list(messages))
        return LLMResult(self.reply(messages), self.model, Usage(1000, 200), latency_ms=5)


@pytest.fixture(scope="module")
def world() -> World:
    return generate_world(bundled_catalog(), seed=SEED)


@pytest.fixture(scope="module")
def dataset(world: World) -> DeductionSet:
    return generate_deductions(world, N, seed=SEED)


def _facts_json(facts: ClaimExtract) -> str:
    return json.dumps(facts.model_dump(mode="json"))


# --- schema -----------------------------------------------------------------------------


def test_json_schema_covers_every_field() -> None:
    assert set(CLAIM_EXTRACT_SCHEMA["properties"]) == set(FIELDS)
    assert CLAIM_EXTRACT_SCHEMA["required"] == list(FIELDS)
    assert CLAIM_EXTRACT_SCHEMA["additionalProperties"] is False


def test_extract_normalizes_what_documents_vary() -> None:
    extract = ClaimExtract.model_validate(
        {
            "retailer_name": "  Pinecrest   Markets ",
            "invoice_number": "Inv #157",
            "deduction_amount": "119.47",
            "deduction_date": "2025-01-22",
            "reason_code": "damaged_goods",
            "reference_invoice_number": "000099",
            "product_upc": "871459001982",
            "units": 13,
            "unit_rate": "9.19",
        }
    )
    assert extract.retailer_name == "Pinecrest Markets"
    assert extract.invoice_number == "INV-000157"
    assert extract.reference_invoice_number == "INV-000099"
    assert extract.product_upc == "0871459001982"
    assert extract.deduction_amount == Decimal("119.47")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("product_upc", "0871459001983"),  # wrong check digit
        ("deduction_amount", "119.475"),  # fraction of a cent
        ("deduction_amount", "-5.00"),
        ("invoice_number", "PO 4471-B"),
        ("discount_pct", "150"),
        ("period_start", "2025-03-01"),  # period_end missing
    ],
)
def test_extract_rejects_bad_values(field: str, value: str) -> None:
    good = {
        "retailer_name": "Pinecrest Markets",
        "invoice_number": "INV-000157",
        "deduction_amount": "119.47",
        "deduction_date": "2025-01-22",
        "reason_code": "damaged_goods",
    }
    with pytest.raises(ValidationError):
        ClaimExtract.model_validate(good | {field: value})


def test_facts_match_the_deductions(dataset: DeductionSet) -> None:
    assert len(dataset.facts) == len(dataset.deductions)
    for d, facts in zip(dataset.deductions, dataset.facts, strict=True):
        assert facts.deduction_amount == d.claimed_amount
        assert facts.deduction_date == d.claim_date
        assert facts.reason_code is d.reason_code
        assert facts.invoice_number == f"INV-{d.invoice_id:06d}"
        assert (facts.product_upc is None) == (d.product_id is None)


def test_document_facts_are_saved(world: World, dataset: DeductionSet, session: Session) -> None:
    save_world(session, world)
    save_deductions(session, dataset)
    truth = load_truth(session, [d.id for d in dataset.deductions])
    assert [truth[d.id] for d in dataset.deductions] == dataset.facts


# --- messify ----------------------------------------------------------------------------


def test_every_template_passes_the_fact_check(dataset: DeductionSet) -> None:
    for d, facts in zip(dataset.deductions, dataset.facts, strict=True):
        assert check_document(d.raw_document, facts) == [], d.raw_document


def test_fact_check_catches_lost_facts_and_leaks(dataset: DeductionSet) -> None:
    d, facts = dataset.deductions[0], dataset.facts[0]
    amount = f"{facts.deduction_amount:,.2f}"
    dropped = d.raw_document.replace(amount, "see attached")
    assert any("deduction amount" in p for p in check_document(dropped, facts))
    leaked = d.raw_document + "\nNote: this is a valid claim."
    assert any("valid" in p for p in check_document(leaked, facts))
    reformatted = d.raw_document.replace(
        facts.deduction_date.isoformat(), facts.deduction_date.strftime("%b %d, %Y")
    )
    assert check_document(reformatted, facts) == []


def test_messify_retries_until_the_facts_survive(dataset: DeductionSet) -> None:
    d, facts = dataset.deductions[0], dataset.facts[0]
    replies = iter(["Hi, we took a deduction. Thanks!", f"Hi team,\n{d.raw_document}\nThanks"])
    llm = FakeLLM(lambda _: next(replies))
    log = CallLog(None)
    doc = messify_one(llm, d.id, d.raw_document, facts, "terse note", log)
    assert doc.ok and doc.attempts == 2
    assert log.calls == 2 and log.cost == 2 * cost_usd("fake", Usage(1000, 200))
    retry = llm.requests[1][-1]["content"]
    assert "deduction amount" in retry and "invoice number" in retry


def test_messify_gives_up_and_keeps_the_template(dataset: DeductionSet) -> None:
    d, facts = dataset.deductions[0], dataset.facts[0]
    doc = messify_one(FakeLLM(lambda _: "nothing useful"), d.id, d.raw_document, facts, "x")
    assert not doc.ok and doc.attempts == 3


def test_messify_sees_only_the_template(dataset: DeductionSet) -> None:
    d, facts = dataset.deductions[0], dataset.facts[0]
    llm = FakeLLM(lambda _: d.raw_document)
    messify_one(llm, d.id, d.raw_document, facts, "style")
    assert llm.requests == [
        [{"role": "user", "content": f"Style: style\n\nRecord:\n{d.raw_document}"}]
    ]


def _messy(template: str) -> str:
    return "FWD: remittance\n" + template.replace("Remittance advice from ", "From: ")


def test_cached_documents_replace_templates(dataset: DeductionSet, tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "docs.jsonl")
    assert len(pending(dataset, SEED, cache)) == N
    llm = FakeLLM(lambda m: _messy(m[0]["content"].split("Record:\n", 1)[1]))
    docs = messify_all(llm, dataset, SEED, cache, range(10), workers=4)
    assert [doc.deduction_id for doc in docs] == list(range(1, 11))
    assert len(pending(dataset, SEED, cache)) == N - 10

    reloaded = ResponseCache(tmp_path / "docs.jsonl")
    applied, swapped = apply_documents(dataset, SEED, reloaded)
    assert swapped == 10
    assert applied.deductions[0].raw_document == _messy(dataset.deductions[0].raw_document)
    assert applied.deductions[10] == dataset.deductions[10]
    assert applied.labels == dataset.labels and applied.facts == dataset.facts


def test_messify_stops_at_the_cost_cap(dataset: DeductionSet, tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "docs.jsonl")
    llm = FakeLLM(lambda m: m[0]["content"].split("Record:\n", 1)[1])
    docs = messify_all(llm, dataset, SEED, cache, range(N), workers=1, max_cost=Decimal("0.03"))
    assert 0 < len(docs) < N


def test_generate_uses_the_document_cache(dataset: DeductionSet, tmp_path: Path) -> None:
    d = dataset.deductions[0]
    cache = ResponseCache(tmp_path / "docs.jsonl")
    key = document_key(d.raw_document, document_style(SEED, d.id))
    cache.put({"key": key, "ok": True, "text": "MESSY DOC"})
    url = f"sqlite:///{tmp_path / 'g.db'}"
    report = tmp_path / "r.md"
    args = ["--seed", str(SEED), "--n-deductions", str(N), "--database-url", url]
    generate_main([*args, "--report", str(report), "--documents", str(cache.path)])
    assert "Documents: 1 of 120 are messy" in report.read_text()


# --- extraction ---------------------------------------------------------------------------


def test_extract_parses_a_good_reply(dataset: DeductionSet) -> None:
    facts = dataset.facts[0]
    llm = FakeLLM(lambda _: _facts_json(facts))
    outcome = extract_document(llm, "some document")
    assert outcome.extract == facts and outcome.attempts == 1 and outcome.error is None
    assert llm.requests == [[{"role": "user", "content": "Document:\nsome document"}]]


def test_extract_retries_with_the_validation_error(dataset: DeductionSet) -> None:
    facts = next(f for f in dataset.facts if f.product_upc)
    bad = facts.model_dump(mode="json") | {"product_upc": "0000000000001"}
    replies = iter([json.dumps(bad), _facts_json(facts)])
    llm = FakeLLM(lambda _: next(replies))
    outcome = extract_document(llm, "doc")
    assert outcome.extract == facts and outcome.attempts == 2
    assert "product_upc" in llm.requests[1][-1]["content"]
    assert outcome.cost_usd == 2 * cost_usd("fake", Usage(1000, 200))


def test_extract_gives_up_after_max_attempts() -> None:
    outcome = extract_document(FakeLLM(lambda _: "not json"), "doc")
    assert outcome.extract is None and outcome.attempts == 3
    assert outcome.error is not None and "not JSON" in outcome.error


def test_extract_reports_a_refusal() -> None:
    def refuse(_: Sequence[Message]) -> str:
        raise LLMError("model refused")

    outcome = extract_document(FakeLLM(refuse), "doc")
    assert outcome.extract is None and outcome.error == "model refused"


def test_extraction_pipeline_scores_against_truth(
    world: World, dataset: DeductionSet, session: Session, tmp_path: Path
) -> None:
    save_world(session, world)
    save_deductions(session, dataset)
    by_doc = {d.raw_document: f for d, f in zip(dataset.deductions, dataset.facts, strict=True)}
    misread = {dataset.deductions[0].raw_document, dataset.deductions[1].raw_document}

    def reply(messages: Sequence[Message]) -> str:
        document = messages[0]["content"].removeprefix("Document:\n")
        facts = by_doc[document]
        if document in misread:  # pretend the model misread these two amounts
            facts = facts.model_copy(update={"deduction_amount": facts.deduction_amount + 1})
        return _facts_json(facts)

    documents = [(d.id, d.raw_document) for d in dataset.deductions]
    cache = ResponseCache(tmp_path / "x.jsonl")
    llm = FakeLLM(reply)
    assert run_extractions(llm, documents, cache, workers=4) == N
    assert run_extractions(llm, documents, cache) == 0  # all cached now
    assert extraction_key("fake", documents[0][1]) in cache

    records = save_extractions(session, "fake", documents, cache)
    truth = load_truth(session, [i for i, _ in documents])
    pairs = [
        (r["deduction_id"], truth[r["deduction_id"]], ClaimExtract(**r["extract"])) for r in records
    ]
    result = score(pairs)
    assert result.n == N and result.failed == 0
    assert result.correct["retailer_name"] == N
    assert [(m.deduction_id, m.field) for m in result.misses] == [
        (1, "deduction_amount"),
        (2, "deduction_amount"),
    ]
    assert result.fully_correct == N - 2
    report = render_report(result, "fake", Decimal("1.20"), 6000, N, 0)
    assert f"{N - 2}/{N}" in report and "| deduction_amount |" in report


def test_scoring_counts_failures_and_nulls(dataset: DeductionSet) -> None:
    facts = next(f for f in dataset.facts if f.discount_pct is not None)
    got = facts.model_copy(update={"retailer_name": "PINECREST-MARKETS", "units": 5})
    result = score([(1, facts, got), (2, facts, None)])
    assert result.failed == 1 and result.fully_correct == 0
    assert result.correct["discount_pct"] == 1
    assert result.stated["units"] == 0 and result.correct["units"] == 0
    assert result.correct["reason_code"] == 1
    assert facts.reason_code is ReasonCode.EARLY_PAY_DISCOUNT
    assert result.stated["period_start"] == 0


def test_cost_math() -> None:
    usage = Usage(input_tokens=1_000_000, output_tokens=100_000, cache_read_tokens=1_000_000)
    assert cost_usd("claude-opus-5-5", usage) == Decimal("6.200000")
    assert cost_usd("claude-haiku-5-5", Usage(output_tokens=1_000_000)) == Decimal("0.500000")
