"""`uv run extract`: extract every deduction's document, save the fields, and score them.

Reads only `deductions.raw_document` to extract. Ground truth (`document_facts`) is read
afterwards, by the scoring step alone. Replies are cached in a JSONL file keyed by model,
prompt version and document text, so re-running is free.
"""

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from deductions.db.models import ClaimExtraction, Deduction, DocumentFacts
from deductions.db.session import database_url, make_engine, make_session_factory
from deductions.evals.extraction import render_report, score
from deductions.extraction.extract import PROMPT_VERSION, ExtractionOutcome, extract_document
from deductions.extraction.schema import FIELDS, ClaimExtract
from deductions.llm import (
    DEFAULT_MODEL,
    AnthropicLLM,
    Budget,
    CallLog,
    LLMClient,
    ResponseCache,
    Usage,
    cache_key,
    cost_usd,
)

log = logging.getLogger("deductions.extract")

DEFAULT_CACHE = Path("datasets/extractions.jsonl")
DEFAULT_CALL_LOG = Path("data/llm_calls.jsonl")
DEFAULT_REPORT = Path("reports/extraction_eval.md")
EST_TOKENS = (1300, 500)  # per document: prompt + document in, JSON + some thinking out


def extraction_key(model: str, document: str) -> str:
    return cache_key(PROMPT_VERSION, model, document)


def _record(key: str, deduction_id: int, outcome: ExtractionOutcome) -> dict[str, Any]:
    return {
        "key": key,
        "prompt_version": PROMPT_VERSION,
        "deduction_id": deduction_id,
        "model": outcome.model,
        "extract": None if outcome.extract is None else outcome.extract.model_dump(mode="json"),
        "attempts": outcome.attempts,
        "error": outcome.error,
        "input_tokens": outcome.usage.input_tokens
        + outcome.usage.cache_read_tokens
        + outcome.usage.cache_write_tokens,
        "output_tokens": outcome.usage.output_tokens,
        "cost_usd": str(outcome.cost_usd),
        "latency_ms": outcome.latency_ms,
    }


def run_extractions(
    llm: LLMClient,
    documents: list[tuple[int, str]],
    cache: ResponseCache,
    call_log: CallLog | None = None,
    workers: int = 8,
    max_cost: Decimal | None = None,
) -> int:
    """Extract the documents not yet cached for this model. Returns how many ran."""
    todo = [(i, doc) for i, doc in documents if extraction_key(llm.model, doc) not in cache]
    budget = Budget(max_cost)
    ran = 0

    def work(deduction_id: int, document: str) -> tuple[int, str, ExtractionOutcome] | None:
        if budget.exhausted():
            return None
        outcome = extract_document(llm, document, deduction_id, call_log)
        budget.charge(outcome.cost_usd)
        return deduction_id, document, outcome

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, i, doc) for i, doc in todo]
        for future in as_completed(futures):
            done = future.result()
            if done is None:
                continue
            deduction_id, document, outcome = done
            ran += 1
            cache.put(_record(extraction_key(llm.model, document), deduction_id, outcome))
            if ran % 25 == 0:
                log.warning("extracted %d documents, $%s so far", ran, budget.spent)
    return ran


def save_extractions(
    session: Session, model: str, documents: list[tuple[int, str]], cache: ResponseCache
) -> list[dict[str, Any]]:
    """Replace `claim_extractions` with the cached results for these documents."""
    session.execute(delete(ClaimExtraction))
    records = []
    for deduction_id, document in documents:
        record = cache.get(extraction_key(model, document))
        if record is None:
            continue
        records.append(record | {"deduction_id": deduction_id})
        fields = record["extract"] or {}
        extract = ClaimExtract.model_validate(fields).model_dump() if fields else {}
        session.add(
            ClaimExtraction(
                deduction_id=deduction_id,
                model=record["model"],
                prompt_version=record["prompt_version"],
                attempts=record["attempts"],
                error=record["error"],
                input_tokens=record["input_tokens"],
                output_tokens=record["output_tokens"],
                cost_usd=Decimal(record["cost_usd"]),
                latency_ms=record["latency_ms"],
                **extract,
            )
        )
    session.flush()
    return records


def load_truth(session: Session, ids: list[int]) -> dict[int, ClaimExtract]:
    rows = session.scalars(select(DocumentFacts).where(DocumentFacts.deduction_id.in_(ids)))
    return {
        row.deduction_id: ClaimExtract.model_validate({f: getattr(row, f) for f in FIELDS})
        for row in rows
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="extract", description="Extract deduction documents into structured fields."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--effort", default="low")
    parser.add_argument("--limit", type=int, default=None, help="only the first N deductions")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-cost", type=Decimal, default=Decimal(20))
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    engine = make_engine(args.database_url or database_url())
    with make_session_factory(engine)() as session:
        rows = session.execute(
            select(Deduction.id, Deduction.raw_document).order_by(Deduction.id).limit(args.limit)
        ).all()
        documents = [(i, doc or "") for i, doc in rows]
        if not documents:
            raise SystemExit("No deductions in the database. Run `uv run generate` first.")
        cache = ResponseCache(args.cache)
        missing = sum(extraction_key(args.model, doc) not in cache for _, doc in documents)
        print(f"{missing} of {len(documents)} documents need extracting with {args.model}.")
        if missing:
            per_doc = cost_usd(args.model, Usage(*EST_TOKENS))
            estimate = (per_doc * missing * Decimal("1.1")).quantize(Decimal("0.01"))
            print(f"Effort {args.effort}: about ${estimate} (cap ${args.max_cost}).")
            if not args.yes and input("Proceed? [y/N] ").strip().lower() != "y":
                return
            call_log = CallLog(DEFAULT_CALL_LOG)
            run_extractions(
                AnthropicLLM(args.model, args.effort),
                documents,
                cache,
                call_log,
                args.workers,
                args.max_cost,
            )
            print(f"Made {call_log.calls} calls for ${call_log.cost}.")

        records = save_extractions(session, args.model, documents, cache)
        session.commit()
        by_id = {r["deduction_id"]: r for r in records}
        truth = load_truth(session, list(by_id))
        result = score(
            [
                (
                    i,
                    truth[i],
                    None if by_id[i]["extract"] is None else ClaimExtract(**by_id[i]["extract"]),
                )
                for i in sorted(by_id)
            ]
        )
        messy = sum(
            1
            for i, doc in documents
            if i in by_id and not doc.startswith("Remittance advice from ")
        )
        report = render_report(
            result,
            args.model,
            sum((Decimal(r["cost_usd"]) for r in records), Decimal(0)),
            sum(r["latency_ms"] for r in records),
            sum(r["attempts"] for r in records),
            messy,
        )
    engine.dispose()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    print(report)
    print(f"Report: {args.report}")


if __name__ == "__main__":
    main()
