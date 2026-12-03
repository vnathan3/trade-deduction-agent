"""Phase 2, step 1: rewrite each templated remittance note as a messy, realistic document.

Claude sees only the clean template (never the label) and a style to write in. A
deterministic check then confirms every fact survived (amounts, numbers, dates) and that
nothing hints at the answer; failures are sent back for a fix. Results are cached in a
JSONL file keyed by the template text, so `uv run generate` can rebuild the database with
the messy documents without calling the API again.
"""

import argparse
import logging
import re
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from pathlib import Path

from deductions.extraction.schema import ClaimExtract
from deductions.generator.deductions import DeductionSet
from deductions.generator.world import stage_rng
from deductions.llm import (
    DEFAULT_MODEL,
    AnthropicLLM,
    Budget,
    CallLog,
    LLMClient,
    LLMError,
    Message,
    ResponseCache,
    cache_key,
)

log = logging.getLogger("deductions.messify")

PROMPT_VERSION = "messify-v1"
DEFAULT_CACHE = Path("datasets/messy_documents.jsonl")
DEFAULT_CALL_LOG = Path("data/llm_calls.jsonl")
MAX_ATTEMPTS = 3

STYLES = (
    "a short email from an accounts-payable clerk, with a greeting and signature",
    "a retailer vendor-portal export: labeled fields, some in caps, some blank",
    "EDI-style flat text with segment codes and abbreviations",
    "OCR text from a scanned fax, with odd line breaks and spacing (numbers intact)",
    "a formal remittance letter on company letterhead",
    "spreadsheet rows pasted into an email, with column headers",
    "a forwarded email thread where the deduction details are in the latest message",
    "a terse one-paragraph note with no labels at all",
)

SYSTEM_PROMPT = """\
You turn clean deduction records into realistic remittance documents, the kind a \
consumer-goods company's deductions team receives from grocery retailers. You are \
building test data for a system that reads these documents.

Rewrite the record in the requested style. Make it look like a real document: \
retailer-specific wording, abbreviations, filler, reference numbers that don't matter, \
inconsistent formatting. Rules:
- Keep every fact from the record and do not add new facts that change the claim.
- Copy numbers exactly: dollar amounts to the cent, unit counts, per-unit rates, \
percentages, UPC digits. You may add or drop "$", thousands separators, and leading \
zeros of invoice numbers (INV-000157 can become Inv 157 or invoice #000157).
- Write dates in one of these forms: 2025-01-22, 01/22/2025, 1/22/2025, 1/22/25, \
Jan 22, 2025, January 22, 2025, 22-Jan-2025, 22 Jan 2025.
- Say what the deduction is for in the retailer's own words (e.g. "MCB", "scan \
allowance", "short shipped", "damaged in transit", "2% 10 net 30"), but it must stay \
clear which kind of deduction it is.
- If there is a "Re: invoice" line, keep that second invoice number and make clear it \
is the invoice the claim is about.
- Never judge the claim or hint whether it is correct. Do not use the words valid, \
invalid, partial, duplicate, overclaim, or unsupported.
- Output only the document text. No commentary, no markdown fences."""

_BANNED = re.compile(r"\b(?:in)?valid\b|partial|duplicat|overclaim|unsupported", re.I)

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%m/%d/%Y",
    "{m}/{d}/%Y",
    "%m/%d/%y",
    "{m}/{d}/%y",
    "%b %d, %Y",
    "%b {d}, %Y",
    "%B %d, %Y",
    "%B {d}, %Y",
    "%d-%b-%Y",
    "%d %b %Y",
    "{d} %b %Y",
    "{d}-%b-%Y",
    "%Y%m%d",
)


def date_spellings(d: date) -> set[str]:
    return {
        d.strftime(fmt.replace("{m}", str(d.month)).replace("{d}", str(d.day))).casefold()
        for fmt in _DATE_FORMATS
    }


def _money_spellings(amount: Decimal) -> set[str]:
    return {f"{amount:,.2f}", f"{amount:.2f}"}


def _number_present(text: str, digits: str) -> bool:
    """`digits` appears as a whole number, allowing leading zeros and separators."""
    return re.search(rf"(?<![\d.]){'0*'}{re.escape(digits)}(?![\d])", text) is not None


def check_document(text: str, facts: ClaimExtract) -> list[str]:
    """Problems that would make the messy document disagree with its facts."""
    problems: list[str] = []
    flat = " ".join(text.split())
    folded = flat.casefold()
    no_commas = flat.replace(",", "")

    if not text.strip():
        return ["the document is empty"]
    if match := _BANNED.search(text):
        problems.append(f"remove the word {match.group(0)!r}; do not judge the claim")
    if "```" in text:
        problems.append("output only the document, without markdown fences")

    def need(ok: bool, what: str) -> None:
        if not ok:
            problems.append(f"the document must state {what}")

    need(
        any(
            s in flat or s.replace(",", "") in no_commas
            for s in _money_spellings(facts.deduction_amount)
        ),
        f"the deduction amount {facts.deduction_amount:,.2f} exactly",
    )
    need(
        _number_present(flat, str(int(facts.invoice_number[4:]))),
        f"the invoice number {facts.invoice_number}",
    )
    need(
        any(s in folded for s in date_spellings(facts.deduction_date)),
        f"the date {facts.deduction_date.isoformat()} in one of the allowed date forms",
    )
    if facts.reference_invoice_number:
        need(
            _number_present(flat, str(int(facts.reference_invoice_number[4:]))),
            f"the referenced invoice {facts.reference_invoice_number}",
        )
    if facts.product_upc:
        upc = facts.product_upc.lstrip("0")
        need(_number_present(re.sub(r"[\s-]", "", flat), upc), f"the UPC {facts.product_upc}")
    if facts.period_start and facts.period_end:
        for d, which in ((facts.period_start, "start"), (facts.period_end, "end")):
            need(any(s in folded for s in date_spellings(d)), f"the period {which} {d.isoformat()}")
    if facts.units is not None:
        need(
            _number_present(no_commas, str(facts.units)),
            f"the unit count {facts.units:,}",
        )
    if facts.unit_rate is not None:
        need(
            any(s in flat for s in _money_spellings(facts.unit_rate)),
            f"the per-unit rate {facts.unit_rate:,.2f}",
        )
    if facts.discount_pct is not None:
        pct = facts.discount_pct.normalize()
        need(
            any(
                s in flat
                for s in {f"{pct}", f"{facts.discount_pct:.2f}", f"{facts.discount_pct:.1f}"}
            ),
            f"the discount percentage {facts.discount_pct}%",
        )
    return problems


def document_style(seed: int, deduction_id: int) -> str:
    return stage_rng(seed, f"style:{deduction_id}").choice(STYLES)


def document_key(template: str, style: str) -> str:
    return cache_key(PROMPT_VERSION, style, template)


def user_prompt(template: str, style: str) -> str:
    return f"Style: {style}\n\nRecord:\n{template}"


@dataclass(frozen=True)
class MessyDocument:
    key: str
    deduction_id: int
    style: str
    text: str
    ok: bool
    attempts: int
    problems: tuple[str, ...]
    model: str
    cost_usd: Decimal


def messify_one(
    llm: LLMClient,
    deduction_id: int,
    template: str,
    facts: ClaimExtract,
    style: str,
    call_log: CallLog | None = None,
    max_attempts: int = MAX_ATTEMPTS,
) -> MessyDocument:
    messages: list[Message] = [{"role": "user", "content": user_prompt(template, style)}]
    text, problems, cost, attempt = "", ["no reply"], Decimal(0), 0
    model = llm.model
    for attempt in range(1, max_attempts + 1):
        try:
            result = llm.complete(system=SYSTEM_PROMPT, messages=messages, max_tokens=4000)
        except LLMError as exc:
            problems = [str(exc)]
            break
        text, model = result.text.strip(), result.model
        cost += result.cost_usd
        problems = check_document(text, facts)
        if call_log:
            call_log.record("messify", deduction_id, attempt, result, "; ".join(problems) or None)
        if not problems:
            break
        messages += [
            {"role": "assistant", "content": text},
            {
                "role": "user",
                "content": "Please fix the document and return all of it again:\n- "
                + "\n- ".join(problems),
            },
        ]
    return MessyDocument(
        key=document_key(template, style),
        deduction_id=deduction_id,
        style=style,
        text=text,
        ok=not problems,
        attempts=attempt,
        problems=tuple(problems),
        model=model,
        cost_usd=cost,
    )


def pending(deduction_set: DeductionSet, seed: int, cache: ResponseCache) -> list[int]:
    """Indexes of deductions whose template has no good messy document cached yet."""
    out = []
    for i, d in enumerate(deduction_set.deductions):
        record = cache.get(document_key(d.raw_document, document_style(seed, d.id)))
        if record is None or not record.get("ok"):
            out.append(i)
    return out


def apply_documents(
    deduction_set: DeductionSet, seed: int, cache: ResponseCache
) -> tuple[DeductionSet, int]:
    """Swap each template for its cached messy document, where one exists."""
    deductions, swapped = [], 0
    for d in deduction_set.deductions:
        record = cache.get(document_key(d.raw_document, document_style(seed, d.id)))
        if record is not None and record.get("ok"):
            d = replace(d, raw_document=record["text"])
            swapped += 1
        deductions.append(d)
    return replace(deduction_set, deductions=deductions), swapped


def messify_all(
    llm: LLMClient,
    deduction_set: DeductionSet,
    seed: int,
    cache: ResponseCache,
    indexes: Iterable[int],
    call_log: CallLog | None = None,
    workers: int = 8,
    max_cost: Decimal | None = None,
) -> list[MessyDocument]:
    """Messify the given deductions in parallel, caching each result as it lands.
    Stops starting new work once `max_cost` dollars have been spent."""
    budget = Budget(max_cost)
    done: list[MessyDocument] = []

    def run(i: int) -> MessyDocument | None:
        if budget.exhausted():
            return None
        d = deduction_set.deductions[i]
        doc = messify_one(
            llm, d.id, d.raw_document, deduction_set.facts[i], document_style(seed, d.id), call_log
        )
        budget.charge(doc.cost_usd)
        return doc

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run, i) for i in indexes]
        for future in as_completed(futures):
            doc = future.result()
            if doc is None:
                continue
            done.append(doc)
            cache.put(
                {
                    "key": doc.key,
                    "prompt_version": PROMPT_VERSION,
                    "deduction_id": doc.deduction_id,
                    "style": doc.style,
                    "model": doc.model,
                    "attempts": doc.attempts,
                    "ok": doc.ok,
                    "problems": list(doc.problems),
                    "text": doc.text,
                }
            )
            if len(done) % 25 == 0:
                log.warning("messified %d documents, $%s so far", len(done), budget.spent)
    return sorted(done, key=lambda doc: doc.deduction_id)


# Rough per-document cost, for the confirmation prompt: ~900 input and ~700 output
# tokens (document plus some thinking), with ~15% of documents needing a second try.
EST_TOKENS = (900, 700)


def estimate_cost(model: str, n: int) -> Decimal:
    from deductions.llm import Usage, cost_usd

    per_doc = cost_usd(model, Usage(*EST_TOKENS))
    return (per_doc * n * Decimal("1.15")).quantize(Decimal("0.01"))


def main(argv: list[str] | None = None) -> None:
    from deductions.generator import cli as generate_cli
    from deductions.generator.deductions import generate_deductions
    from deductions.generator.products import load_catalog
    from deductions.generator.world import generate_world

    parser = argparse.ArgumentParser(
        prog="messify", description="Rewrite templated deduction documents as messy text."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-deductions", type=int, default=500)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--effort", default="low")
    parser.add_argument("--limit", type=int, default=None, help="messify at most this many")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--max-cost", type=Decimal, default=Decimal(20), help="stop after this many dollars"
    )
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    world = generate_world(load_catalog(), seed=args.seed)
    deduction_set = generate_deductions(world, args.n_deductions, seed=args.seed)
    cache = ResponseCache(args.cache)
    todo = pending(deduction_set, args.seed, cache)[: args.limit]
    print(f"{len(todo)} of {len(deduction_set.deductions)} documents need messifying.")
    if todo:
        estimate = estimate_cost(args.model, len(todo))
        print(
            f"Model {args.model}, effort {args.effort}: about ${estimate} (cap ${args.max_cost})."
        )
        if not args.yes and input("Proceed? [y/N] ").strip().lower() != "y":
            return
        call_log = CallLog(DEFAULT_CALL_LOG)
        docs = messify_all(
            AnthropicLLM(args.model, args.effort),
            deduction_set,
            args.seed,
            cache,
            todo,
            call_log,
            args.workers,
            args.max_cost,
        )
        failed = [d for d in docs if not d.ok]
        print(
            f"Messified {len(docs)} documents in {call_log.calls} calls for ${call_log.cost}; "
            f"{len(failed)} still failing checks (they keep the template)."
        )
        for doc in failed[:10]:
            print(f"  deduction {doc.deduction_id}: {'; '.join(doc.problems)}")
    print("Rebuilding the database with the messy documents...")
    generate_cli.main(["--seed", str(args.seed), "--n-deductions", str(args.n_deductions)])


if __name__ == "__main__":
    main()
