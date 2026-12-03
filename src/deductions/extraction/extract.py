"""Phase 2, step 2: read a messy remittance document back into a `ClaimExtract`.

Claude answers in JSON constrained to `CLAIM_EXTRACT_SCHEMA` (structured outputs), and
the reply is validated with pydantic. If validation fails (a bad UPC check digit, a
period that ends before it starts, an amount with fractions of a cent), the errors go
back to Claude for another try. Only the document text is sent: no ids, no labels.
"""

import json
from dataclasses import dataclass, field
from decimal import Decimal

from pydantic import ValidationError

from deductions.enums import ReasonCode
from deductions.extraction.schema import CLAIM_EXTRACT_SCHEMA, ClaimExtract
from deductions.llm import CallLog, LLMClient, LLMError, Message, Usage

PROMPT_VERSION = "extract-v1"
MAX_ATTEMPTS = 3

REASON_GUIDE = {
    ReasonCode.OFF_INVOICE: "off-invoice allowance: a per-unit discount on units shipped "
    "(OI, bill-back on the invoice)",
    ReasonCode.SCAN_DOWN: "scan-down allowance: per unit sold at the register (scan, "
    "scan-back, TPR)",
    ReasonCode.FEATURE_DISPLAY: "feature/display allowance: per unit sold during an ad or "
    "display (ad fee, feature, display, MCB for an ad)",
    ReasonCode.LUMP_SUM: "lump-sum allowance: a flat fee (slotting, placement, new-item fee)",
    ReasonCode.DAMAGED_GOODS: "damaged goods: units arrived damaged or unsaleable",
    ReasonCode.SHORTAGE: "shortage: fewer units received than invoiced (short shipped)",
    ReasonCode.PRICING_DISCREPANCY: "pricing discrepancy: billed above the agreed price; "
    "the per-unit rate is the overcharge per unit",
    ReasonCode.EARLY_PAY_DISCOUNT: "early payment discount: a percent of the invoice taken "
    "for paying early (e.g. 2% 10 net 30)",
}

SYSTEM_PROMPT = f"""\
You read remittance documents that grocery retailers send to a consumer-goods supplier \
when they short-pay an invoice, and you extract the deduction they describe.

Return JSON with these fields:
- retailer_name: the retailer taking the deduction, as named in the document.
- invoice_number: the invoice being short-paid, written INV- plus six digits \
(Inv 157 -> INV-000157).
- deduction_amount: the amount deducted, e.g. "1234.50".
- deduction_date: the date of the deduction or remittance, YYYY-MM-DD.
- reason_code: one of
{chr(10).join(f"  - {code.value}: {text}" for code, text in REASON_GUIDE.items())}
- reference_invoice_number: a second invoice the claim says it is about, if the document \
names one besides the invoice being short-paid; else null.
- product_upc: the product's UPC/EAN digits if given; else null.
- period_start, period_end: the period the claim covers, if given; else null.
- units: the unit count the amount is based on, if given; else null.
- unit_rate: the dollars per unit the amount is based on, if given; else null.
- discount_pct: the discount percentage, for an early payment discount; else null.

Copy values exactly as the document states them, even if they look wrong or do not add \
up: you are extracting, not checking. Ignore greetings, signatures, and unrelated \
reference numbers. Use null for anything the document does not state."""


@dataclass
class ExtractionOutcome:
    extract: ClaimExtract | None
    attempts: int
    model: str
    usage: Usage = field(default_factory=Usage)
    cost_usd: Decimal = Decimal(0)
    latency_ms: int = 0
    error: str | None = None


def _validation_message(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(p) for p in err['loc']) or 'record'}: {err['msg']}" for err in exc.errors()
    )


def extract_document(
    llm: LLMClient,
    document: str,
    ref: object = None,
    call_log: CallLog | None = None,
    max_attempts: int = MAX_ATTEMPTS,
) -> ExtractionOutcome:
    messages: list[Message] = [{"role": "user", "content": f"Document:\n{document}"}]
    outcome = ExtractionOutcome(extract=None, attempts=0, model=llm.model)
    for attempt in range(1, max_attempts + 1):
        outcome.attempts = attempt
        try:
            result = llm.complete(
                system=SYSTEM_PROMPT,
                messages=messages,
                max_tokens=4000,
                json_schema=CLAIM_EXTRACT_SCHEMA,
            )
        except LLMError as exc:
            outcome.error = str(exc)
            return outcome
        outcome.model = result.model
        outcome.usage += result.usage
        outcome.cost_usd += result.cost_usd
        outcome.latency_ms += result.latency_ms
        try:
            outcome.extract = ClaimExtract.model_validate(json.loads(result.text))
            outcome.error = None
        except json.JSONDecodeError as exc:
            outcome.error = f"reply was not JSON: {exc}"
        except ValidationError as exc:
            outcome.error = _validation_message(exc)
        if call_log:
            call_log.record("extract", ref, attempt, result, outcome.error)
        if outcome.extract is not None:
            return outcome
        messages += [
            {"role": "assistant", "content": result.text},
            {
                "role": "user",
                "content": f"That failed validation: {outcome.error}. Re-read the document "
                "and return the corrected JSON.",
            },
        ]
    return outcome
