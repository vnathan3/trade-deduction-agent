"""`ClaimExtract`: the structured facts a remittance document states about one deduction.

The generator builds one from each claim (the ground truth for extraction), and the
extractor asks Claude to fill one in from the messy text. The validators are the same
for both, so a document that round-trips cleanly compares equal field by field.
"""

import re
from datetime import date
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from deductions.enums import ReasonCode
from deductions.generator.products import is_valid_upc

_INVOICE = re.compile(r"(?i)\s*(?:inv(?:oice)?)?[\s#:.\-]*0*(\d{1,6})\s*")


def normalize_invoice_number(value: str) -> str:
    """'INV-000157', 'inv 157', '#157' and '157' all mean INV-000157."""
    match = _INVOICE.fullmatch(value)
    if not match:
        raise ValueError(f"not an invoice number: {value!r}")
    return f"INV-{int(match.group(1)):06d}"


def _cents(value: Decimal, name: str) -> Decimal:
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    if value != value.quantize(Decimal("0.01")):
        raise ValueError(f"{name} has more than two decimal places")
    return value


class ClaimExtract(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    retailer_name: str
    invoice_number: str
    deduction_amount: Decimal
    deduction_date: date
    reason_code: ReasonCode
    reference_invoice_number: str | None = None
    product_upc: str | None = None
    period_start: date | None = None
    period_end: date | None = None
    units: int | None = None
    unit_rate: Decimal | None = None
    discount_pct: Decimal | None = None

    @field_validator("retailer_name")
    @classmethod
    def _name(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("retailer_name is empty")
        return value

    @field_validator("invoice_number")
    @classmethod
    def _invoice(cls, value: str) -> str:
        return normalize_invoice_number(value)

    @field_validator("reference_invoice_number")
    @classmethod
    def _ref_invoice(cls, value: str | None) -> str | None:
        return None if value is None else normalize_invoice_number(value)

    @field_validator("product_upc")
    @classmethod
    def _upc(cls, value: str | None) -> str | None:
        if value is None:
            return None
        digits = re.sub(r"\D", "", value)
        if not 8 <= len(digits) <= 13:
            raise ValueError(f"UPC must have 8 to 13 digits: {value!r}")
        digits = digits.zfill(13)
        if not is_valid_upc(digits):
            raise ValueError(f"UPC check digit is wrong: {value!r}")
        return digits

    @field_validator("deduction_amount")
    @classmethod
    def _amount(cls, value: Decimal) -> Decimal:
        return _cents(value, "deduction_amount")

    @field_validator("unit_rate")
    @classmethod
    def _rate(cls, value: Decimal | None) -> Decimal | None:
        return None if value is None else _cents(value, "unit_rate")

    @field_validator("units")
    @classmethod
    def _units(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            raise ValueError("units must be positive")
        return value

    @field_validator("discount_pct")
    @classmethod
    def _discount(cls, value: Decimal | None) -> Decimal | None:
        if value is None:
            return None
        if not 0 < value < 100:
            raise ValueError("discount_pct must be between 0 and 100")
        if value != value.quantize(Decimal("0.0001")):
            raise ValueError("discount_pct has more than four decimal places")
        return value

    @model_validator(mode="after")
    def _period(self) -> "ClaimExtract":
        if (self.period_start is None) != (self.period_end is None):
            raise ValueError("give both period_start and period_end, or neither")
        if self.period_start and self.period_end and self.period_start > self.period_end:
            raise ValueError("period_start is after period_end")
        return self


def _nullable(schema: dict[str, Any]) -> dict[str, Any]:
    return {"anyOf": [schema, {"type": "null"}]}


_MONEY = {"type": "string", "description": "Dollar amount as digits with a dot, e.g. 1234.50"}
_DATE = {"type": "string", "description": "ISO date, YYYY-MM-DD"}
_INVOICE_FIELD = {"type": "string", "description": "Invoice number, e.g. INV-000157"}

# JSON schema for structured outputs. Amounts travel as strings so no float ever
# touches money; pydantic turns them into Decimal.
CLAIM_EXTRACT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "retailer_name": {"type": "string"},
        "invoice_number": _INVOICE_FIELD,
        "deduction_amount": _MONEY,
        "deduction_date": _DATE,
        "reason_code": {"type": "string", "enum": [r.value for r in ReasonCode]},
        "reference_invoice_number": _nullable(_INVOICE_FIELD),
        "product_upc": _nullable({"type": "string", "description": "UPC/EAN digits"}),
        "period_start": _nullable(_DATE),
        "period_end": _nullable(_DATE),
        "units": _nullable({"type": "integer"}),
        "unit_rate": _nullable(_MONEY),
        "discount_pct": _nullable(
            {"type": "string", "description": "Percent as digits, e.g. 2.00 for 2%"}
        ),
    },
    "required": list(ClaimExtract.model_fields),
    "additionalProperties": False,
}

FIELDS: tuple[str, ...] = tuple(ClaimExtract.model_fields)
