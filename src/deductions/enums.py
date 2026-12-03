"""Domain enums shared by the generator, rules baseline, agent, and evals."""

from enum import StrEnum


class PromoType(StrEnum):
    OFF_INVOICE = "off_invoice"
    SCAN_DOWN = "scan_down"
    FEATURE_DISPLAY = "feature_display"
    LUMP_SUM = "lump_sum"


class ReasonCode(StrEnum):
    """What the retailer says the deduction is for."""

    OFF_INVOICE = "off_invoice"
    SCAN_DOWN = "scan_down"
    FEATURE_DISPLAY = "feature_display"
    LUMP_SUM = "lump_sum"
    DAMAGED_GOODS = "damaged_goods"
    SHORTAGE = "shortage"
    PRICING_DISCREPANCY = "pricing_discrepancy"
    EARLY_PAY_DISCOUNT = "early_pay_discount"


class DeductionStatus(StrEnum):
    VALID = "valid"
    PARTIAL = "partial"
    INVALID = "invalid"


class ErrorType(StrEnum):
    """Ground-truth error planted in a deduction. See "Resolution rules" in CLAUDE.md."""

    NONE = "none"
    OVERCLAIM = "overclaim"
    WRONG_RATE = "wrong_rate"
    PARTIAL_WINDOW = "partial_window"
    OUTSIDE_WINDOW = "outside_window"
    NO_MATCHING_PROMO = "no_matching_promo"
    DUPLICATE = "duplicate"
    LATE_EARLY_PAY = "late_early_pay"
    NO_SUPPORTING_RECORD = "no_supporting_record"


ERROR_STATUS: dict[ErrorType, DeductionStatus] = {
    ErrorType.NONE: DeductionStatus.VALID,
    ErrorType.OVERCLAIM: DeductionStatus.PARTIAL,
    ErrorType.WRONG_RATE: DeductionStatus.PARTIAL,
    ErrorType.PARTIAL_WINDOW: DeductionStatus.PARTIAL,
    ErrorType.OUTSIDE_WINDOW: DeductionStatus.INVALID,
    ErrorType.NO_MATCHING_PROMO: DeductionStatus.INVALID,
    ErrorType.DUPLICATE: DeductionStatus.INVALID,
    ErrorType.LATE_EARLY_PAY: DeductionStatus.INVALID,
    ErrorType.NO_SUPPORTING_RECORD: DeductionStatus.INVALID,
}


class ResolutionMethod(StrEnum):
    RULES = "rules"
    AGENT = "agent"
