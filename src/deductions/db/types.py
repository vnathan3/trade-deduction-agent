"""Column types that keep money exact on every database."""

from decimal import Decimal
from enum import StrEnum
from typing import Any

from sqlalchemy import Enum, Integer, Numeric
from sqlalchemy.engine import Dialect
from sqlalchemy.types import TypeDecorator, TypeEngine


class ExactDecimal(TypeDecorator[Decimal]):
    """A fixed-scale Decimal that never passes through float.

    Postgres stores it as NUMERIC(precision, scale). SQLite has no exact decimal
    type, so there it is stored as an integer count of the smallest unit
    (e.g. cents for scale=2), which keeps SUM and comparisons exact.

    Values with more decimal places than `scale` are rejected rather than
    rounded, and floats are rejected outright.
    """

    impl = Numeric
    cache_ok = True

    def __init__(self, precision: int, scale: int) -> None:
        super().__init__()
        self.precision = precision
        self.scale = scale
        self._quantum = Decimal(1).scaleb(-scale)

    def load_dialect_impl(self, dialect: Dialect) -> TypeEngine[Any]:
        if dialect.name == "sqlite":
            return dialect.type_descriptor(Integer())
        return dialect.type_descriptor(Numeric(self.precision, self.scale, asdecimal=True))

    def process_bind_param(self, value: Decimal | None, dialect: Dialect) -> Any:
        if value is None:
            return None
        if not isinstance(value, Decimal):
            raise TypeError(f"expected Decimal, got {type(value).__name__}: {value!r}")
        if value != value.quantize(self._quantum):
            raise ValueError(f"{value} has more than {self.scale} decimal places")
        if dialect.name == "sqlite":
            return int(value.scaleb(self.scale))
        return value

    def process_result_value(self, value: Any, dialect: Dialect) -> Decimal | None:
        if value is None:
            return None
        if dialect.name == "sqlite":
            return Decimal(int(value)).scaleb(-self.scale).quantize(self._quantum)
        return Decimal(value).quantize(self._quantum)


def Money() -> ExactDecimal:
    """Currency amount in dollars and cents."""
    return ExactDecimal(12, 2)


def Rate() -> ExactDecimal:
    """Per-unit promotion rate, to a hundredth of a cent."""
    return ExactDecimal(10, 4)


def str_enum(enum_cls: type[StrEnum]) -> Enum:
    """Store a StrEnum by value as a plain string column (no native DB enum)."""
    return Enum(
        enum_cls,
        native_enum=False,
        create_constraint=True,
        length=32,
        validate_strings=True,
        values_callable=lambda members: [m.value for m in members],
    )


def Cost() -> ExactDecimal:
    """API spend in dollars, to a millionth of a dollar."""
    return ExactDecimal(12, 6)
