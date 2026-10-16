"""Typed bounded selection and arithmetic, separate from frozen v2 operators."""

import math
from decimal import Decimal, InvalidOperation
from typing import Literal

from pydantic import Field, field_validator, model_validator

from .models import FILTER_FIELDS, Contract, Query, Work

ANALYTICAL_PROTOCOL = "bounded-and-difference-queries-v1"


def scalar(value):
    if isinstance(value, bool):
        raise ValueError("A boolean is not a numerical bound")
    try:
        number = Decimal(str(value))
        binary = float(number)
        if not number.is_finite() or not math.isfinite(binary) or Decimal(str(binary)) != number:
            raise ValueError("Bounds must be finite and round-trip through the stored float64 domain")
    except (InvalidOperation, OverflowError) as error:
        raise ValueError("Invalid numerical bound") from error
    return str(number.normalize()) if number else "0"


class ValueBounds(Contract):
    lower: str | None = None
    upper: str | None = None
    lower_inclusive: bool = True
    upper_inclusive: bool = True
    unit: str | None = None

    @field_validator("lower", "upper", mode="before")
    @classmethod
    def numerical(cls, value):
        return None if value is None else scalar(value)

    @model_validator(mode="after")
    def interval(self):
        if self.lower is None and self.upper is None:
            raise ValueError("At least one value bound is required")
        if self.lower is not None and self.upper is not None and Decimal(self.lower) > Decimal(self.upper):
            raise ValueError("Lower bound cannot exceed upper bound")
        return self

    def matches(self, value):
        if self.lower is not None and (
            value < float(self.lower) or value == float(self.lower) and not self.lower_inclusive
        ):
            return False
        if self.upper is not None and (
            value > float(self.upper) or value == float(self.upper) and not self.upper_inclusive
        ):
            return False
        return True


class Operand(Contract):
    observation_id: str | None = None
    filters: dict[str, str] = Field(default_factory=dict)
    aggregate: Literal["single", "count", "sum", "mean", "min", "max"] = "single"

    @model_validator(mode="after")
    def selector(self):
        if bool(self.observation_id) == bool(self.filters):
            raise ValueError("An operand needs either one observation ID or explicit metadata filters")
        if set(self.filters) - set(FILTER_FIELDS):
            raise ValueError("Unsupported operand metadata fields")
        return self

    def matches(self, row):
        return (
            (row["id"] == self.observation_id)
            if self.observation_id
            else all(row.get(k) == v for k, v in self.filters.items())
        )


class AnalyticalQuery(Query):
    operation: Literal["topk", "aggregate", "range", "difference"] = "range"
    filters: dict[str, str] = Field(default_factory=dict)
    bounds: ValueBounds | None = None
    page_size: int = Field(default=50, ge=1, le=1000)
    after: str | None = Field(default=None, max_length=16384)
    left: Operand | None = None
    right: Operand | None = None
    difference_mode: Literal["absolute", "relative_percent"] = "absolute"

    @model_validator(mode="after")
    def analytical_semantics(self):
        if self.operation == "difference":
            if self.left is None or self.right is None:
                raise ValueError("Difference requires two explicit operands")
            if (self.left.aggregate == "count") != (self.right.aggregate == "count"):
                raise ValueError("A count cannot be subtracted from a measurement")
        elif self.left is not None or self.right is not None:
            raise ValueError("Operands are valid only for difference queries")
        elif self.bounds is None:
            raise ValueError("A bounded operation requires a value interval")
        if self.after is not None and self.operation != "range":
            raise ValueError("Continuation cursors are valid only for paginated range selection")
        return self

    @property
    def demand(self):
        if self.operation == "topk":
            return self.k
        if self.operation == "range":
            return self.page_size + 1
        if self.operation == "aggregate" and self.aggregate in ("min", "max"):
            return 1
        return None

    @property
    def scan_direction(self):
        if self.operation == "aggregate" and self.aggregate in ("min", "max"):
            return "lower" if self.aggregate == "min" else "higher"
        return self.direction


class AnalyticalWork(Work):
    value_tests: int = 0
    cursor_tests: int = 0
    interval_seeks: int = 0
    metadata_reads: int = 0
    rational_additions: int = 0
