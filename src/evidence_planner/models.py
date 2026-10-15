"""Canonical contracts. A reporting group is deliberately not a comparison scope."""

import hashlib
import json
import math
import re
from decimal import Decimal, InvalidOperation
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

FILTER_FIELDS = ("benchmark_id", "configuration_id", "paper_id", "agent_kind", "modality", "origin")


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ComparisonScope(Contract):
    id: str
    benchmark_id: str
    task_set_id: str | None
    evaluator_revision: str | None
    protocol_id: str | None
    verified: bool = False
    synthetic: bool = False

    @model_validator(mode="after")
    def known_controls(self):
        if self.verified and not all((self.task_set_id, self.evaluator_revision, self.protocol_id)):
            raise ValueError("Verified comparison scope requires known task set, evaluator and protocol")
        return self


class Observation(Contract):
    id: str
    paper_id: str
    configuration_id: str
    reporting_group: str
    comparison_scope: str | None = None
    benchmark_id: str
    metric_id: str
    value: float
    raw_value: str
    raw_unit: str
    unit: str
    normalization_factor: str = "1"
    printed_decimal_places: int = Field(ge=0)
    evidence_id: str
    agent_kind: Literal["machine", "human", "unknown"] = "machine"
    modality: str | None = None
    origin: str
    conflict: bool = False
    conflict_group: str | None = None
    synthetic: bool = False
    result_identity: str | None = None
    result_identity_status: str = "source_claim_only"
    annotation_status: str

    @field_validator("value")
    @classmethod
    def finite_value(cls, v):
        if not math.isfinite(v):
            raise ValueError("Non-finite measurements cannot be indexed")
        return 0.0 if v == 0 else v

    @model_validator(mode="after")
    def normalization_and_conflicts(self):
        if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", self.raw_value):
            raise ValueError("Raw value must preserve a plain printed decimal")
        try:
            factor = Decimal(self.normalization_factor)
            if (
                not factor.is_finite()
                or factor <= 0
                or Decimal(self.raw_value) * factor != Decimal(str(self.value))
            ):
                raise ValueError("Raw value and normalization factor do not produce the indexed value")
            expected = (
                Decimal("1")
                if self.raw_unit == self.unit
                else {
                    ("ratio", "percent"): Decimal("100"),
                    ("percent", "ratio"): Decimal("0.01"),
                    ("milliseconds", "seconds"): Decimal("0.001"),
                    ("seconds", "milliseconds"): Decimal("1000"),
                }.get((self.raw_unit, self.unit))
            )
            if expected is None or factor != expected:
                raise ValueError("Unsupported raw/normalized unit conversion or incorrect factor")
        except InvalidOperation as e:
            raise ValueError("Invalid normalization factor") from e
        if len(self.raw_value.partition(".")[2]) != self.printed_decimal_places:
            raise ValueError("Printed precision does not match raw source text")
        if self.conflict != (self.conflict_group is not None):
            raise ValueError("Conflicted claims must identify their source conflict group")
        return self


class Query(Contract):
    metric_id: str
    reporting_group: str | None = None
    comparison_scope: str | None = None
    filters: dict[str, str] = Field(default_factory=lambda: {"agent_kind": "machine"})
    operation: Literal["topk", "aggregate"] = "topk"
    aggregate: Literal["count", "sum", "mean", "min", "max"] = "count"
    direction: Literal["higher", "lower"] = "higher"
    k: int = Field(default=5, ge=1, le=10000)
    include_conflicts: bool = False
    mode: Literal["exact", "approximate"] = "exact"
    result_unit: Literal["claims"] = "claims"
    tie_policy: Literal["value_then_id"] = "value_then_id"
    dedup_policy: Literal["source_claims"] = "source_claims"

    @model_validator(mode="after")
    def explicit_scope(self):
        if (self.reporting_group is None) == (self.comparison_scope is None):
            raise ValueError("Specify exactly one source reporting group or verified comparison scope")
        if set(self.filters) - set(FILTER_FIELDS):
            raise ValueError(f"Unsupported filter fields: {set(self.filters) - set(FILTER_FIELDS)}")
        if self.mode != "exact":
            raise ValueError("Numerical executor currently accepts exact queries only")
        return self

    @property
    def scope(self):
        return (
            ("reporting", self.reporting_group)
            if self.reporting_group
            else ("comparison", self.comparison_scope)
        )

    def matches(self, row):
        return (self.include_conflicts or not row["conflict"]) and all(
            row.get(key) == value for key, value in self.filters.items()
        )

    @property
    def ordered_requirement(self):
        """Direction and qualifying-row demand for a valid ordered early stop."""
        if self.operation == "topk":
            return self.direction, self.k
        if self.aggregate in ("min", "max"):
            return ("lower" if self.aggregate == "min" else "higher"), 1
        return None

    @property
    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.model_dump(), sort_keys=True).encode()).hexdigest()


class Work(BaseModel):
    scanned: int = 0
    postings: int = 0
    fetches: int = 0
    bytes_read: int = 0
    sorted_rows: int = 0
    seeks: int = 0
    hydrated: int = 0
    vector_comparisons: int = 0
    vector_build_rows: int = 0
    semantic_decisions: int = 0
    join_rows: int = 0
    switches: int = 0


class Execution(BaseModel):
    plan: str
    query_hash: str
    ids: list[str] = Field(default_factory=list)
    witness_ids: list[str] = Field(default_factory=list)
    value: float | int | None = None
    elapsed_ms: float
    work: Work
    complete: bool = True
    coverage_reason: str = "Exact result under the stored query policy; legacy proof details unavailable."
    switch_setup_and_first_candidate_ms: float = 0.0
    qualification: str = (
        "Exact over stored source claims under the specified scope; extraction truth is separate."
    )


class PhysicalPlan(Contract):
    id: str
    operators: tuple[str, ...]
    operations: tuple[str, ...]
    aggregate_functions: tuple[str, ...] = ("count", "sum", "mean", "min", "max")
    exact: bool = True
    ordered: bool = False
    covering: bool = False

    def supports(self, query):
        return query.operation in self.operations and (
            query.operation != "aggregate" or query.aggregate in self.aggregate_functions
        )

    def operators_for(self, query):
        operators = list(self.operators)
        if query.operation == "aggregate":
            operation = {"count": "Count", "sum": "Sum", "mean": "Mean", "min": "Minimum", "max": "Maximum"}[
                query.aggregate
            ]
            operators = [operation if op == "TopKOrAggregate" else op for op in operators]
            if self.ordered and query.ordered_requirement and "SafeStop" not in operators:
                operators.append("SafeStop")
        return tuple(operators)


PLANS = {
    p.id: p
    for p in (
        PhysicalPlan(
            id="P01", operators=("ScopeScan", "Filter", "TopKOrAggregate"), operations=("topk", "aggregate")
        ),
        PhysicalPlan(
            id="P02",
            operators=("PostingScan", "Fetch", "Filter", "TopKOrAggregate"),
            operations=("topk", "aggregate"),
        ),
        PhysicalPlan(
            id="P03",
            operators=("ScoreScan", "Fetch", "Filter", "SafeStop"),
            operations=("topk", "aggregate"),
            aggregate_functions=("min", "max"),
            ordered=True,
        ),
        PhysicalPlan(
            id="P04",
            operators=("CoveringScan", "Filter", "TopKOrAggregate"),
            operations=("topk", "aggregate"),
            ordered=True,
            covering=True,
        ),
    )
}
