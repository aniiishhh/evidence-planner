"""M2 executable design contracts, not a database migration or query executor."""

import math
import re
from decimal import Decimal, InvalidOperation, localcontext
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA = "evidence-v3-design1"
Name = Annotated[str, Field(min_length=1)]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def decimal(text):
    if not isinstance(text, str) or not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", text):
        raise ValueError("Decimals must be strings, never binary floats")
    try:
        value = Decimal(text)
    except InvalidOperation as error:
        raise ValueError("Invalid decimal") from error
    if not value.is_finite():
        raise ValueError("Decimal must be finite")
    return value


class Value(Contract):
    kind: Literal["printed", "visual_estimate", "missing"]
    raw_token: str | None
    raw_decimal: str | None
    unit: str | None
    normalized_decimal: str | None = None
    normalized_unit: str | None = None
    factor: str | None = None
    missing_reason: Literal["source_blank", "not_reported", "unreadable", "not_extracted"] | None = None
    estimate_error: str | None = None
    uncertainty_token: str | None = None
    uncertainty_kind: Literal["stddev", "stderr", "confidence_interval", "range", "unknown"] | None = None

    @model_validator(mode="after")
    def semantics(self):
        if self.kind == "missing":
            if self.missing_reason is None or any(x is not None for x in (
                self.raw_decimal, self.normalized_decimal, self.normalized_unit, self.factor,
                self.estimate_error, self.uncertainty_token, self.uncertainty_kind,
            )):
                raise ValueError("Missing values require a reason and no invented number")
            return self
        if self.raw_decimal is None or self.missing_reason is not None:
            raise ValueError("Present values need a decimal and no missing reason")
        value = decimal(self.raw_decimal)
        if self.kind == "printed" and not self.raw_token:
            raise ValueError("Printed values preserve the source token")
        if self.kind == "visual_estimate":
            if self.estimate_error is None or decimal(self.estimate_error) <= 0:
                raise ValueError("Visual estimates require a positive declared absolute tolerance")
        elif self.estimate_error is not None:
            raise ValueError("Printed values do not have a visual-reading tolerance")
        if (self.uncertainty_token is None) != (self.uncertainty_kind is None):
            raise ValueError("Uncertainty needs its printed token and meaning, possibly unknown")
        conversion = (self.normalized_decimal, self.normalized_unit, self.factor)
        if any(x is not None for x in conversion):
            if any(x is None for x in conversion) or self.unit is None:
                raise ValueError("Normalization requires known units, value and factor")
            expected = "1" if self.unit == self.normalized_unit else {
                ("ratio", "percent"): "100", ("percent", "ratio"): "0.01",
                ("milliseconds", "seconds"): "0.001", ("seconds", "milliseconds"): "1000",
            }.get((self.unit, self.normalized_unit))
            if expected is None or decimal(self.factor) != Decimal(expected):
                raise ValueError("Unsupported or incorrect unit conversion")
            with localcontext() as ctx:
                ctx.prec = max(50, len(self.raw_decimal) + len(self.factor) + 10)
                if value * decimal(self.factor) != decimal(self.normalized_decimal):
                    raise ValueError("Normalized value differs from raw value times factor")
        return self


class Paper(Contract):
    id: Name
    title: Name
    pdf_path: Name
    pdf_sha256: Digest
    pages: int = Field(ge=1)
    origin: Literal["real", "synthetic"] = "real"


class Anchor(Contract):
    id: Name
    paper_id: Name
    page: int = Field(ge=1)
    pdf_sha256: Digest
    bbox_pdf_top_left: tuple[float, float, float, float]
    document_path: Name
    document_sha256: Digest
    docling_ref: Name
    source_cell_index: int | None = Field(default=None, ge=0)
    word_ids: list[str] = Field(default_factory=list)
    crop_path: str | None = None
    crop_sha256: Digest | None = None
    granularity: Literal["region", "cell", "passage", "point"] = "region"

    @model_validator(mode="after")
    def bounds(self):
        left, top, right, bottom = self.bbox_pdf_top_left
        if not all(math.isfinite(v) for v in self.bbox_pdf_top_left) or not (0 <= left < right and 0 <= top < bottom):
            raise ValueError("Source rectangle must use ordered nonnegative PDF coordinates")
        if (self.crop_path is None) != (self.crop_sha256 is None):
            raise ValueError("Crop path and digest must be paired")
        return self


class Evidence(Contract):
    id: Name
    paper_id: Name
    anchor_ids: list[Name] = Field(min_length=1)
    review_state: Literal["candidate", "source_checked", "unresolved", "rejected"] = "candidate"
    provenance_id: Name


class Provenance(Contract):
    id: Name
    method: Literal["docling", "vlm", "agent_design_example", "synthetic_generator"]
    model: str | None = None
    prompt_sha256: Digest | None = None
    settings_sha256: Digest | None = None
    source_input_sha256: Digest
    note: Name

    @model_validator(mode="after")
    def model_binding(self):
        if self.method == "vlm" and not all((self.model, self.prompt_sha256, self.settings_sha256)):
            raise ValueError("VLM provenance requires model, prompt and settings bindings")
        return self


class Region(Evidence):
    kind: Literal["table", "chart", "diagram", "screenshot", "mixed", "text_figure", "other", "unresolved"]
    original_caption: str
    corrected_label: str | None = None
    parent_id: str | None = None
    raw_detection_id: Name


class Table(Evidence):
    region_id: Name
    continuation_of: str | None = None
    grid_status: Literal["raw", "partial", "checked"] = "raw"
    source_rows: int | None = Field(default=None, ge=0)
    source_columns: int | None = Field(default=None, ge=0)


class Column(Evidence):
    table_id: Name
    index: int = Field(ge=0)
    header_path: list[str] = Field(min_length=1)
    metric_id: str | None = None
    role: Literal["label", "condition", "measurement", "mixed", "unresolved"]


class Row(Evidence):
    table_id: Name
    index: int = Field(ge=0)
    label_path: list[str] = Field(min_length=1)
    configuration_id: str | None = None
    context_id: str | None = None


class Cell(Evidence):
    row_id: Name
    column_id: Name
    raw_text: str
    row_span: int = Field(default=1, ge=1)
    column_span: int = Field(default=1, ge=1)
    footnote_refs: list[str] = Field(default_factory=list)
    interpretation: Literal["single_value", "text", "multiple_values", "unresolved"]


class Context(Evidence):
    reporting_region_ids: list[Name] = Field(min_length=1)
    benchmark: str | None
    conditions: dict[str, str | None]


class Configuration(Evidence):
    method_name: Name
    backbone: str | None
    settings: dict[str, str | None]


class Metric(Contract):
    id: Name
    name: Name
    unit: str | None
    direction: Literal["higher", "lower", "neutral", "unknown"]


class ComparisonScope(Contract):
    id: Name
    context_ids: list[Name] = Field(min_length=1)
    required_conditions: list[Name]
    fixed_conditions: dict[str, str]
    varying_conditions: list[Name]
    state: Literal["candidate", "verified"] = "candidate"
    supporting_anchor_ids: list[Name] = Field(default_factory=list)


class Panel(Evidence):
    region_id: Name
    label: Name
    chart_type: Name


class Axis(Evidence):
    panel_id: Name
    side: Literal["x", "left", "right"]
    label: Name
    scale: Literal["linear", "log", "categorical", "unknown"]
    metric_id: str | None
    unit: str | None


class Series(Evidence):
    panel_id: Name
    x_axis_id: Name
    y_axis_id: Name
    metric_id: Name
    label: Name
    configuration_id: str | None = None
    context_id: str | None = None
    style: dict[str, str]
    trend: Literal["increasing", "decreasing", "mixed", "flat", "unknown"] = "unknown"
    trend_status: Literal["unreviewed", "source_checked"] = "unreviewed"
    sampling: Literal["not_digitized", "selected_points", "dense_sample"] = "not_digitized"


class Point(Evidence):
    series_id: Name
    x: Value | None = None
    category: str | None = None

    @model_validator(mode="after")
    def coordinate(self):
        if (self.x is None) == (self.category is None):
            raise ValueError("A point needs either a numeric x value or a category label")
        return self


class Measurement(Evidence):
    owner_kind: Literal["cell", "point"]
    owner_id: Name
    metric_id: Name
    configuration_id: Name
    context_id: Name
    value: Value
    result_identity: Name
    identity_status: Literal["source_claim_only", "source_attested_same_result"] = "source_claim_only"
    same_result_as: str | None = None
    conflict_group: str | None = None


class Passage(Evidence):
    section_path: list[str] = Field(min_length=1)
    text: Name
    raw_text_refs: list[Name] = Field(min_length=1)
    role: Literal["method", "setup", "result_context", "caption", "other"]
    linked_region_ids: list[str] = Field(default_factory=list)


class FigureNode(Evidence):
    region_id: Name
    label: Name
    role: str | None = None


class FigureEdge(Evidence):
    region_id: Name
    from_node: Name
    to_node: Name
    relation: Name


class Assertion(Evidence):
    subject_kind: Literal["configuration", "series", "region", "figure_node"]
    subject_id: Name
    predicate: Name
    truth: Literal["true", "false", "unknown"]
    support_state: Literal["pending", "source_checked"] = "pending"
    related_subject_ids: list[Name] = Field(default_factory=list)


class Coverage(Contract):
    region_id: Name
    status: Literal["not_run", "sampled", "partial", "complete_annotated_targets", "unsupported"]
    represented_targets: int = Field(ge=0)
    annotated_targets: int | None = Field(default=None, ge=0)
    source_completeness: Literal["unknown", "audited"] = "unknown"
    audit_artifact_sha256: Digest | None = None
    note: Name


class EvidenceBundle(Contract):
    schema_version: Literal[SCHEMA] = SCHEMA
    status: Literal["design_fixture_not_ingested"] = "design_fixture_not_ingested"
    papers: list[Paper]
    provenance: list[Provenance]
    anchors: list[Anchor]
    regions: list[Region]
    tables: list[Table] = Field(default_factory=list)
    columns: list[Column] = Field(default_factory=list)
    rows: list[Row] = Field(default_factory=list)
    cells: list[Cell] = Field(default_factory=list)
    configurations: list[Configuration] = Field(default_factory=list)
    contexts: list[Context] = Field(default_factory=list)
    metrics: list[Metric] = Field(default_factory=list)
    comparison_scopes: list[ComparisonScope] = Field(default_factory=list)
    panels: list[Panel] = Field(default_factory=list)
    axes: list[Axis] = Field(default_factory=list)
    series: list[Series] = Field(default_factory=list)
    points: list[Point] = Field(default_factory=list)
    measurements: list[Measurement] = Field(default_factory=list)
    passages: list[Passage] = Field(default_factory=list)
    figure_nodes: list[FigureNode] = Field(default_factory=list)
    figure_edges: list[FigureEdge] = Field(default_factory=list)
    assertions: list[Assertion] = Field(default_factory=list)
    coverage: list[Coverage] = Field(default_factory=list)

    @model_validator(mode="after")
    def links(self):
        groups = {name: getattr(self, name) for name in type(self).model_fields if isinstance(getattr(self, name), list) and name != "coverage"}
        registry = {name: {item.id: item for item in items} for name, items in groups.items()}
        all_ids = [item.id for items in groups.values() for item in items]
        if len(set(all_ids)) != len(all_ids):
            raise ValueError("Duplicate record IDs")

        def ref(group, key, owner=None):
            value = registry[group].get(key)
            if value is None:
                raise ValueError(f"Dangling {group} reference: {key}")
            if owner is not None and hasattr(value, "paper_id") and value.paper_id != owner.paper_id:
                raise ValueError("Cross-paper source ownership mismatch")
            return value

        for items in groups.values():
            for item in items:
                if isinstance(item, Evidence):
                    ref("papers", item.paper_id)
                    ref("provenance", item.provenance_id)
                    for aid in item.anchor_ids:
                        ref("anchors", aid, item)
        for a in self.anchors:
            p = ref("papers", a.paper_id)
            if a.page > p.pages or a.pdf_sha256 != p.pdf_sha256:
                raise ValueError("Anchor page/hash differs from source paper")
        for r in self.regions:
            if r.parent_id:
                ref("regions", r.parent_id, r)
                seen, parent = {r.id}, r.parent_id
                while parent:
                    if parent in seen:
                        raise ValueError("Cyclic region parents")
                    seen.add(parent)
                    parent = ref("regions", parent).parent_id
        for t in self.tables:
            ref("regions", t.region_id, t)
            if t.continuation_of:
                ref("tables", t.continuation_of, t)
                seen, parent = {t.id}, t.continuation_of
                while parent:
                    if parent in seen:
                        raise ValueError("Cyclic table continuations")
                    seen.add(parent)
                    parent = ref("tables", parent).continuation_of
        for col in self.columns:
            ref("tables", col.table_id, col)
            if col.metric_id:
                ref("metrics", col.metric_id)
        for row in self.rows:
            ref("tables", row.table_id, row)
            if row.configuration_id:
                ref("configurations", row.configuration_id, row)
            if row.context_id:
                ref("contexts", row.context_id, row)
        for cell in self.cells:
            row, col = ref("rows", cell.row_id, cell), ref("columns", cell.column_id, cell)
            if row.table_id != col.table_id:
                raise ValueError("Cell row and column belong to different tables")
            for aid in cell.footnote_refs:
                ref("anchors", aid, cell)
        for context in self.contexts:
            for rid in context.reporting_region_ids:
                ref("regions", rid, context)
        for panel in self.panels:
            ref("regions", panel.region_id, panel)
        for axis in self.axes:
            ref("panels", axis.panel_id, axis)
            if axis.metric_id:
                metric = ref("metrics", axis.metric_id)
                if metric.unit != axis.unit:
                    raise ValueError("Axis unit differs from metric")
        for series in self.series:
            ref("panels", series.panel_id, series)
            x, y = ref("axes", series.x_axis_id, series), ref("axes", series.y_axis_id, series)
            if x.panel_id != series.panel_id or y.panel_id != series.panel_id or x.side != "x" or y.side == "x" or y.metric_id != series.metric_id:
                raise ValueError("Series axis/panel/metric mismatch")
            ref("metrics", series.metric_id)
            if series.configuration_id:
                ref("configurations", series.configuration_id, series)
            if series.context_id:
                ref("contexts", series.context_id, series)
        for point in self.points:
            series = ref("series", point.series_id, point)
            axis = ref("axes", series.x_axis_id)
            if (point.category is not None) != (axis.scale == "categorical"):
                raise ValueError("Point coordinate type differs from x axis")
            if point.x is not None and axis.unit is not None and (point.x.normalized_unit or point.x.unit) != axis.unit:
                raise ValueError("Point coordinate unit differs from x axis")
        for measurement in self.measurements:
            owner = ref("cells" if measurement.owner_kind == "cell" else "points", measurement.owner_id, measurement)
            metric = ref("metrics", measurement.metric_id)
            ref("contexts", measurement.context_id, measurement)
            ref("configurations", measurement.configuration_id, measurement)
            unit = measurement.value.normalized_unit or measurement.value.unit
            if unit != metric.unit:
                raise ValueError("Measurement unit differs from metric")
            if measurement.owner_kind == "cell":
                if owner.interpretation != "single_value":
                    raise ValueError("Unresolved/multi-value cells cannot own executable measurements")
                row = ref("rows", owner.row_id)
                if row.context_id != measurement.context_id or row.configuration_id != measurement.configuration_id:
                    raise ValueError("Measurement ownership differs from its row")
                if ref("columns", owner.column_id).metric_id != measurement.metric_id:
                    raise ValueError("Measurement differs from its column metric")
            else:
                series = ref("series", owner.series_id)
                if series.metric_id != measurement.metric_id or (series.context_id is not None and series.context_id != measurement.context_id) or (series.configuration_id is not None and series.configuration_id != measurement.configuration_id):
                    raise ValueError("Point measurement differs from series metric/conditions")
            if measurement.same_result_as:
                other = ref("measurements", measurement.same_result_as)
                if other.id == measurement.id or measurement.identity_status != "source_attested_same_result" or measurement.review_state != "source_checked":
                    raise ValueError("Duplicate identity requires a reviewed supporting claim")
            elif measurement.identity_status != "source_claim_only":
                raise ValueError("Same-result status requires an explicit linked claim")
        for passage in self.passages:
            for rid in passage.linked_region_ids:
                ref("regions", rid, passage)
        for node in self.figure_nodes:
            ref("regions", node.region_id, node)
        for edge in self.figure_edges:
            for nid in (edge.from_node, edge.to_node):
                if ref("figure_nodes", nid, edge).region_id != edge.region_id:
                    raise ValueError("Figure edge crosses unrelated regions")
        for assertion in self.assertions:
            group = {"configuration": "configurations", "series": "series", "region": "regions", "figure_node": "figure_nodes"}[assertion.subject_kind]
            ref(group, assertion.subject_id, assertion)
            for sid in assertion.related_subject_ids:
                ref(group, sid, assertion)
        for scope in self.comparison_scopes:
            contexts = [ref("contexts", cid) for cid in scope.context_ids]
            for aid in scope.supporting_anchor_ids:
                ref("anchors", aid)
            if scope.state == "verified":
                if not scope.supporting_anchor_ids or not scope.required_conditions or set(scope.fixed_conditions) & set(scope.varying_conditions):
                    raise ValueError("Verified comparison needs support and disjoint condition roles")
                if set(scope.required_conditions) != set(scope.fixed_conditions) | set(scope.varying_conditions):
                    raise ValueError("Every required condition must be fixed or intentionally varied")
                if None in {c.benchmark for c in contexts} or len({c.benchmark for c in contexts}) != 1:
                    raise ValueError("Verified contexts need the same known benchmark")
                for context in contexts:
                    if any(context.conditions.get(k) is None for k in scope.required_conditions) or any(context.conditions.get(k) != v for k, v in scope.fixed_conditions.items()):
                        raise ValueError("Unknown or incompatible comparison conditions")
        for coverage in self.coverage:
            ref("regions", coverage.region_id)
            if coverage.source_completeness == "audited" and coverage.audit_artifact_sha256 is None:
                raise ValueError("Source completeness requires an explicit audit binding")
            if coverage.annotated_targets is not None and coverage.represented_targets > coverage.annotated_targets:
                raise ValueError("Coverage numerator exceeds target denominator")
            if coverage.status == "complete_annotated_targets" and coverage.represented_targets != coverage.annotated_targets:
                raise ValueError("Complete target coverage needs an explicit matching denominator")
        return self


class QuerySpec(Contract):
    """A resolved operation blueprint, not an executable/public query language."""

    schema_version: Literal["evidence-query-design1"] = "evidence-query-design1"
    operation: Literal["lookup", "filter", "topk", "aggregate", "group_aggregate", "distinct", "arithmetic", "semantic_search", "describe", "hybrid", "coverage_check"]
    paper_ids: list[Name] = Field(min_length=1)
    scope_description: Name
    population: Literal["resolved_source_scope", "verified_comparison_scope", "semantic_shortlist"]
    metric: str | None = None
    unit: str | None = None
    filters: dict[str, str] = Field(default_factory=dict)
    group_by: list[str] = Field(default_factory=list)
    aggregate: Literal["count", "count_distinct", "sum", "mean", "min", "max"] | None = None
    arithmetic: Literal["difference", "percentage_points", "relative_percent", "ratio"] | None = None
    operands: list[str] = Field(default_factory=list)
    direction: Literal["higher", "lower"] | None = None
    limit: int | None = Field(default=None, ge=1)
    semantic_requirement: str | None = None
    exhaustiveness: Literal["all_eligible_stored", "ranked_relevance", "evidence_description"]
    allow_visual_estimates: bool = False
    unknown_policy: Literal["exclude_and_report", "clarify_or_partial"] = "clarify_or_partial"

    @model_validator(mode="after")
    def operation_contract(self):
        numeric = self.operation in {"filter", "topk", "aggregate", "group_aggregate", "arithmetic", "hybrid"}
        if numeric and self.population == "semantic_shortlist":
            raise ValueError("A semantic shortlist cannot define an exhaustive numerical population")
        if numeric and (not self.metric or not self.unit or self.exhaustiveness != "all_eligible_stored"):
            raise ValueError("Numerical scope requires a metric, unit and complete stored population")
        if self.operation in {"aggregate", "group_aggregate"} and self.aggregate is None:
            raise ValueError("Aggregation function is required")
        if self.aggregate is not None and self.operation not in {"aggregate", "group_aggregate", "hybrid"}:
            raise ValueError("This operation cannot silently ignore an aggregation")
        if self.group_by and self.operation not in {"group_aggregate", "distinct", "hybrid"}:
            raise ValueError("This operation cannot silently ignore grouping")
        if self.operation == "group_aggregate" and not self.group_by:
            raise ValueError("Grouped aggregation requires grouping fields")
        if self.operation == "arithmetic" and (self.arithmetic is None or len(self.operands) != 2):
            raise ValueError("Arithmetic requires two explicit ordered operand selectors")
        if self.operation != "arithmetic" and (self.arithmetic is not None or self.operands):
            raise ValueError("Arithmetic operands are not valid for this operation")
        if self.operation == "topk" and (self.limit is None or self.direction is None):
            raise ValueError("Top-k needs a limit and direction")
        if self.operation == "hybrid" and not self.semantic_requirement:
            raise ValueError("Hybrid execution needs an evidence-grounded semantic predicate")
        return self
