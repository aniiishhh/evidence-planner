"""Retrieval contract for the active engine; no legacy NL resolver or numerical intents."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class RetrievalQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    question: str
    kind: Literal["semantic", "hybrid"]
    paper_ids: tuple[str, ...] = ()
    labels: tuple[Literal["passage", "table_row", "figure", "chart_series"], ...] = ()
    region_ids: tuple[str, ...] = ()
    limit: int = Field(default=10, ge=1, le=200)
    retrieval_purpose: Literal["all", "explanation", "prompt"] = "explanation"
    operation: Literal["evidence"] = "evidence"


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=4000, strict=True)
    synthesize: bool = Field(default=False, strict=True)
    measure_alternatives: bool = Field(default=False, strict=True)
    include_reference_plans: bool = Field(default=False, strict=True)
