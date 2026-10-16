"""Explicit source-local relational queries, outside the frozen legacy operators."""

from typing import Literal

from pydantic import Field, model_validator

from .models import Contract

SOURCE_TABLE_PROTOCOL = "source-table-composition-v1"


class SourceCell(Contract):
    row_id: str
    column_id: str


class SourceTableQuery(Contract):
    paper_id: str
    table_indices: list[int] = Field(min_length=1, max_length=4)
    columns: list[str] = Field(min_length=1, max_length=64)
    rows: list[str] | None = Field(default=None, min_length=1, max_length=2000)
    operation: Literal["select", "rank", "difference"] = "select"
    rank_axis: Literal["rows", "columns"] = "rows"
    rank_column: str | None = None
    direction: Literal["higher", "lower"] = "higher"
    k: int = Field(default=50, ge=1, le=1000)
    agent_kind: Literal["machine", "human", "unknown"] | None = "machine"
    include_conflicts: bool = False
    left: SourceCell | None = None
    right: SourceCell | None = None
    difference_mode: Literal["absolute", "relative_percent"] = "absolute"

    @model_validator(mode="after")
    def semantics(self):
        for values in (self.table_indices, self.columns, self.rows):
            if values is not None and len(set(values)) != len(values):
                raise ValueError("Repeated table, column or row selector")
        if any(i < 0 for i in self.table_indices):
            raise ValueError("Table indices must be nonnegative")
        if self.operation == "rank":
            if self.rank_axis == "rows" and self.rank_column not in self.columns:
                raise ValueError("Ranking requires one projected rank column")
            if self.rank_axis == "columns" and (
                self.rows is None or len(self.rows) != 1 or self.rank_column is not None
            ):
                raise ValueError("Column ranking requires one named row and no row-rank column")
        elif self.rank_column is not None:
            raise ValueError("A rank column is valid only for ranking")
        elif self.rank_axis != "rows":
            raise ValueError("A ranking axis is valid only for ranking")
        if self.operation == "difference":
            if self.left is None or self.right is None:
                raise ValueError("Difference requires two explicit source cells")
            if any(c.column_id not in self.columns for c in (self.left, self.right)):
                raise ValueError("Difference operands must be projected columns")
            if self.rows is not None and any(c.row_id not in self.rows for c in (self.left, self.right)):
                raise ValueError("Difference operands must be included by row selection")
        elif self.left is not None or self.right is not None:
            raise ValueError("Cell operands are valid only for differences")
        return self
