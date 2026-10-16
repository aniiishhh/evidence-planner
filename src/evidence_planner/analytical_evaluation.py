"""Independent SQLite membership/ranking and high-precision decimal oracle."""

import json
import sqlite3
from decimal import Decimal, localcontext

from .models import FILTER_FIELDS
from .storage import prefix


class AnalyticalReference:
    def __init__(self, store):
        self.db = sqlite3.connect(":memory:")
        names = [
            "id",
            "reporting_group",
            "comparison_scope",
            "metric_id",
            "conflict",
            "value",
            *FILTER_FIELDS,
        ]
        names = list(dict.fromkeys(names))
        self.db.execute(
            "create table claims("
            + ",".join(
                n + (" real" if n == "value" else " integer" if n == "conflict" else " text") for n in names
            )
            + ")"
        )
        rows = [json.loads(raw) for _, raw in store.scan(prefix("obs"))]
        self.db.executemany(
            "insert into claims values(" + ",".join("?" for _ in names) + ")",
            [[r.get(n) for n in names] for r in rows],
        )
        self.db.execute("create index by_scope on claims(comparison_scope,reporting_group,metric_id)")

    def close(self):
        self.db.close()

    def rows(self, q, operand=None):
        where, args = ["metric_id=?"], [q.metric_id]
        field = "reporting_group" if q.reporting_group else "comparison_scope"
        where.append(field + "=?")
        args.append(q.reporting_group or q.comparison_scope)
        if not q.include_conflicts:
            where.append("conflict=0")
        for field, value in q.filters.items():
            where.append(field + "=?")
            args.append(value)
        if operand:
            if operand.observation_id:
                where.append("id=?")
                args.append(operand.observation_id)
            for field, value in operand.filters.items():
                where.append(field + "=?")
                args.append(value)
        if q.bounds:
            for name, operator in [("lower", ">"), ("upper", "<")]:
                value = getattr(q.bounds, name)
                if value is not None:
                    where.append(
                        "value" + operator + ("=" if getattr(q.bounds, name + "_inclusive") else "") + "?"
                    )
                    args.append(float(value))
        return self.db.execute(
            "select id,value from claims where "
            + " and ".join(where)
            + " order by value "
            + ("desc" if q.direction == "higher" else "asc")
            + ",id asc",
            args,
        ).fetchall()

    @staticmethod
    def aggregate(rows, operation):
        values = [Decimal(str(r[1])) for r in rows]
        if operation == "count":
            return Decimal(len(rows))
        if operation == "single" and len(rows) != 1:
            raise ValueError("Reference operand is ambiguous or absent")
        if operation in ("single", "sum"):
            return sum(values, Decimal(0))
        if not values:
            return None
        return {
            "mean": lambda: sum(values) / len(values),
            "min": lambda: min(values),
            "max": lambda: max(values),
        }[operation]()

    def check(self, q, result, page_offset=0):
        with localcontext() as context:
            context.prec = 100
            if q.operation in ("range", "topk"):
                rows = self.rows(q)
                limit = q.page_size if q.operation == "range" else q.k
                assert result["ids"] == [r[0] for r in rows[page_offset : page_offset + limit]]
                assert result["has_more"] == (q.operation == "range" and len(rows) > page_offset + limit)
                return
            if q.operation == "aggregate":
                want = self.aggregate(self.rows(q), q.aggregate)
            else:
                left = self.aggregate(self.rows(q, q.left), q.left.aggregate)
                right = self.aggregate(self.rows(q, q.right), q.right.aggregate)
                status = (
                    "undefined_empty_operand"
                    if left is None or right is None
                    else (
                        "undefined_zero_reference"
                        if q.difference_mode == "relative_percent" and not right
                        else "defined"
                    )
                )
                assert result["arithmetic_status"] == status
                want = (
                    None
                    if status != "defined"
                    else (left - right if q.difference_mode == "absolute" else 100 * (left - right) / right)
                )
            if want is None:
                assert result["value"] is None
            else:
                actual = Decimal(result["decimal_value"])
                assert abs(actual - want) <= max(abs(want), Decimal(1)) * Decimal("1e-33")
                rational = result["exact_rational"]
                exact = Decimal(rational["numerator"]) / Decimal(rational["denominator"])
                assert abs(exact - want) <= max(abs(want), Decimal(1)) * Decimal("1e-90")
