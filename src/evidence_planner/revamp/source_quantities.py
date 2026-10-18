"""Active quantity view: population annotations never mask genuine unit conflicts."""

from copy import copy

from evidence_planner.revamp.composite_units import POPULATION, metric_header
from evidence_planner.revamp.unit_semantics import effective_unit as original_effective_unit


def effective_unit(fact):
    if "conflict" in (fact.get("unit_issue") or ""):
        return None, "conflicting_declared_unit"
    if not POPULATION.search(fact["header"]["text"]):
        return original_effective_unit(fact)
    view = copy(fact)
    view["header"] = {**fact["header"], "text": metric_header(fact["header"]["text"])}
    return original_effective_unit(view)
