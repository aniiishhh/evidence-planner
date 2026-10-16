"""Literal bounds and operands that a language model cannot drop or rewrite."""

import re
from decimal import Decimal
from time import perf_counter

from .analytical_contracts import AnalyticalQuery, Operand, ValueBounds

NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
UNIT = r"(?:%|\b(?:percent|percentage|ratio|seconds?|milliseconds?|ms|usd|tokens?)\b)"
VALUE = rf"(?P<value>{NUMBER})\s*(?P<unit>{UNIT})?"
UNIT_NAMES = {
    "%": "percent",
    "percentage": "percent",
    "second": "seconds",
    "millisecond": "milliseconds",
    "ms": "milliseconds",
    "token": "tokens",
}


def unit_name(text):
    return UNIT_NAMES.get(text.lower(), text.lower()) if text else None


def extract_bounds(question):
    """Intersect literal constraints, preserving endpoint openness and units."""
    cleaned = question
    constraints, units = [], set()
    between = re.compile(
        rf"\b(?P<strict>strictly\s+)?between\s+(?P<lo>{NUMBER})\s*(?P<lu>{UNIT})?\s+and\s+(?P<hi>{NUMBER})\s*(?P<hu>{UNIT})?",
        re.I,
    )
    for match in between.finditer(question):
        inclusive = not bool(match["strict"])
        constraints.extend([("lower", match["lo"], inclusive), ("upper", match["hi"], inclusive)])
        units.update(unit_name(match[g]) for g in ("lu", "hu") if match[g])
        cleaned = cleaned.replace(match[0], " ")
    patterns = [
        ("lower", True, r"\bat\s+least\b|\bno\s+less\s+than\b|>=|≥"),
        ("upper", True, r"\bat\s+most\b|\bno\s+more\s+than\b|<=|≤"),
        ("lower", False, r"\b(?:above|over)\b|\b(?:greater|more)\s+than\b|(?<![<>=])>(?!=)"),
        ("upper", False, r"\b(?:below|under)\b|\bless\s+than\b|(?<![<>=])<(?!=)"),
        ("equal", True, r"\bequal\s+to\b|\bexactly\b|(?<![<>=])=(?!=)"),
    ]
    for endpoint, inclusive, expression in patterns:
        regex = re.compile(rf"(?:{expression})\s*{VALUE}", re.I)
        for match in list(regex.finditer(cleaned)):
            constraints.extend(
                [
                    (name, match["value"], inclusive)
                    for name in (("lower", "upper") if endpoint == "equal" else (endpoint,))
                ]
            )
            if match["unit"]:
                units.add(unit_name(match["unit"]))
        cleaned = regex.sub(" ", cleaned)
    if not constraints:
        return None, question
    if len(units) > 1:
        raise ValueError("Use one unit for both value bounds.")
    bounds = {"unit": next(iter(units), None)}
    for endpoint, value, inclusive in constraints:
        if endpoint not in bounds or (
            (Decimal(value) > Decimal(bounds[endpoint]))
            if endpoint == "lower"
            else (Decimal(value) < Decimal(bounds[endpoint]))
        ):
            bounds[endpoint], bounds[endpoint + "_inclusive"] = value, inclusive
        elif Decimal(value) == Decimal(bounds[endpoint]):
            bounds[endpoint + "_inclusive"] &= inclusive
    return ValueBounds.model_validate(bounds), cleaned


def analytical_intent(question, catalog, *, provider_factory, scope_choice, base_interpret):
    """Return None for ordinary queries; preserve all unsupported text for validation."""
    from .natural import anchors, scopes, validate_unit_request

    started = perf_counter()
    is_difference = bool(
        re.search(r"\b(?:difference|subtract|relative change|percent change)\b", question, re.I)
    )
    bounds, cleaned = extract_bounds(question) if not is_difference else (None, question)
    if not is_difference and bounds is None:
        return None
    if bounds and re.search(r"\b(?:passages?|papers?|text)\s+about\b", question, re.I):
        raise ValueError("A value-bounded numerical request cannot be answered by a passage search.")
    if bounds and re.search(r"\bor\b", question, re.I):
        raise ValueError("Value filters joined by OR are not supported. Ask for one interval at a time.")
    if bounds:
        cleaned = re.sub(r"\bfind\b", "show", cleaned, count=1, flags=re.I)
    a = anchors(question, scopes(catalog), catalog["papers"]) if not is_difference else {}
    left = right = None
    relative = bool(re.search(r"\b(?:relative|percent(?:age)?\s+(?:change|difference))\b", question, re.I))
    if is_difference:
        # Explicit observations/configurations and common same-population extrema.
        pair = re.search(
            r"\bdifference\s+between\s+(?:the\s+)?(?P<l>highest|lowest|maximum|minimum)\s+and\s+(?:the\s+)?(?P<r>highest|lowest|maximum|minimum)\b",
            question,
            re.I,
        )
        ids = re.search(
            r"\bdifference\s+between\s+(?P<kind>observation|configuration)\s+(?P<left>[^\s,;]+)\s+and\s+(?:observation\s+|configuration\s+)?(?P<right>[^\s,;]+)",
            question,
            re.I,
        )
        modalities = re.search(
            r"\bdifference\s+between\s+(?P<agg>mean|average)\s+(?:success\s+(?:rate|rates)\s+for\s+)?(?P<left>vision|text.only)\s+(?:agents?\s+)?and\s+(?P<right>vision|text.only)(?:\s+agents?)?",
            question,
            re.I,
        )
        if pair:
            operation = {"highest": "max", "maximum": "max", "lowest": "min", "minimum": "min"}
            left = Operand(filters={"agent_kind": "machine"}, aggregate=operation[pair["l"].lower()])
            right = Operand(filters={"agent_kind": "machine"}, aggregate=operation[pair["r"].lower()])
            cleaned = question[: pair.start()] + " highest " + question[pair.end() :]
        elif ids:
            left_id, right_id = ids["left"].strip("\"'"), ids["right"].rstrip(".?").strip("\"'")
            left = (
                Operand(observation_id=left_id)
                if ids["kind"].lower() == "observation"
                else Operand(filters={"configuration_id": left_id})
            )
            right = (
                Operand(observation_id=right_id)
                if ids["kind"].lower() == "observation"
                else Operand(filters={"configuration_id": right_id})
            )
            cleaned = question[: ids.start()] + " highest " + question[ids.end() :]
        elif modalities:
            left = Operand(
                filters={"modality": "vision" if modalities["left"].lower() == "vision" else "text"},
                aggregate="mean",
            )
            right = Operand(
                filters={"modality": "vision" if modalities["right"].lower() == "vision" else "text"},
                aggregate="mean",
            )
            cleaned = question[: modalities.start()] + " highest " + question[modalities.end() :]
        else:
            return {
                "question": question,
                "kind": "clarify",
                "choices": [],
                "inference": None,
                "interpretation_ms": (perf_counter() - started) * 1000,
                "clarification": "Name two observations or configurations in one study, or ask for the difference between its highest and lowest values.",
            }
        cleaned = re.sub(
            r"\b(?:relative|absolute|percent(?:age)?|change|in\s+percentage\s+points)\b",
            " ",
            cleaned,
            flags=re.I,
        )
    elif not a.get("operation"):
        # Grounds the population through the existing validated compiler; the
        # synthetic ordering word is removed when constructing a range page.
        cleaned += " highest"
    intent = base_interpret(
        cleaned, catalog, provider_factory=provider_factory, scope_choice=scope_choice, _analytical=False
    )
    intent["question"] = question
    if intent["kind"] == "clarify":
        return intent
    if intent["kind"] != "numerical":
        raise ValueError(
            "Value bounds and arithmetic currently require numerical claims without a semantic condition."
        )
    query = intent["request"]["query"]
    metric = next(
        g
        for g in catalog["datasets"][intent["request"]["dataset"]]["groups"]
        if g["scope_id"] == (query["comparison_scope"] or query["reporting_group"])
        and g["scope_type"] == ("comparison" if query["comparison_scope"] else "reporting")
        and g["metric_id"] == query["metric_id"]
    )
    validate_unit_request(question, metric)
    operation = "difference" if is_difference else query["operation"] if a.get("operation") else "range"
    q = AnalyticalQuery.model_validate(
        dict(
            query,
            operation=operation,
            page_size=10,
            bounds=bounds,
            left=left,
            right=right,
            difference_mode="relative_percent" if relative else "absolute",
        )
    )
    intent["request"]["query"] = q.model_dump()
    intent["summary"] = (
        (
            "Subtract the right operand from the left"
            if is_difference
            else "Read an exact page of qualifying values"
            if operation == "range"
            else "Apply the literal value bounds before ranking or aggregation"
        )
        + " in "
        + intent["scope_label"]
        + "."
    )
    intent.update(parser="literal_analytical_v1", interpretation_ms=(perf_counter() - started) * 1000)
    return intent
