"""Bound source catalogs by explicit reporting-paper references, not answer labels."""

import re
from copy import deepcopy


def bound_attributes(catalog):
    """Offer executable ownership predicates, not unbound descriptive phrases.

    Unbound prose stays available as source context; it cannot filter a row
    population. False is a known state and must remain distinguishable from None.
    """
    return {aid: a for aid, a in getattr(catalog, "attributes", {}).items()
            if any(state is not None for state in catalog.attribute_states.get(aid, {}).values())}


def normalized(text):
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


def reporting_papers(question, papers):
    text = " " + normalized(question) + " "
    found = []
    for pid, paper in papers.items():
        name = normalized(paper["short_name"])
        token = r"\b" + re.escape(name) + r"\b"
        # A benchmark name alone is not a reporting-paper restriction. Require
        # a possessive, an explicit in/within reference, or a reporting verb.
        if (
            re.search(r"\b(?:in|within)\s+(?:the\s+)?" + token, text)
            or re.search(token + r"\s+s\b", text)
            or re.search(token + r"[^?]{0,64}\breport(?:s|ed)?\b", text)
        ):
            found.append(pid)
    return found


def schema(base, regions, attribute_ids):
    base = deepcopy(base)
    base["properties"]["paper_ids"]["items"]["enum"] = sorted({r["paper"] for r in regions.values()})
    base["properties"]["regions"]["items"]["enum"] = sorted(regions)
    if attribute_ids:
        base["properties"]["attribute_ids"]["items"]["enum"] = sorted(attribute_ids)
    else:
        base["properties"]["attribute_ids"]["maxItems"] = 0
    numerical = deepcopy(base)
    numerical["properties"]["kind"]["enum"] = ["numerical"]
    numerical["properties"]["regions"]["minItems"] = 1
    other = deepcopy(base)
    other["properties"]["kind"]["enum"] = ["semantic", "hybrid"]
    return {"anyOf": [numerical, other]}
