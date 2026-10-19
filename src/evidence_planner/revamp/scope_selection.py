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


def multi_paper_hints(question, papers, hinted):
    """A benchmark/reporting-verb match cannot hide an explicit source comparison."""
    text = " " + normalized(question) + " "
    named = [pid for pid, paper in papers.items()
             if " " + normalized(paper["short_name"]) + " " in text]
    if len(named) < 2 or not re.search(r"\b(compare|across|between|both|separate|respectively)\b", question, re.I):
        return hinted
    # Preserve an explicit single reporting-paper introduction in child queries.
    prefix = question.split(",", 1)[0]
    prefix_names = [pid for pid in named if " " + normalized(papers[pid]["short_name"]) + " "
                    in " " + normalized(prefix) + " "]
    if re.match(r"^\s*(?:in|within)\b", question, re.I) and len(prefix_names) == 1:
        return hinted
    # A named benchmark after "on" is not an additional reporting source.
    sources = [pid for pid in named if pid in hinted or not re.search(
        r"\bon\s+" + re.escape(normalized(papers[pid]["short_name"])) + r"\b", text)]
    return sources if len(sources) >= 2 else hinted


def schema(base, regions, attribute_ids):
    base = deepcopy(base)
    definitions = base.pop("$defs", {})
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
    return {"anyOf": [numerical, other], **({"$defs": definitions} if definitions else {})}
