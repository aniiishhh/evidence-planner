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
    titled = [pid for pid, paper in papers.items() if len(normalized(paper.get('title', '')).split()) >= 4
              and ' ' + normalized(paper['title']) + ' ' in text]
    if titled:
        return titled
    found = []
    for pid, paper in papers.items():
        name = normalized(paper["short_name"])
        # Short method names can also be ordinary words (Step, Act, ...).
        # Case-folded unit text must not restrict the entire reporting catalog.
        if len(name.split()) == 1 and len(name) <= 5:
            mentions = re.findall(r"\b" + re.escape(paper["short_name"]) + r"\b", question, re.I)
            if not any(m == paper["short_name"] or m.isupper() for m in mentions):
                continue
        token = r"\b" + re.escape(name) + r"\b"
        # A benchmark name alone is not a reporting-paper restriction. Require
        # a possessive, an explicit in/within reference, or a reporting verb.
        if (
            re.search(r"\b(?:in|within)\s+(?:the\s+)?" + token + r"\s+(?:s|paper|study)\b", text)
            or re.search(r"\b(?:in|within)\s+(?:the\s+)?" + re.escape(paper["short_name"]) + r"\s*[,;:]", question, re.I)
            or re.search(r"\b(?:how|why)\s+(?:does|did|is|was)\s+(?:the\s+)?" + token, text)
            or re.search(token + r"\s+s\b", text)
            or re.search(token + r"\s+(?:(?:paper|study|authors|agent|method)\s+)?report(?:s|ed)?\b", text)
        ):
            found.append(pid)
    return found


def multi_paper_hints(question, papers, hinted):
    """A benchmark/reporting-verb match cannot hide an explicit source comparison."""
    text = " " + normalized(question) + " "
    if len(hinted) == 1:
        title = normalized(papers[hinted[0]].get('title', ''))
        prefix = ' ' + normalized(question.split(',', 1)[0]) + ' '
        if (len(title.split()) >= 4 and ' ' + title + ' ' in prefix
                and re.match(r'^\s*(?:in|within)\b', question, re.I)):
            return hinted
    named = [pid for pid, paper in papers.items()
             if " " + normalized(paper["short_name"]) + " " in text]
    named = list(dict.fromkeys([*hinted, *named]))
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
    numerical["properties"]["answer_contract"]["enum"] = ["exact_operation"]
    numerical["properties"]["discovery_scope"]["enum"] = ["selected_sources"]
    numerical["properties"]["regions"]["minItems"] = 1
    other = deepcopy(base)
    other["properties"]["kind"]["enum"] = ["semantic", "hybrid"]
    other["properties"]["answer_contract"]["enum"] = ["explanation", "qualitative_comparison"]
    other["properties"]["discovery_scope"]["enum"] = ["selected_sources", "corpus"]
    # A within-paper SUM/mean is not a cross-paper combine. Make that
    # distinction valid by construction instead of repairing contradictory JSON.
    choices = []
    for branch in (numerical, other):
        single = deepcopy(branch)
        single["properties"]["multi_requests"]["maxItems"] = 0
        single["properties"]["combine"]["enum"] = ["separate"]
        choices.append(single)
        if branch["properties"]["multi_requests"].get("maxItems", 6) >= 2:
            multiple = deepcopy(branch)
            multiple["properties"]["multi_requests"]["minItems"] = 2
            choices.append(multiple)
    return {"anyOf": choices, **({"$defs": definitions} if definitions else {})}
