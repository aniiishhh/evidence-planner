"""Preserve selected sources without excluding their explanatory paper passages."""

import re
from collections import defaultdict

from evidence_planner.revamp.logical import RetrievalQuery

PASSAGE_LIMIT = 6


def lexical_candidates(index, question, papers, captions, *, focused_query=""):
    """Keep evidence for each question clause, not just its dominant topic."""
    from evidence_planner.revamp.source_context import terms

    clauses = re.split(r"(?:,\s*|\s+)(?:and|also)\s+(?=(?:how|what|which|why|whether)\b)",
                       question, maxsplit=3, flags=re.I)
    queries = clauses if len(clauses) > 1 else []
    queries = [*([focused_query] if focused_query else []), *queries, question]
    query_terms = set(terms(question))
    useful_captions = sorted(dict.fromkeys(captions),
                            key=lambda text: -len(query_terms.intersection(terms(text))))[:2]
    queries.extend(text[:700] for text in useful_captions if text)
    scores, spans, seeds = defaultdict(float), {}, []
    for text in queries:
        found = index.search(text, papers, limit=8, max_chars=12000)
        if found:
            seeds.append(found[0]["id"])
        for rank, span in enumerate(found):
            spans[span["id"]] = span
            scores[span["id"]] += 1 / (60 + rank)
    ranked = sorted(spans, key=lambda key: (-scores[key], key))
    return [spans[key] for key in dict.fromkeys([*seeds, *ranked])][:12]


def explanation_stages(query: RetrievalQuery, region_papers):
    """Add bounded prose access for scoped explanations and linked evidence.

    A figure selection restricts figure retrieval, but its crop is not the whole
    method section. Passage retrieval stays within the selected reporting papers.
    Hybrid passage retrieval keeps the hybrid contract so only measurements
    linked to those passages' source regions are joined.
    """
    if (
        query.kind not in {"semantic", "hybrid"}
        or query.retrieval_purpose != "explanation"
        or "passage" not in query.labels
    ):
        return [query]
    selected_papers = {region_papers[rid] for rid in query.region_ids}
    if query.paper_ids and selected_papers - set(query.paper_ids):
        raise ValueError("Selected evidence regions conflict with the reporting-paper scope")

    # Region-free requests already search their full paper/corpus in one pass.
    # A second pass is useful only when selected evidence regions could crowd
    # prose out of the original top-k.
    if not query.region_ids:
        return [query]

    passages = query.model_copy(update={
        "paper_ids": query.paper_ids or tuple(sorted(selected_papers)),
        "labels": ("passage",),
        "region_ids": (),
        "limit": min(query.limit, PASSAGE_LIMIT),
    })
    if query.labels == ("passage",) and query.kind == "semantic":
        return [passages]
    return [query, passages]


def stage_label(operation):
    if not isinstance(operation, RetrievalQuery):
        return operation.label
    if operation.labels == ("passage",):
        return "Explanatory passages"
    return "Selected source evidence" if operation.region_ids else "Evidence retrieval"
