from collections import OrderedDict
from types import SimpleNamespace

import pytest

from evidence_planner.revamp.logical import RetrievalQuery
from evidence_planner.revamp.resources import EvidenceResources
from evidence_planner.revamp.source_context import SourceContext


def test_query_embedding_is_reused_between_catalog_and_answer_retrieval():
    calls = []
    def embedder(question, contract, anchor):
        calls.append(question)
        return [len(question)], {"provider_replayed": False}
    api = SimpleNamespace(query_embeddings=OrderedDict(), embedder=embedder,
                          manifest={"embedding_contract": {}}, anchor=None)
    first = EvidenceResources.question_embedding(api, "question")
    second = EvidenceResources.question_embedding(api, "question")
    assert first[0] == second[0] and calls == ["question"]
    assert not first[1]["resident_reused"] and second[1]["resident_reused"]


def context_fixture():
    records = [
        {"id": "source_text:a:detail", "paper_id": "a", "kind": "source_text",
         "data": {"text": "Observation options include a compact view and a complete view.", "section_path": ["Methods"]}},
        {"id": "source_text:b:other", "paper_id": "b", "kind": "source_text",
         "data": {"text": "Observation options in another paper are different.", "section_path": ["Methods"]}},
    ]
    entries = {r["id"]: r for r in records}
    api = SimpleNamespace(native=SimpleNamespace(source_context=SourceContext(records), regions={}),
                          store=SimpleNamespace(get=entries.__getitem__),
                          source=lambda record, reads: {"paper_id": record["paper_id"]})
    query = RetrievalQuery(question="Which observation options exist?", kind="semantic", paper_ids=("a",), labels=("passage",))
    return api, query, entries


def test_answer_context_materializes_literal_spans_from_only_the_selected_paper():
    api, query, _ = context_fixture()
    result = {"evidence": []}
    info = EvidenceResources.explanatory_context(api, query.question, query, result)
    assert info["selected_spans"] == 1 and info["characters"] <= 12000
    evidence = result["evidence"][0]
    assert evidence["source"]["paper_id"] == "a"
    assert evidence["source_record_id"] == "source_text:a:detail"
    assert evidence["text"] == "Observation options include a compact view and a complete view."


def test_stale_literal_source_text_is_rejected_before_answer_writing():
    api, query, entries = context_fixture()
    entries["source_text:a:detail"]["data"]["text"] = "Changed source."
    with pytest.raises(ValueError, match="pinned source span"):
        EvidenceResources.explanatory_context(api, query.question, query, {"evidence": []})
