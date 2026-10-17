"""Unit and integration tests for evidence units and mixed-evidence answering."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from evidence_planner.answering import MixedEvidenceAnswerer, resolve_paper_ids
from evidence_planner.evidence_units import (
    printed_label,
    referenced_labels,
    serialize_grid,
    unit_records,
)
from evidence_planner.server import AnswerRequest, ExperimentAPI


def test_printed_label_and_referenced_labels():
    assert printed_label("Table 2: Main task success rates.") == ("table", "Table 2")
    assert printed_label("TABLE IV: Ablation results") == ("table", "Table IV")
    assert printed_label("Figure 3. Visual comparison of agents") == ("figure", "Figure 3")
    assert printed_label("Fig. 1a: System overview") == ("figure", "Figure 1a")
    assert printed_label("Not a label caption") == (None, None)

    q = "In Table 2 of WebArena and Figure 3, compare the scores from Table 2."
    labels = referenced_labels(q)
    assert labels == ["table 2", "figure 3"]


def test_serialize_grid():
    grid = [
        [{"text": "Method"}, {"text": "Accuracy"}, {"text": "Accuracy"}],
        [{"text": "Agent-A"}, {"text": "85.2"}, {"text": "85.2"}],
        [{"text": ""}, {"text": ""}, {"text": ""}],
    ]
    serialized = serialize_grid(grid)
    lines = serialized.splitlines()
    assert len(lines) == 2
    assert lines[0] == "Method | Accuracy | Accuracy"
    assert lines[1] == "Agent-A | 85.2 | 85.2"


def test_unit_records_creation():
    root = Path.cwd()
    extractions = json.loads((root / "artifacts/extraction-corpus.json").read_text())
    manifest = json.loads((root / "data/corpus/manifest.json").read_text())
    papers = {p["paper_id"]: p for p in manifest["papers"]}

    # Extract units for first 2 papers without reading PDF for speed
    units = unit_records(extractions[:2], papers, root=root, read_pdf=False)
    assert len(units) > 0
    u = units[0]
    assert "id" in u
    assert "paper_id" in u
    assert "label" in u
    assert "detection_kind" in u
    assert "content" in u
    assert "body" in u
    assert "sha256" in u


def test_resolve_paper_ids():
    papers = {
        "2307.13854v4": {"paper_id": "2307.13854v4", "title": "WebArena: A Realistic Web Environment"},
        "2510.11221v1": {"paper_id": "2510.11221v1", "title": "WebRouter: Query-specific Router"},
        "2601.07262v3": {"paper_id": "2601.07262v3", "title": "ColorBrowserAgent: Complex Long-Horizon Browser Agent"},
    }

    # Match by known acronym
    assert resolve_paper_ids("What is the top score in WebArena?", papers) == ["2307.13854v4"]
    # Match by title keyword
    assert resolve_paper_ids("Compare routers in WebRouter Table 1", papers) == ["2510.11221v1"]
    # Match by direct arXiv ID
    assert resolve_paper_ids("Check results in 2601.07262v3", papers) == ["2601.07262v3"]
    # Multiple papers
    both = resolve_paper_ids("Compare WebArena with WebRouter performance", papers)
    assert set(both) == {"2307.13854v4", "2510.11221v1"}


def test_mixed_evidence_answerer_retrieval():
    root = Path.cwd()
    units_report = root / "artifacts/evidence-units-corpus.json"
    text_report = root / "artifacts/semantic-corpus.json"
    manifest_path = root / "data/corpus/manifest.json"

    if not (units_report.exists() and text_report.exists() and manifest_path.exists()):
        pytest.skip("Corpus indexes not built")

    papers = {p["paper_id"]: p for p in json.loads(manifest_path.read_text())["papers"]}
    answerer = MixedEvidenceAnswerer(
        json.loads(text_report.read_text())["index"],
        json.loads(units_report.read_text())["index"],
        papers,
        root=root,
    )
    try:
        # Mock api.embed to return a zero vector of dimension 2560 without network call
        mock_api = MagicMock()
        mock_api.embed.return_value = (np.ones((1, 2560), dtype="float32"), {"elapsed_ms": 1.0})

        retrieval = answerer.retrieve(
            "What is reported in Table 1 of WebRouter?",
            paper_ids=["2510.11221v1"],
            api=mock_api,
        )
        assert "2510.11221v1" in retrieval["paper_ids"]
        assert "table 1" in retrieval["referenced_labels"]
        # Must have found Table 1 via exact label lookup
        assert len(retrieval["units"]) > 0
        table1 = next(
            (u for u in retrieval["units"] if (u.get("printed_label") or "").lower() == "table 1"),
            None,
        )
        assert table1 is not None
        assert table1["paper_id"] == "2510.11221v1"
    finally:
        answerer.close()


def test_server_answer_endpoint_contract():
    req = AnswerRequest(question="What is the success rate in WebArena Table 2?")
    assert req.question == "What is the success rate in WebArena Table 2?"
    assert req.paper_ids is None

    # Invalid empty question
    with pytest.raises(Exception):
        AnswerRequest(question="")

    # ExperimentAPI without answerer raises clear error
    api = ExperimentAPI({}, None, Path.cwd())
    with pytest.raises(ValueError, match="Mixed-evidence answering is unavailable"):
        api.answer({"question": "Test query"})
