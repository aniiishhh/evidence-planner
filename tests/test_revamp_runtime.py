"""M7 dispatcher contracts on the actual local pilot; no QA answer references."""

import json
import threading
from decimal import Decimal
from http.server import ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from evidence_planner.revamp.query import Intent, Query, simple_intent, translate
from evidence_planner.revamp.runtime import PilotAPI
from evidence_planner.server import make_handler

ROOT = Path(__file__).resolve().parents[1]
PAPER = "2602.14296v1"


@pytest.fixture(scope="module")
def api():
    descriptor = ROOT / "data/revamp/searchable-pilot-v1/manifest.json"
    if not descriptor.exists() or not (ROOT / json.loads(descriptor.read_text())["path"]).exists():
        pytest.skip("Published local three-paper resources required")
    runtime = PilotAPI(ROOT, verify=False)
    runtime.cost_model = None  # These assertions describe the initial uncalibrated eligibility model.
    yield runtime
    runtime.close()


def cost_group(api):
    return next(
        g for g in api.groups.values() if g["paper_id"] == PAPER and g["header"] == "Cost Per Trajectory"
    )


def intent(api, **overrides):
    data = dict(
        kind="numerical",
        paper_ids=[PAPER],
        labels=[],
        group_ids=[cost_group(api)["id"]],
        operation="min",
        direction="lower",
        row_contains="",
        lower="",
        upper="",
        lower_inclusive=True,
        upper_inclusive=True,
        limit=1,
        requirements=[],
        unresolved=[],
    )
    return Intent(**(data | overrides))


def request(api, monkeypatch, **overrides):
    monkeypatch.setattr(
        api, "translator", lambda *args: (intent(api, **overrides), {"test_translation": True})
    )
    return {
        "question": "What is the lowest cost per trajectory reported in AutoWebWorld?",
        "measure_alternatives": True,
    }


def test_dispatch_numerical_matches_independent_decimal_scan(api, monkeypatch):
    req = request(api, monkeypatch)
    monkeypatch.setattr(api, "embedder", lambda *args: pytest.fail("Numerical access must not embed"))
    result = api.run(req)
    group = cost_group(api)
    oracle = sorted(
        (
            r
            for r in api.store.records("measurement")
            if r["data"].get("source_numeric_eligible") and r["data"].get("group_id") == group["id"]
        ),
        key=lambda r: (Decimal(r["data"]["value"]["raw_decimal"]), r["id"]),
    )[0]
    assert result["status"] == "ok"
    assert result["result"]["signature"]["measurements"] == [oracle["id"]]
    assert {a["plan"] for a in result["alternatives"]} == {"N_SCAN", "N_POST"}
    assert result["selected"] == "N_ORDER"
    assert result["result"]["work"]["ordered_entries"] == 1
    assert result["result"]["measurements"][0]["source_words"]


def test_reporting_paper_never_becomes_row_filter(api):
    resolved = simple_intent(
        "What is the lowest cost per trajectory reported in AutoWebWorld?",
        api.papers,
        list(api.groups.values()),
    )
    assert resolved.operation == "min" and resolved.row_contains == ""
    assert resolved.group_ids == [cost_group(api)["id"]]
    top = simple_intent(
        "List the bottom 3 cost per trajectory reported in AutoWebWorld?",
        api.papers,
        list(api.groups.values()),
    )
    assert top.operation == "top_k" and top.direction == "lower" and top.limit == 3
    conditional = simple_intent(
        "What is the highest overall success rate using reusable tools reported in WebVoyager?",
        api.papers,
        list(api.groups.values()),
    )
    assert conditional is None  # Cannot silently discard the capability condition.
    ambiguous = simple_intent(
        "What is the best score reported in WALT?", api.papers, list(api.groups.values())
    )
    assert len(ambiguous.group_ids) > 1
    combined = simple_intent(
        "Find diagrams and tables in AutoWebWorld.", api.papers, list(api.groups.values())
    )
    assert set(combined.labels) == {"figure", "table_row"}


@pytest.mark.parametrize("malformed", [False, True])
def test_model_column_aliases_and_invalid_output_are_bounded(api, malformed):
    calls = []

    class Provider:
        def __init__(self, **kwargs):
            pass

        def close(self):
            calls.append("close")

        def chat(self, messages, **kwargs):
            calls.append("chat")
            assert kwargs["schema"]["properties"]["group_ids"]["items"]["enum"][0] == "c0"
            payload = intent(api).model_dump() | {"group_ids": ["c0"]}
            return {
                "replayed": False,
                "response": {
                    "choices": [{"message": {"content": '{"kind":' if malformed else json.dumps(payload)}}]
                },
            }

    proposal, provenance = translate(
        "Which source column describes cost per trajectory in AutoWebWorld?",
        api.papers,
        list(api.groups.values()),
        provider_factory=Provider,
    )
    assert calls == ["chat", "close"]
    if malformed:
        assert proposal.kind == "unsupported" and proposal.unresolved
        assert provenance["validation"] == "model_output_rejected"
    else:
        assert proposal.group_ids == [next(g["id"] for g in api.groups.values() if g["paper_id"] == PAPER)]


@pytest.mark.parametrize(
    "operation,direction,lower,upper,limit",
    [
        ("top_k", "lower", "", "", 3),
        ("max", "higher", "", "", 1),
        ("lookup", "higher", "0.02", "2", 5),
        ("top_k", "lower", "100000", "", 3),
    ],
)
def test_numeric_alternatives_order_bounds_empty(api, operation, direction, lower, upper, limit):
    q = Query(
        question="internal operator verification",
        kind="numerical",
        paper_ids=(PAPER,),
        group_id=cost_group(api)["id"],
        operation=operation,
        direction=direction,
        lower=lower,
        upper=upper,
        lower_inclusive=False,
        limit=limit,
    )
    outputs = [api.execute(q, p["id"]) for p in api.plans(q) if p["eligible"]]
    assert all(r["signature"] == outputs[0]["signature"] for r in outputs)
    assert all(Decimal(n["value"]) > Decimal(lower) for n in outputs[0]["measurements"]) if lower else True


def test_literal_row_filter_disables_covering_path(api):
    q = Query(
        question="internal operator verification",
        kind="numerical",
        paper_ids=(PAPER,),
        group_id=cost_group(api)["id"],
        operation="lookup",
        row_contains="AutoWebWorld",
    )
    plans = api.plans(q)
    assert not next(p for p in plans if p["id"] == "N_ORDER")["eligible"]
    assert api.execute(q, "N_SCAN")["signature"] == api.execute(q, "N_POST")["signature"]


@pytest.mark.parametrize("scoped", [True, False])
def test_vector_routes_agree_and_costs_respond_to_scope(api, scoped):
    q = Query(
        question="internal operator verification",
        kind="semantic",
        paper_ids=(PAPER,) if scoped else (),
        group_id=None,
        operation="evidence",
        limit=5,
    )
    vector = api.vectors.vectors[0]
    plans = api.plans(q)
    outputs = [api.execute(q, p["id"], vector) for p in plans]
    assert outputs[0]["signature"] == outputs[1]["signature"]
    chosen = min(plans, key=lambda p: p["estimated_cost_units"])["id"]
    assert chosen == ("P05" if scoped else "P06")
    if scoped:
        assert all(e["source"]["paper_id"] == PAPER for e in outputs[0]["evidence"])


def test_hybrid_real_source_graph_join_agrees(api):
    record = next(
        r
        for r in api.vectors.records
        if r["label"] == "passage" and "Table 2. Total cost for different stages." in r["content"]
    )
    vector = api.vectors.vectors[api.vectors.positions[record["id"]]]
    q = Query(
        question="internal operator verification",
        kind="hybrid",
        paper_ids=(PAPER,),
        group_id=None,
        labels=("passage",),
        operation="evidence",
        limit=1,
    )
    outputs = [api.execute(q, p["id"], vector) for p in api.plans(q)]
    assert all(r["signature"] == outputs[0]["signature"] for r in outputs)
    assert outputs[0]["measurements"]
    assert all(n["source"]["region_id"] == "region:2602.14296v1-table-1" for n in outputs[0]["measurements"])


def test_ambiguous_or_unresolved_request_never_executes(api, monkeypatch):
    req = request(
        api, monkeypatch, group_ids=[g["id"] for g in api.groups.values() if g["paper_id"] == PAPER]
    )
    monkeypatch.setattr(api, "execute", lambda *args: pytest.fail("Must clarify before execution"))
    result = api.run(req)
    assert result["status"] == "clarification" and len(result["options"]) > 1
    req = request(api, monkeypatch, unresolved=["Human-only evaluation is not verified for this column"])
    assert api.run(req)["status"] == "clarification"


def test_unrequested_scope_filter_and_choice_rejected(api, monkeypatch):
    req = request(api, monkeypatch, row_contains="Imaginary agent")
    with pytest.raises(ValueError, match="literal"):
        api.run(req)
    req = request(api, monkeypatch)
    with pytest.raises(ValueError, match="choice"):
        api.run(req | {"choice": "unrelated-column"})
    with pytest.raises(ValueError, match="boolean"):
        api.run(req | {"measure_alternatives": "false"})


def test_unsupported_aggregation_does_not_call_model(api, monkeypatch):
    monkeypatch.setattr(
        api, "translator", lambda *args: pytest.fail("Unsupported operation should stop early")
    )
    assert api.run({"question": "What is the weighted mean of the scores?"})["status"] == "unsupported"


def test_same_origin_http_dispatch_and_source_crop(api, monkeypatch):
    req = request(api, monkeypatch)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(api))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}") as client:
            assert client.get("/").status_code == 200
            assert client.get("/api/catalog").json()["runtime"] == "revamp_M7"
            response = client.post("/api/run", json=req)
            assert response.status_code == 200
            source = response.json()["result"]["measurements"][0]["source"]
            crop = client.get(source["crop_url"])
            assert crop.status_code == 200 and crop.content.startswith(b"\x89PNG")
            assert (
                client.post("/api/run", json=req, headers={"Origin": "https://example.com"}).status_code
                == 403
            )
            assert (
                client.get("/api/crop", params={"dataset": "legacy", "id": "../../.env"}).status_code == 404
            )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize(
    "wording", ["mean cost per trajectory", "mean of cost per trajectory", "sum of cost per trajectory"]
)
def test_ordinary_aggregate_wording(api, wording):
    proposal = simple_intent(
        f"What is the {wording} reported in AutoWebWorld?", api.papers, list(api.groups.values())
    )
    assert proposal.kind == "numerical"
    assert proposal.operation == ("sum" if wording.startswith("sum") else "mean")
    assert proposal.row_contains == ""


def test_irrelevant_distinct_projection_does_not_break_minimum(api, monkeypatch):
    req = request(api, monkeypatch, distinct_field="unused metric name")
    result = api.run(req)
    assert result["status"] == "ok"
    assert result["query"]["distinct_field"] == "value"
