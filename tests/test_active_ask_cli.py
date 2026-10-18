import json
import sys
from types import SimpleNamespace

import pytest

from evidence_planner.cli import main


def test_default_ask_uses_active_engine_and_closes_resources(monkeypatch, capsys):
    events = []

    class API:
        def __init__(self, root, **kwargs):
            events.append(("open", kwargs))

        def run(self, request):
            events.append(("run", request))
            return {
                "status": "ok",
                "selected": "N_POST",
                "answer": {"sentences": [{"text": "A source-bound answer."}], "limitations": []},
            }

        def close(self):
            events.append(("close", None))

    monkeypatch.setitem(
        sys.modules, "evidence_planner.revamp.grounded_runtime", SimpleNamespace(EvidenceAPI=API)
    )
    monkeypatch.setattr(
        sys, "argv", ["evidence", "ask", "What is reported?", "--descriptor", "mock.json", "--json"]
    )
    main()
    assert json.loads(capsys.readouterr().out)["selected"] == "N_POST"
    assert events == [
        ("open", {"descriptor_path": "mock.json"}),
        ("run", {"question": "What is reported?", "synthesize": True}),
        ("close", None),
    ]


def test_active_ask_rejects_silently_ignored_legacy_options(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["evidence", "ask", "A question", "--index", "old-index"])
    with pytest.raises(SystemExit) as e:
        main()
    assert e.value.code == 2
