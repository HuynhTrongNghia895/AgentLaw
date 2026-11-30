import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from agents.Orchestrator import scope_safety_gate


class FakeStore:
    def __init__(self, rows, fail=False):
        self.rows = rows
        self.fail = fail
        self.calls = 0

    def search(self, query, **kwargs):
        self.calls += 1
        if self.fail:
            raise RuntimeError("index missing")
        return self.rows


def _plan(intent):
    return {"intents": [intent]}


def test_single_weak_hit_is_not_confirmed_in_domain():
    store = FakeStore([{"storage_id": "x"}])
    result = scope_safety_gate(_plan({
        "intent_id": "i1", "scope": "UNKNOWN", "resolved_query": "quy định thuế",
        "anchor_candidates": {},
    }), store)
    verdict = result["intents"][0]
    assert verdict["scope_verdict"] != "CONFIRMED_IN_DOMAIN"
    assert verdict["scope_verdict"] in {"LIKELY_IN_DOMAIN", "UNRESOLVED", "UNKNOWN"}
    assert "anchor_verified" not in verdict
    assert "node_ids" not in verdict
    assert "route" not in verdict
    assert "execution_eligible" not in verdict


def test_contradictory_signals_abstain_unresolved():
    result = scope_safety_gate(_plan({
        "intent_id": "i1", "scope": "UNKNOWN", "resolved_query": "Điều 4 thuế GTGT",
        "anchor_candidates": {"documents": [{"number": "missing"}], "provisions": [{"article": "4"}]},
    }), FakeStore([{"storage_id": "x", "provenance": None}]))
    assert result["intents"][0]["scope_verdict"] == "UNRESOLVED"


def test_probe_exception_is_probe_failed_not_ood():
    store = FakeStore([], fail=True)
    result = scope_safety_gate(_plan({
        "intent_id": "i1", "scope": "UNKNOWN", "resolved_query": "Điều 4 thuế GTGT",
        "anchor_candidates": {"provisions": [{"article": "4"}]},
    }), store)
    verdict = result["intents"][0]
    assert verdict["scope_verdict"] == "PROBE_FAILED"
    assert verdict["scope"] != "OUT_OF_DOMAIN"


def test_missing_scope_is_not_probed_and_is_unknown():
    store = FakeStore([{"storage_id": "x"}])
    result = scope_safety_gate(_plan({
        "intent_id": "i1", "resolved_query": "Điều 4 thuế GTGT",
        "anchor_candidates": {"provisions": [{"article": "4"}]},
    }), store)
    verdict = result["intents"][0]
    assert verdict["scope"] is None
    assert verdict["scope_verdict"] == "UNKNOWN"
    assert store.calls == 0
