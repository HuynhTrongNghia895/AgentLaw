import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from agents.Orchestrator import scope_safety_gate


class FakeStore:
    def __init__(self, rows, fail=False):
        self.rows = rows
        self.fail = fail

    def search(self, query, **kwargs):
        if self.fail:
            raise RuntimeError("index missing")
        return self.rows


def test_clear_ood_keeps_ood_without_probe():
    plan = {"scope": "OUT_OF_DOMAIN", "intents": [{
        "intent_id": "i1", "scope": "OUT_OF_DOMAIN",
        "resolved_query": "dự báo thời tiết hôm nay",
        "anchor_candidates": {},
    }]}
    # No legal signal -> not suspicious -> keep OOD, no probe.
    store = FakeStore([])
    result = scope_safety_gate(plan, store)
    verdict = result["intents"][0]
    assert verdict["scope"] == "OUT_OF_DOMAIN"
    assert verdict["verdict"] == "NO_COUNTER_EVIDENCE"
    assert verdict["scope_source"] == "planner"


def test_suspicious_ood_with_counter_evidence_rejects_ood():
    plan = {"intents": [{
        "intent_id": "i1", "scope": "OUT_OF_DOMAIN",
        "resolved_query": "Điều 4 về thuế GTGT",
        "anchor_candidates": {"articles": ["4"]},
    }]}
    result = scope_safety_gate(plan, FakeStore([{"storage_id": "x"}]))
    verdict = result["intents"][0]
    assert verdict["verdict"] == "COUNTER_EVIDENCE_FOUND"
    assert verdict["scope"] == "IN_DOMAIN"
    assert verdict["scope_source"] == "counter_evidence"


def test_suspicious_ood_empty_probe_becomes_unknown():
    plan = {"intents": [{
        "intent_id": "i1", "scope": "OUT_OF_DOMAIN",
        "resolved_query": "Đề cương quy định về hiệu lực của văn bản",
        "anchor_candidates": {"document_names": ["văn bản A"]},
    }]}
    result = scope_safety_gate(plan, FakeStore([]))
    verdict = result["intents"][0]
    assert verdict["verdict"] == "NO_COUNTER_EVIDENCE"
    assert verdict["scope"] == "UNKNOWN"
    assert verdict["ood_verified_independently"] is False
    assert verdict["clarification_required"] is True


def test_probe_error_is_not_ood_evidence():
    plan = {"intents": [{
        "intent_id": "i1", "scope": "OUT_OF_DOMAIN",
        "resolved_query": "Điều 4 về thuế GTGT",
        "anchor_candidates": {"articles": ["4"]},
    }]}
    result = scope_safety_gate(plan, FakeStore([], fail=True))
    verdict = result["intents"][0]
    assert verdict["verdict"] == "RETRIEVAL_ERROR"
    assert verdict["scope"] != "OUT_OF_DOMAIN"


def test_per_intent_independence():
    plan = {"intents": [
        {"intent_id": "a", "scope": "OUT_OF_DOMAIN", "resolved_query": "Điều 4 thuế GTGT",
         "anchor_candidates": {"articles": ["4"]}},
        {"intent_id": "b", "scope": "IN_DOMAIN", "resolved_query": "đăng ký doanh nghiệp",
         "anchor_candidates": {}},
    ]}
    result = scope_safety_gate(plan, FakeStore([{"storage_id": "x"}]))
    by_id = {item["intent_id"]: item for item in result["intents"]}
    assert by_id["a"]["scope"] == "IN_DOMAIN"
    assert by_id["b"]["scope"] == "IN_DOMAIN"
    assert by_id["b"]["verdict"] == "NOT_OOD"
