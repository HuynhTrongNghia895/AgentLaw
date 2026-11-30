import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from agents.Orchestrator import Orchestrator


class _Kg:
    def __init__(self, rows, node_exists=True, lookup_error=False):
        self.rows = rows
        self.node_exists = node_exists
        self.lookup_error = lookup_error

    def registry(self):
        return {"59/2020/QH14": {"ten_van_ban": "Luật Doanh nghiệp"}}

    def resolve_anchor(self, candidates):
        if not candidates.get("documents") or not candidates.get("provisions"):
            return {"verified": False, "node_ids": [], "primary_evidence": [], "reason": "anchor_missing_or_incomplete"}
        node_ids = [str(row.get("node_id")) for row in self.rows if isinstance(row, dict) and row.get("node_id")]
        return {
            "verified": bool(node_ids),
            "node_ids": node_ids,
            "primary_evidence": [{"node_id": node_id, "text": "evidence"} for node_id in node_ids],
            "reason": "resolved" if node_ids else "anchor_node_not_found",
        }

    def node(self, node_id):
        return {"node_id": node_id} if self.node_exists else None

    def lookup(self, node_ids):
        if self.lookup_error:
            raise RuntimeError("KG unavailable")
        return self.rows


class _Legal:
    def __init__(self, rows, node_exists=True, lookup_error=False):
        self.kg = _Kg(rows, node_exists=node_exists, lookup_error=lookup_error)
        self.store = None


def _orchestrator(rows, **kwargs):
    orch = Orchestrator.__new__(Orchestrator)
    orch.legal = _Legal(rows, **kwargs)
    return orch


def _intent(**overrides):
    value = {
        "intent_id": "i1",
        "scope": "IN_DOMAIN",
        "query_status": "READY",
        "needs_clarification": False,
        "anchor_candidates": {
            "documents": [{"number": "59/2020/QH14"}],
            "provisions": [{"article": "4"}],
        },
    }
    value.update(overrides)
    return value


def test_missing_scope_is_ineligible_without_verification_or_lane():
    orch = _orchestrator([])
    calls = []
    orch.verify_anchor = lambda intent: calls.append("verify")
    orch.choose_lane = lambda intent, verification: calls.append("lane")
    output = {"scope": "IN_DOMAIN", "intents": [_intent(scope=None)]}
    safety = {"intents": [{"intent_id": "i1", "scope": None, "scope_verdict": "UNKNOWN"}]}

    result = orch.execute_plan(output, safety)

    assert result[0]["execution_eligible"] is False
    assert result[0]["eligibility_reason"] == "intent_scope_missing"
    assert calls == []


def test_unresolved_or_failed_safety_verdict_blocks_verification():
    orch = _orchestrator([])
    for verdict, reason in (
        ("UNRESOLVED", "safety_verdict_unresolved"),
        ("PROBE_FAILED", "safety_verdict_probe_failed"),
        ("UNKNOWN", "safety_verdict_unknown"),
    ):
        intent = _intent(intent_id=f"probe-{verdict.lower()}")
        result = orch.merge_execution_eligibility(
            {"intents": [intent]},
            {"intents": [{"intent_id": intent["intent_id"], "scope_verdict": verdict}]},
        )[0]
        assert result["execution_eligible"] is False, verdict
        assert result["eligibility_reason"] == reason, verdict
        assert result["execution_status"] == "SAFETY_UNRESOLVED", verdict


def test_verified_anchor_with_kg_node_fast_tracks():
    orch = _orchestrator([{"node_id": "59_2020_QH14_D4"}])
    intent = _intent()
    verification = orch.verify_anchor(intent)

    result = orch.choose_lane(intent, verification)

    assert result["route"] == "fast_track"
    assert result["reason"] == "verified_anchor_and_kg_node"


def test_verified_anchor_with_empty_kg_falls_back_to_retrieval():
    orch = _orchestrator([])
    intent = _intent()
    verification = {"verified": True, "node_ids": ["59_2020_QH14_D4"], "reason": "verified", "checks": []}

    result = orch.choose_lane(intent, verification)

    assert result["route"] == "retrieval"
    assert result["reason"] == "verified_anchor_but_kg_empty_fallback"


def test_missing_anchor_falls_back_to_retrieval():
    orch = _orchestrator([])
    intent = _intent(anchor_candidates={})

    verification = orch.verify_anchor(intent)
    lane = orch.choose_lane(intent, verification)

    assert verification["reason"] == "no_exact_target_for_intent"
    assert lane["route"] == "retrieval"


def test_mixed_intents_are_isolated():
    orch = _orchestrator([{"node_id": "59_2020_QH14_D4"}])
    legal = _intent(intent_id="legal")
    ood = _intent(intent_id="ood", scope="OUT_OF_DOMAIN")
    output = {"scope": "IN_DOMAIN", "intents": [legal, ood]}
    safety = {"intents": [
        {"intent_id": "legal", "scope": "IN_DOMAIN", "scope_verdict": "CONFIRMED_IN_DOMAIN"},
        {"intent_id": "ood", "scope": "OUT_OF_DOMAIN", "scope_verdict": "CONFIRMED_OUT_OF_DOMAIN"},
    ]}

    results = orch.execute_plan(output, safety)
    by_id = {item["intent_id"]: item for item in results}

    assert by_id["legal"]["execution_eligible"] is True
    assert by_id["legal"]["lane_decision"]["route"] == "fast_track"
    assert by_id["ood"]["execution_eligible"] is False
    assert "lane_decision" not in by_id["ood"]


def test_retrieval_per_intent_preserves_query_and_counts():
    from agents.LegalRetrieval import LegalRetrievalAgent

    class Store:
        def search(self, query, **kwargs):
            assert query == "resolved question"
            return [{"storage_id": "n1", "text": "evidence", "metadata": {"document_number":"59/2020/QH14","article_number":"4","record_type":"article"}}]

    payload = {
        "intent_id": "i1", "original_query": "original question", "resolved_query": "resolved question",
        "domain": "tax", "intent_type": "rule", "subject": "x", "object": "y",
        "scope": "IN_DOMAIN", "query_status": "READY", "anchor_candidates": {},
        "safety_verdict": "CONFIRMED_IN_DOMAIN", "execution_eligibility": True,
        "anchor_verification": {"node_ids": []}, "lane_decision": {"route": "retrieval"},
        "query_time": "2025-01-01",
    }
    from agents.KgAccess import KgAccess
    result = LegalRetrievalAgent(store=Store(),kg=KgAccess(use_neo4j=False),use_graphiti=False,rerank_fn=lambda q,h:[{**r,"score":0.95} for r in h]).answer(canonical_payloads=[payload])
    record = result.metadata["per_intent"][0]
    assert record["query"] == "resolved question"
    assert record["original_query"] == "original question"
    assert record["resolved_query"] == "resolved question"
    assert record["sub_query"] == "resolved question"
    assert record["evidence_count"] == 1
    assert record["node_ids"] == ["59_2020_QH14_D4"]


def test_legacy_fields_do_not_promote_ineligible_intent():
    orch = _orchestrator([])
    intent = _intent(scope="OUT_OF_DOMAIN", triage="IN_DOMAIN", intent_verdict="IN_DOMAIN", is_out_of_domain=False)
    result = orch.merge_execution_eligibility(
        {"scope": "IN_DOMAIN", "intents": [intent]},
        {"intents": [{"intent_id": "i1", "scope_verdict": "CONFIRMED_OUT_OF_DOMAIN"}]},
    )[0]

    assert result["execution_eligible"] is False
    assert result["effective_scope"] == "OUT_OF_DOMAIN"


def test_clarification_returns_before_retrieval(monkeypatch):
    orch = _orchestrator([])
    calls = []
    orch._run_internal = lambda state: calls.append("internal")
    orch._run_web = lambda state: calls.append("web")
    orch._synthesize = lambda state: calls.append("synthesis")
    planner = {
        "planner_contract": "unified_v1", "original_query": "Thuế gì?",
        "query_status": "NEEDS_CLARIFICATION", "needs_clarification": True,
        "clarification_question": "Bạn hỏi loại thuế nào?",
        "intents": [{**_intent(query_status="NEEDS_CLARIFICATION", needs_clarification=True),
                     "clarification_question": "Bạn hỏi loại thuế nào?"}],
    }
    safety = {"intents": [{"intent_id": "i1", "scope_verdict": "CONFIRMED_IN_DOMAIN"}]}

    result = orch.run(planner, safety)

    assert result["route"] == "clarification"
    assert result["execution_status"] == "CLARIFICATION_REQUIRED"
    assert result["answer"] == "Bạn hỏi loại thuế nào?"
    assert calls == []


def test_retrieval_success_provides_evidence_without_generated_answer():
    from agents.LegalRetrieval import LegalRetrievalAgent

    payload = {
        **_intent(intent_id="i1", resolved_query="q"),
        "original_query": "q",
        "domain": "doanh_nghiep",
        "intent_type": "tra_cuu",
        "subject": "x",
        "object": "y",
        "safety_verdict": "CONFIRMED_IN_DOMAIN",
        "execution_eligibility": True,
        "execution_eligibility": True,
        "anchor_verification": {"node_ids": ["n1"]},
        "lane_decision": {"route": "fast_track"},
        "query_time": "2026-02-01",
    }

    from agents.KgAccess import KgAccess
    payload["anchor_verification"]["node_ids"]=["59_2020_QH14_D4"]
    result = LegalRetrievalAgent(kg=KgAccess(use_neo4j=False),use_graphiti=False).answer(canonical_payloads=[payload])
    assert result.metadata["execution"] == "SUCCESS"
    assert not result.answer
    assert result.metadata["per_intent"][0]["primary_evidence"][0]["node_id"] == "59_2020_QH14_D4"










