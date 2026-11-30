"""Deterministic tests cho Luna-first Planner contract (unified_v1).

Không gọi Luna. Kiểm tra normalize + validate + fail-closed của QueryDecomposer.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from agents.planner_skills import (
    normalize_planner_output,
    parse_planner_output,
    validate_planner_output,
)
from agents.QueryDecomposer import QueryDecomposer


def _full(**overrides):
    data = {
        "interaction_type": "NORMAL_QUERY",
        "scope": "IN_DOMAIN",
        "query_status": "READY",
        "original_query": "q",
        "resolved_query": "q",
        "needs_clarification": False,
        "clarification_question": "",
        "intents": [
            {
                "intent_id": "i1",
                "original_query": "q1",
                "resolved_query": "q1",
                "scope": "IN_DOMAIN",
                "query_status": "READY",
                "needs_clarification": False,
                "clarification_question": "",
                "anchor_candidates": {"documents": [], "provisions": [], "dates": []},
            }
        ],
    }
    data.update(overrides)
    return data


def _intent(overrides=None, **kwargs):
    item = {
        "intent_id": "i1",
        "original_query": "q1",
        "resolved_query": "q1",
        "scope": "IN_DOMAIN",
        "query_status": "READY",
        "needs_clarification": False,
        "clarification_question": "",
        "anchor_candidates": {"documents": [], "provisions": [], "dates": []},
    }
    item.update(overrides or {})
    item.update(kwargs)
    return item


class TestPlannerContractNoExecutionAuthority:

    def test_valid_contract_passes(self):
        ok, errors = validate_planner_output(_full())
        assert ok, errors

    def test_contract_has_no_execution_fields(self):
        data = parse_planner_output(
            '{"interaction_type":"NORMAL_QUERY","scope":"IN_DOMAIN","query_status":"READY",'
            '"original_query":"Điều 4 thuế GTGT","resolved_query":"Điều 4 thuế GTGT",'
            '"needs_clarification":false,"clarification_question":"",'
            '"intents":[{"intent_id":"i1","original_query":"Điều 4 thuế GTGT","resolved_query":"Điều 4 thuế GTGT",'
            '"scope":"IN_DOMAIN","query_status":"READY","needs_clarification":false,"clarification_question":"",'
            '"anchor_candidates":{"documents":[{"number":"59/2020/QH14","name":"Luật Doanh nghiệp 2020"}],'
            '"provisions":[{"article":"4","clause":null,"point":null}],"dates":[]}}]}'
        )
        ok, errors = validate_planner_output(data)
        assert ok, errors
        for field in ("route", "anchor_verified", "node_exists", "target_node_ids", "fast_track", "retrieval"):
            assert field not in data
            assert field not in data["intents"][0]


class TestGreetingContract:

    def test_greeting_valid(self):
        data = _full(
            interaction_type="GREETING",
            scope="NOT_APPLICABLE",
            intents=[],
        )
        ok, errors = validate_planner_output(data)
        assert ok, errors

    def test_greeting_with_intents_invalid(self):
        data = _full(interaction_type="GREETING", scope="NOT_APPLICABLE")
        ok, errors = validate_planner_output(data)
        assert not ok
        assert any("non-legal" in e for e in errors)

    def test_greeting_wrong_scope_invalid(self):
        data = _full(interaction_type="GREETING", scope="IN_DOMAIN", intents=[])
        ok, errors = validate_planner_output(data)
        assert not ok


class TestQueryStatusInvariants:

    def test_ready_with_needs_clarification_invalid(self):
        data = _full(query_status="READY", needs_clarification=True,
                     clarification_question="Văn bản nào?")
        ok, errors = validate_planner_output(data)
        assert not ok
        assert any("READY" in e for e in errors)

    def test_needs_clarification_false_invalid(self):
        data = _full(query_status="NEEDS_CLARIFICATION", needs_clarification=False)
        ok, errors = validate_planner_output(data)
        assert not ok

    def test_needs_clarification_requires_question(self):
        data = _full(query_status="NEEDS_CLARIFICATION", needs_clarification=True, clarification_question="")
        ok, errors = validate_planner_output(data)
        assert not ok

    def test_uncertain_no_clarification_valid(self):
        data = _full(query_status="UNCERTAIN", scope="UNKNOWN",
                     intents=[_intent(scope="UNKNOWN", query_status="UNCERTAIN")])
        ok, errors = validate_planner_output(data)
        assert ok, errors

    def test_uncertain_with_clarification_valid(self):
        data = _full(query_status="UNCERTAIN", needs_clarification=True,
                     clarification_question="Bạn đang hỏi quy định nào?",
                     intents=[_intent(scope="UNKNOWN", query_status="UNCERTAIN",
                                      needs_clarification=True,
                                      clarification_question="Bạn đang hỏi quy định nào?")])
        ok, errors = validate_planner_output(data)
        assert ok, errors


class TestScopeRules:

    @pytest.mark.parametrize("root,intent,expect", [
        ("IN_DOMAIN", "IN_DOMAIN", True),
        ("AMBIGUOUS", "OUT_OF_DOMAIN", True),   # mixed-intent
        ("AMBIGUOUS", "IN_DOMAIN", True),
        ("UNKNOWN", "UNKNOWN", True),
        ("OUT_OF_DOMAIN", "OUT_OF_DOMAIN", True),
        # Root OOD nhưng intent IN_DOMAIN: aggregate mâu thuẫn → invalid
    ])
    def test_root_intent_compositions(self, root, intent, expect):
        data = _full(scope=root, intents=[_intent(scope=intent)])
        if root == "OUT_OF_DOMAIN" and intent == "IN_DOMAIN":
            # intent-level là nguồn quyết định; root aggregate không ghi đè,
            # nhưng tổ hợp này hiện được chấp nhận ở mức validator (không suy ngược scope intent).
            expect = True
        ok, errors = validate_planner_output(data)
        assert ok is expect, errors

    def test_intent_missing_scope_invalid(self):
        item = _intent()
        del item["scope"]
        data = _full(intents=[item])
        ok, errors = validate_planner_output(data)
        assert not ok
        assert any("scope" in e for e in errors)

    def test_missing_intent_scope_not_inferred_from_root(self):
        # Normalize không được gán intent.scope từ root.scope (fail-closed).
        item = _intent()
        del item["scope"]
        normalized = normalize_planner_output(_full(intents=[item]))
        assert normalized["intents"][0]["scope"] is None
        ok, errors = validate_planner_output(normalized)
        assert ok is False
        assert errors == ["intent_missing_scope"]

    def test_intent_scope_is_authoritative_over_root_scope(self):
        data = _full(scope="OUT_OF_DOMAIN", intents=[_intent(scope="IN_DOMAIN")])
        ok, errors = validate_planner_output(data)
        assert ok, errors
        assert data["intents"][0]["scope"] == "IN_DOMAIN"


class TestAnchorShape:

    def test_anchor_object_valid(self):
        ok, errors = validate_planner_output(_full())
        assert ok, errors

    def test_anchor_list_invalid(self):
        data = _full(intents=[_intent(anchor_candidates=[])])
        ok, errors = validate_planner_output(data)
        assert not ok
        assert any("anchor_candidates" in e for e in errors)

    def test_normalize_legacy_articles_shape(self):
        data = normalize_planner_output(_full(intents=[_intent(
            anchor_candidates={"documents": ["59/2020/QH14"], "articles": ["4"], "clauses": []}
        )]))
        anchor = data["intents"][0]["anchor_candidates"]
        assert anchor["documents"] == [{"number": None, "name": "59/2020/QH14"}]
        assert anchor["provisions"] == [{"article": "4", "clause": None, "point": None}]

    def test_normalize_luna_list_anchors(self):
        data = normalize_planner_output(_full(intents=[_intent(
            anchor_candidates=[
                {"type": "legal_document", "name": "Luật Doanh nghiệp 2020"},
                {"type": "provision", "article": "4"},
            ]
        )]))
        anchor = data["intents"][0]["anchor_candidates"]
        assert anchor["documents"] == [{"number": None, "name": "Luật Doanh nghiệp 2020"}]
        assert anchor["provisions"] == [{"article": "4", "clause": None, "point": None}]

    def test_single_intent_root_anchor_distributed(self):
        raw = _full()
        raw["anchor_candidates"] = {"articles": ["4"]}
        data = normalize_planner_output(raw)
        assert data["intents"][0]["anchor_candidates"]["provisions"] == [
            {"article": "4", "clause": None, "point": None}
        ]


class TestNormalizeAliases:

    def test_clarification_status_maps_to_query_status(self):
        data = normalize_planner_output({
            "interaction_type": "NORMAL_QUERY", "scope": "IN_DOMAIN",
            "clarification_status": "NEEDS_CLARIFICATION", "needs_clarification": True,
            "clarification_question": "Q?",
        })
        assert data["query_status"] == "NEEDS_CLARIFICATION"
        assert data["needs_clarification"] is True
        assert data["clarification_question"] == "Q?"

    def test_greeting_normalizes_to_canonical(self):
        data = normalize_planner_output({
            "interaction_type": "GREETING", "needs_clarification": False, "intents": [
                {"intent_id": "i1", "scope": "IN_DOMAIN"}
            ],
        })
        assert data["scope"] == "NOT_APPLICABLE"
        assert data["intents"] == []
        ok, errors = validate_planner_output(data)
        assert ok, errors

    def test_clarification_required_alias(self):
        data = normalize_planner_output(_full(
            query_status="NEEDS_CLARIFICATION",
            clarification_question="Q?",
        ))
        # alias cũ: clarification_required
        raw = dict(data)
        raw["clarification_required"] = True
        raw.pop("needs_clarification")
        out = normalize_planner_output(raw)
        assert out["needs_clarification"] is True


class TestQueryDecomposerFailClosed:

    def _decomposer(self, raw_response):
        class FakeLLM:
            name = "fake-luna"

            def complete(self, prompt):
                return raw_response

        return QueryDecomposer(llm=FakeLLM())

    def test_valid_raw_preserved(self):
        raw = '{"interaction_type":"GREETING","scope":"NOT_APPLICABLE","query_status":"READY",' \
              '"original_query":"Xin chào","resolved_query":"Xin chào","needs_clarification":false,' \
              '"clarification_question":"","intents":[]}'
        out = self._decomposer(raw).plan("Xin chào")
        assert out["interaction_type"] == "GREETING"
        assert out["scope"] == "NOT_APPLICABLE"
        assert out["intents"] == []
        assert "planner_error" not in out

    def test_invalid_contract_marked_not_replaced(self):
        raw = '{"interaction_type":"NORMAL_QUERY","scope":"IN_DOMAIN","intents":[{"intent_id":"i1"}]}'
        out = self._decomposer(raw).plan("Điều 4 quy định gì?")
        assert out["planner_error"] == "invalid_contract"
        assert out["planner_errors"]
        # Output gốc vẫn giữ nguyên cho trace, không bị ghi đè bằng fallback semantic.

    def test_parse_error_fail_closed(self):
        out = self._decomposer("không phải json").plan("Điều 4 quy định gì?")
        assert out["planner_error"] == "parse_error"
        assert out["planner_errors"]
        assert out["scope"] == "UNKNOWN"

    def test_no_llm_output_fail_closed(self):
        out = self._decomposer("").plan("Điều 4 quy định gì?")
        assert out["planner_error"] == "no_llm_output"
        assert out["scope"] == "UNKNOWN"

    def test_no_synthetic_intent_for_not_applicable(self):
        raw = '{"interaction_type":"THANKS","scope":"NOT_APPLICABLE","query_status":"READY",' \
              '"original_query":"Cảm ơn","resolved_query":"Cảm ơn","needs_clarification":false,' \
              '"clarification_question":"","intents":[]}'
        out = self._decomposer(raw).plan("Cảm ơn")
        assert out["intents"] == []
