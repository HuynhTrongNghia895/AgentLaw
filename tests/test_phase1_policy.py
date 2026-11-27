from __future__ import annotations

from types import SimpleNamespace

from agents.Orchestrator import Orchestrator
from agents.LegalRetrieval import LegalAnswer, LegalRetrievalAgent
from agents.WebSearchAgent import WebResult, WebSearchAgent, WebSource


def test_request_level_planner_ood_blocks_retrieval_and_web():
    class Legal:
        llm = None
        def plan_question(self, _question):
            return {"status": "planned", "intents": [{
                "intent_id": "i1", "sub_query": "Thời tiết Hà Nội thế nào?",
                "triage": "OUT_OF_DOMAIN", "is_out_of_domain": True,
                "needs_clarification": False,
            }]}
        def answer(self, *_args, **_kwargs):
            raise AssertionError("retrieval must not run for request-level OOD")

    class Web:
        def run(self, _question):
            raise AssertionError("web must not run for request-level OOD")

    out = Orchestrator(legal=Legal(), web=Web()).run("Thời tiết Hà Nội thế nào?")
    assert out["route"] == "ood"
    assert out["execution_status"] == "SKIPPED"
    assert out["evidence"] == []
    assert "ngoài phạm vi" in out["answer"].lower()


def test_insufficient_evidence_is_not_ood_and_can_be_web_target():
    answer = LegalAnswer(
        answer="Chưa đủ căn cứ nội bộ",
        route="vector",
        evidence=[],
        metadata={"per_intent": [{
            "intent_id": "i1", "sub_query": "Quy định hiện hành về thuế",
            "execution": "EMPTY", "pending": "insufficient",
            "evidence_status": "insufficient", "is_out_of_domain": False,
        }]},
    )
    state = SimpleNamespace(internal_answer=answer, understanding=SimpleNamespace(intent="tra_cuu"), route="vector", question="x")
    assert Orchestrator._needs_web(state) is True


def test_web_source_without_admissibility_is_not_forwarded():
    source = WebSource(title="fixture", url="https://vbpl.vn/x", content="fixture")
    result = WebResult(sources=[source], available=True)
    answer = LegalAnswer(answer="internal", evidence=[{"node_id": "n1", "text": "internal"}], metadata={})
    orch = Orchestrator(legal=SimpleNamespace(llm=None), web=SimpleNamespace(), use_web=False)
    state = SimpleNamespace(
        internal_answer=answer, question="q", route="vector", understanding=SimpleNamespace(intent="tra_cuu"),
        web_results=[("i1", "q", result)], web_result=None, trace=[], final_answer="", conflict_report=None,
        intent_results=[], follow_up="", claim_evidence_review=None,
    )
    orch._synthesize(state)
    assert state.final_answer == "internal"


def test_verified_anchor_bypasses_score_ood_gate():
    assert LegalRetrievalAgent._intent_verdict(
        {"status": "stopped", "execution": "EMPTY", "pending": "insufficient"},
        ["verified_node"], True,
    ) == "INSUFFICIENT"
