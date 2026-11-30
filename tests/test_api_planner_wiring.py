"""Production dependency wiring boundary tests.

Chứng minh API composition root (api_server.get_orchestrator) là nơi duy nhất
khởi tạo shared LLM và inject cùng instance vào Planner và các agent.
Orchestrator không tự gọi get_llm(). Dùng fake LLM, không gọi Luna thật.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import api_server
from agents import llm
from agents.QueryDecomposer import QueryDecomposer
from agents.Orchestrator import scope_safety_gate


class _FakeLLM:
    name = "fake"

    def __init__(self):
        self.calls = 0

    def set_purpose(self, purpose):
        return None

    def complete(self, prompt):
        self.calls += 1
        return (
            '{"interaction_type":"GREETING","scope":"NOT_APPLICABLE","query_status":"READY",'
            '"original_query":"Xin chao","resolved_query":"Xin chao",'
            '"needs_clarification":false,"clarification_question":"","intents":[]}'
        )


def _install_shared_llm(monkeypatch) -> _FakeLLM:
    """Giả lập factory get_llm; mỗi lần gọi được ghi nhận để count đúng 1 lần."""
    fake = _FakeLLM()
    created = []

    def factory():
        created.append("get_llm")
        return fake

    monkeypatch.setattr(llm, "get_llm", factory)
    monkeypatch.setattr(api_server, "_orchestrator", None)
    return created, fake


def test_api_composition_root_creates_single_shared_llm(monkeypatch):
    created, fake = _install_shared_llm(monkeypatch)

    orch = api_server.get_orchestrator()

    assert orch.legal.llm is fake
    assert created == ["get_llm"]


def test_api_planner_uses_shared_llm_once_and_reaches_safety_gate(monkeypatch):
    _created, fake = _install_shared_llm(monkeypatch)

    orch = api_server.get_orchestrator()
    # Đúng cách API khởi tạo Planner: lấy llm từ Legal agent đã inject
    planner = QueryDecomposer(llm=getattr(getattr(orch, "legal", None), "llm", None))

    planner_output = planner.plan("Xin chao")
    safety_result = scope_safety_gate(planner_output)

    assert planner.llm is fake
    assert fake.calls == 1
    assert planner_output["planner_contract"] == "unified_v1"
    assert planner_output["interaction_type"] == "GREETING"
    assert "planner_error" not in planner_output
    assert safety_result["intents"] == []


def test_orchestrator_does_not_call_llm_factory_when_agents_injected(monkeypatch):
    from agents.LegalRetrieval import LegalRetrievalAgent
    from agents.WebSearchAgent import WebSearchAgent

    def _boom():
        raise AssertionError("Orchestrator tự gọi get_llm() — sai composition root")

    monkeypatch.setattr(llm, "get_llm", _boom)
    llm_sentinel = object()

    legal = LegalRetrievalAgent(llm=llm_sentinel)
    web = WebSearchAgent()

    from agents.Orchestrator import Orchestrator
    orch = Orchestrator(legal=legal, web=web)

    assert orch.legal is legal
    assert orch.web is web
