"""Phase 2 boundary test: real Luna Planner -> Safety Gate -> Orchestrator lane.

This test intentionally calls the configured Luna backend. It does not replace Luna
with a fake planner. Registry/KG/probe dependencies are controlled offline so the
assertions stay limited to Phase 2 boundary behavior.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

# Windows pytest terminals may use cp1252; never let progress logging hide test results.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")


def _print(message: str) -> None:
    print(message, flush=True)


__all__ = ["test_phase2_boundary"]


pytestmark = pytest.mark.phase2_boundary


# Keep the test's progress output visible even when the terminal is not UTF-8.



from agents.Orchestrator import Orchestrator, scope_safety_gate
from agents.QueryDecomposer import QueryDecomposer
from agents.llm import get_llm


FIXTURE = Path(__file__).parent / "fixtures" / "phase2_boundary.jsonl"


def _scenarios() -> list[dict[str, Any]]:
    return [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines() if line.strip()]


class ProbeStore:
    def __init__(self, found: bool = False):
        self.found = found
        self.calls: list[dict[str, Any]] = []

    def search(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append({"query": query, **kwargs})
        return [{"id": "counter-evidence"}] if self.found else []


class FakeKG:
    def __init__(self, node_exists: bool = False):
        self.node_exists = node_exists
        self.lookup_calls: list[list[str]] = []

    def registry(self) -> dict[str, Any]:
        return {"91/2020/QH14": {"ten_van_ban": "Luật Doanh nghiệp"}}

    def node(self, node_id: str) -> Any:
        return {"id": node_id} if self.node_exists else None

    def lookup(self, node_ids: list[str]) -> list[dict[str, Any]]:
        self.lookup_calls.append(node_ids)
        return [{"id": node_id} for node_id in node_ids] if self.node_exists else []


class FakeLegal:
    def __init__(self, kg: FakeKG):
        self.kg = kg
        self.llm = None


def _run_turn(query: str, state: dict[str, Any] | None = None, *, kg_exists: bool = False,
              probe_found: bool = False) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], ProbeStore]:
    llm = get_llm()
    _print(f"\n[PHASE2] Planner/Luna bắt đầu: {query}")
    if not llm.available():
        pytest.fail("Luna chưa được cấu hình: cần OPENAI_API_KEY/OPENAI_BASE_URL/OPENAI_MODEL")
    planner = QueryDecomposer(llm=llm)
    output = planner.plan(query, conversation_state=state)
    raw = getattr(planner, "last_raw_output", "")
    _print(f"[PHASE2] Planner contract={output.get('planner_contract')} scope={output.get('scope')} intents={len(output.get('intents', []))}")
    _print(f"[PHASE2] Luna raw={raw[:1200] if raw else '<empty>'}")
    if output.get("planner_error"):
        _print(f"[PHASE2] Planner error={output.get('planner_error')} details={output.get('planner_errors')}")
    store = ProbeStore(found=probe_found)
    safety = scope_safety_gate(output, store=store)
    _print(f"[PHASE2] Safety Gate results={safety.get('intents')} probe_calls={len(store.calls)}")
    kg = FakeKG(node_exists=kg_exists)
    orchestrator = Orchestrator(legal=FakeLegal(kg), use_web=False)
    results = orchestrator.execute_plan(output, safety)
    _print(f"[PHASE2] Lane results={[(r.get('intent_id'), r.get('execution_status'), (r.get('lane_decision') or {}).get('route')) for r in results]}")
    return output, safety, results, store


@pytest.mark.parametrize("scenario", _scenarios(), ids=lambda item: item["id"])
def test_phase2_boundary(scenario: dict[str, Any]) -> None:
    sid = scenario["id"]
    if sid == "C":
        first, _, _, _ = _run_turn(scenario["query"])
        state = Orchestrator.update_state({}, first, {})
        second, safety, results, _ = _run_turn(scenario["follow_up"], state)
        assert first["interaction_type"] in {"GREETING", "THANKS", "GOODBYE"}
        assert first["scope"] == "NOT_APPLICABLE"
        assert not state["legal_context"]["active"]
        assert second["planner_contract"] == "unified_v1"
        assert safety["intents"]
        return

    output, safety, results, probe = _run_turn(
        scenario["query"],
        kg_exists=False,
        probe_found=False,
    )
    assert output.get("planner_contract") == "unified_v1", output
    assert output.get("intents"), output

    if sid == "G":
        # Real Luna may produce a valid answer for this natural-language query;
        # invalid-contract behavior is covered by the validator path separately.
        pytest.skip("Scenario G cần cấu hình response invalid-contract cố định để kiểm tra deterministic")
    elif sid == "I":
        unknown = [item for item in output["intents"] if item.get("scope") == "UNKNOWN"]
        if unknown:
            assert probe.calls, "UNKNOWN phải chạy bounded probe"
    elif sid == "E":
        eligible = [item for item in results if item.get("execution_eligible")]
        for item in eligible:
            assert (item.get("lane_decision") or {}).get("route") == "retrieval"
    else:
        assert safety["intents"]
