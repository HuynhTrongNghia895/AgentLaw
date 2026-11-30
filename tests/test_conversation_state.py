import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from agents.Orchestrator import Orchestrator


def test_update_state_creates_three_blocks():
    planner_output = {
        "interaction_type": "NORMAL_QUERY",
        "scope": "IN_DOMAIN",
        "original_query": "Điều 4 thuế GTGT",
        "resolved_query": "Điều 4 thuế GTGT",
        "intents": [{
            "intent_id": "i1",
            "scope": "IN_DOMAIN",
            "clarification_required": True,
            "clarification_question": "Văn bản nào?",
            "legal_group_candidates": ["thue_gtgt"],
            "anchor_candidates": {"document_numbers": ["48/2024"], "articles": ["4"], "clauses": []},
        }],
    }
    state = Orchestrator.update_state(None, planner_output)
    assert state["pending"]["active"] is True
    assert state["pending"]["intent_ids"] == ["i1"]
    assert state["legal_context"]["active"] is True
    assert state["last_interaction"] == "NORMAL_QUERY"


def test_update_state_greeting_does_not_create_legal_context():
    planner_output = {
        "interaction_type": "GREETING",
        "scope": "NOT_APPLICABLE",
        "original_query": "xin chào",
        "resolved_query": "xin chào",
        "intents": [],
    }
    state = Orchestrator.update_state(None, planner_output)
    assert state["last_interaction"] == "GREETING"
    assert state["legal_context"]["active"] is False
    assert state["pending"]["active"] is False
