import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from agents.Orchestrator import Orchestrator


class _Kg:
    def __init__(self, rows):
        self.rows = rows

    def lookup(self, node_ids):
        return self.rows


class _Legal:
    def __init__(self, rows):
        self.kg = _Kg(rows)
        self.store = None


def _orchestrator(rows):
    orch = Orchestrator.__new__(Orchestrator)
    orch.legal = _Legal(rows)
    return orch


def test_unverified_anchor_does_not_fast_track():
    orch = _orchestrator([])
    orch.verify_anchor = lambda q, intent: {
        "verified": False, "route": "anchor_unresolved", "node_ids": [],
        "reason": "missing", "follow_up": "", "checks": [],
    }
    assert orch.choose_lane("Điều 4", {"intent_id": "i1"})["route"] == "retrieval"


def test_verified_anchor_with_kg_node_fast_tracks():
    orch = _orchestrator([{"node_id": "59_2020_QH14_D4"}])
    orch.verify_anchor = lambda q, intent: {
        "verified": True, "route": "exact", "node_ids": ["59_2020_QH14_D4"],
        "reason": "ok", "follow_up": "", "checks": [],
    }
    result = orch.choose_lane("Điều 4 của 59/2020/QH14", {"intent_id": "i1"})
    assert result["route"] == "fast_track"
    assert result["reason"] == "verified_anchor_and_kg_node"


def test_verified_anchor_with_empty_kg_falls_back_to_retrieval():
    orch = _orchestrator([])
    orch.verify_anchor = lambda q, intent: {
        "verified": True, "route": "exact", "node_ids": ["59_2020_QH14_D4"],
        "reason": "ok", "follow_up": "", "checks": [],
    }
    result = orch.choose_lane("Điều 4 của 59/2020/QH14", {"intent_id": "i1"})
    assert result["route"] == "retrieval"
    assert result["reason"] == "verified_anchor_but_kg_empty_fallback"
