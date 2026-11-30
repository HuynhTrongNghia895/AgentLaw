"""Unified Planner adapter for legal-query understanding.

The planner performs one structured LLM call for interaction, context,
clarification, intent, scope, and query rewriting. Execution routing, anchor
verification, and evidence processing belong to downstream components.
"""

from __future__ import annotations

from typing import Any
from copy import deepcopy
from datetime import datetime

from .planner_skills import (
    build_planner_prompt,
    expand_compact_plan,
    normalize_planner_output,
    parse_planner_output,
    validate_planner_output,
)


SWITCH_CONFIRM_LABEL = "Hủy yêu cầu cũ và tra cứu câu hỏi mới"
SWITCH_KEEP_LABEL = "Tiếp tục yêu cầu cũ"
SWITCH_QUESTION = "Bạn đang có yêu cầu cần làm rõ. Bạn muốn hủy yêu cầu đó để chuyển sang câu hỏi mới không?"


def _date_keys(values: list[Any]) -> set[str]:
    """Normalize date representation for identity validation, not semantic parsing."""
    keys = set()
    for value in values:
        text = str(value).strip()
        for fmt in ("%d/%m/%Y", "%Y-%m-%d"):
            try:
                text = datetime.strptime(text, fmt).date().isoformat()
                break
            except ValueError:
                pass
        keys.add(text)
    return keys


class QueryDecomposer:
    """Unified Planner: one call, one normalized execution contract."""

    def __init__(
        self,
        llm: Any | None = None,
        max_rounds: int | None = None,
        clarify_question: str = "",
        kg: Any | None = None,
    ) -> None:
        self.llm = llm
        # Retain constructor compatibility; routing belongs to Orchestrator.
        self.max_rounds = max_rounds
        self.clarify_question = clarify_question
        self._kg = kg

    def _planner_contract(self, question: str, conversation_state: dict[str, Any] | None = None, user_answer: str = "") -> dict[str, Any]:
        """Run the single-call Unified Planner and normalize its contract."""
        state = conversation_state if isinstance(conversation_state, dict) else {}
        pending = state.get("pending") or {}
        switch_query = str(pending.get("switch_query") or "")
        if pending.get("active") and switch_query:
            # These exact labels are explicit UI actions, not semantic keyword rules.
            if user_answer.strip() == SWITCH_CONFIRM_LABEL:
                clean = {k: v for k, v in state.items() if k not in {"pending", "intents", "planner_state", "legal_context", "original_query", "resolved_query"}}
                result = self._planner_contract(switch_query, clean, "")
                result["pending_action"] = "CONFIRMED_SWITCH"
                result["original_query"] = switch_query
                return result
            if user_answer.strip() == SWITCH_KEEP_LABEL:
                return self._pending_plan(state, "KEEP_PENDING")
            return self._pending_plan(state, "REQUEST_SWITCH_CONFIRMATION", switch_query)
        raw = ""
        self.last_raw_output = ""
        if self.llm is not None and getattr(self.llm, "name", None) != "none":
            setter = getattr(self.llm, "set_purpose", None)
            if callable(setter):
                setter("unified_planner")
            prompt = build_planner_prompt(conversation_state, question, user_answer)
            from .tracing import current_runtime_trace
            trace = current_runtime_trace()
            if trace is not None:
                trace.debug_event("planner_input", prompt=prompt)
            raw = str(self.llm.complete(prompt) or "")
            if trace is not None:
                trace.debug_event("planner_raw", output=raw)
            self.last_raw_output = raw
        if raw:
            try:
                data = normalize_planner_output(expand_compact_plan(parse_planner_output(raw), question))
            except Exception as exc:
                data = {"planner_error": "parse_error", "planner_errors": [type(exc).__name__]}
        else:
            data = {"planner_error": "no_llm_output", "interaction_type": "NORMAL_QUERY", "scope": "UNKNOWN", "query_status": "UNCERTAIN", "needs_clarification": False, "clarification_question": "", "intents": []}
        data.setdefault("interaction_type", "NORMAL_QUERY")
        data.setdefault("scope", "UNKNOWN")
        data.setdefault("query_status", "UNCERTAIN")
        data.setdefault("original_query", question)
        data.setdefault("resolved_query", question)
        data.setdefault("needs_clarification", False)
        data.setdefault("clarification_question", "")
        data["planner_calls"] = 1 if raw else 0
        if pending.get("active") and not data.get("planner_error"):
            action = data.get("pending_action")
            if action == "CANCEL_PENDING":
                return {"planner_contract": "unified_v1", "planned": True, "planner_calls": 1,
                        "pending_action": "CANCEL_PENDING", "interaction_type": "CLARIFICATION_RESPONSE",
                        "scope": "NOT_APPLICABLE", "query_status": "READY", "needs_clarification": False,
                        "original_query": pending.get("original_question") or question, "resolved_query": "",
                        "clarification_question": "", "intents": []}
            if action == "REQUEST_SWITCH_CONFIRMATION":
                result = self._pending_plan(state, "REQUEST_SWITCH_CONFIRMATION", user_answer.strip() or question)
                result["planner_calls"] = 1
                return result
            if data.get("interaction_type") != "CLARIFICATION_RESPONSE":
                data["planner_error"] = "pending_interaction_unresolved"
        # Never accept a cancel/switch request invented when no pending task exists.
        if not pending.get("active") and data.get("pending_action") in {"CANCEL_PENDING", "REQUEST_SWITCH_CONFIRMATION", "ADD_INTENTS"}:
            data["planner_error"] = "invalid_pending_action"
        valid, errors = validate_planner_output(data)
        if pending.get("active") and data.get("interaction_type") == "CLARIFICATION_RESPONSE":
            previous = (conversation_state or {}).get("intents") or []
            expected = {str(i["intent_id"]) for i in previous if isinstance(i, dict) and i.get("intent_id")}
            actual = {str(i["intent_id"]) for i in data.get("intents", []) if isinstance(i, dict) and i.get("intent_id")}
            adding = data.get("pending_action") == "ADD_INTENTS"
            if expected and (not expected.issubset(actual) or (expected != actual and not adding)):
                errors.append("clarification_lost_intent_or_unrequested_addition")
                valid = False
            # Identity and original wording belong to the persisted task.
            previous_by_id = {str(i.get("intent_id")): i for i in previous if isinstance(i, dict)}
            for item in data.get("intents", []):
                if not isinstance(item, dict):
                    continue
                old = previous_by_id.get(str(item.get("intent_id")))
                if not old:
                    continue
                item["original_query"] = old.get("original_query") or item["original_query"]
                old_dates = (old.get("anchor_candidates") or {}).get("dates") or []
                new_dates = (item.get("anchor_candidates") or {}).get("dates") or []
                # Revision is a semantic decision declared by Planner; validation
                # only prevents unexplained loss of structured task constraints.
                revised = item.pop("temporal_constraint_revised", False) is True
                if not revised:
                    if not _date_keys(old_dates).issubset(_date_keys(new_dates)):
                        errors.append("clarification_lost_temporal_anchors")
                        valid = False
                    if old.get("temporal_mode") and item.get("temporal_mode") != old["temporal_mode"]:
                        errors.append("clarification_lost_temporal_mode")
                        valid = False
                    if old.get("requires_freshness") is True and item.get("requires_freshness") is not True:
                        errors.append("clarification_lost_freshness_constraint")
                        valid = False
            data["original_query"] = pending.get("original_question") or data["original_query"]
        for item in data.get("intents", []):
            if isinstance(item, dict):
                supplied = str(item.get("original_query") or "") + " " + (user_answer if pending.get("active") else "")
                previous_item = next((i for i in state.get("intents") or [] if isinstance(i, dict) and i.get("intent_id") == item.get("intent_id")), {}) if pending.get("active") else {}
                previous_numbers = {str(n).casefold() for n in previous_item.get("confirmed_document_numbers") or []}
                item["confirmed_document_numbers"] = [str(d["number"]) for d in (item.get("anchor_candidates") or {}).get("documents") or [] if isinstance(d, dict) and d.get("number") and (str(d["number"]).casefold() in supplied.casefold() or str(d["number"]).casefold() in previous_numbers)]
                if item.pop("temporal_constraint_revised", False) is True and not pending.get("active"):
                    errors.append("unexpected_temporal_revision")
                    valid = False
        if not valid:
            data.setdefault("planner_error", "invalid_contract")
            data["planner_errors"] = errors
        data["planned"] = valid and not data.get("planner_error")
        data["planner_contract"] = "unified_v1"
        return data


    @staticmethod
    def _pending_plan(state: dict[str, Any], action: str, switch_query: str = "") -> dict[str, Any]:
        pending = state.get("pending") or {}
        intents = deepcopy(state.get("intents") or [])
        original = str(pending.get("original_question") or state.get("original_query") or "")
        old_question = str(pending.get("previous_clarification_question") or pending.get("clarification_question") or "Vui lòng bổ sung thông tin còn thiếu.")
        question = SWITCH_QUESTION if action == "REQUEST_SWITCH_CONFIRMATION" else old_question
        return {"planner_contract": "unified_v1", "planned": True, "planner_calls": 0,
                "pending_action": action, "pending_switch_query": switch_query,
                "previous_clarification_question": old_question, "interaction_type": "CLARIFICATION_RESPONSE",
                "scope": "AMBIGUOUS", "query_status": "NEEDS_CLARIFICATION", "needs_clarification": True,
                "original_query": original, "resolved_query": state.get("resolved_query") or original,
                "clarification_question": question, "intents": intents}

    def plan(self, question: str, conversation_state: dict[str, Any] | None = None, user_answer: str = "") -> dict[str, Any]:
        """Run the Unified Planner exactly once for one user input."""
        return self._planner_contract((question or "").strip(), conversation_state, user_answer)



__all__ = [
    "QueryDecomposer", "SWITCH_CONFIRM_LABEL", "SWITCH_KEEP_LABEL",
]
