"""Unified Planner adapter for legal-query understanding.

The planner performs one structured LLM call for interaction, context,
clarification, intent, scope, and query rewriting. Execution routing, anchor
verification, and evidence processing belong to downstream components.
"""

from __future__ import annotations

from typing import Any
import re

from .planner_skills import (
    build_planner_prompt,
    extract_anchors,
    normalize_planner_output,
    parse_planner_output,
    validate_planner_output,
)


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
        self.max_rounds = max_rounds
        self.clarify_question = clarify_question
        self._kg = kg

        self.llm = llm
        # Legacy constructor arguments are accepted by existing callers but are
        # intentionally not used by the Unified Planner.
        self.max_rounds = max_rounds
        self.clarify_question = clarify_question
        self._kg = kg

    # -- API chính -------------------------------------------------------

    def _planner_contract(self, question: str, conversation_state: dict[str, Any] | None = None, user_answer: str = "") -> dict[str, Any]:
        """Run the single-call Unified Planner and normalize its contract."""
        raw = ""
        self.last_raw_output = ""
        if self.llm is not None and getattr(self.llm, "name", None) != "none":
            setter = getattr(self.llm, "set_purpose", None)
            if callable(setter):
                setter("unified_planner")
            raw = str(self.llm.complete(build_planner_prompt(conversation_state, question, user_answer)) or "")
            self.last_raw_output = raw
        if raw:
            try:
                data = normalize_planner_output(parse_planner_output(raw))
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
        valid, errors = validate_planner_output(data)
        if not valid:
            data["planner_error"] = "invalid_contract"
            data["planner_errors"] = errors
        data["planned"] = True
        data["planner_contract"] = "unified_v1"
        return data


    def plan(self, question: str, conversation_state: dict[str, Any] | None = None, user_answer: str = "") -> dict[str, Any]:
        """Run the Unified Planner exactly once for one user input."""
        return self._planner_contract((question or "").strip(), conversation_state, user_answer)



__all__ = [
    "QueryDecomposer",
]
