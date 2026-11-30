"""Execution controller for canonical Planner intents and evidence."""

from __future__ import annotations

import re
import time
import hashlib
import contextvars
from .tracing import RuntimeStage
from dataclasses import dataclass, field
from typing import Any

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .LegalRetrieval import LegalAnswer, LegalRetrievalAgent
    from .WebSearchAgent import WebSearchAgent


SAFETY_VERDICTS = {
    "CONFIRMED_IN_DOMAIN",
    "LIKELY_IN_DOMAIN",
    "UNRESOLVED",
    "UNKNOWN",
    "LIKELY_OUT_OF_DOMAIN",
    "CONFIRMED_OUT_OF_DOMAIN",
    "PROBE_FAILED",
}

SAFETY_COUNTER_EVIDENCE_FOUND = "COUNTER_EVIDENCE_FOUND"  # legacy metadata only
SAFETY_NO_COUNTER_EVIDENCE = "NO_COUNTER_EVIDENCE"  # legacy metadata only
SAFETY_RETRIEVAL_ERROR = "RETRIEVAL_ERROR"  # legacy metadata only


def _suspicious_ood(intent: dict[str, Any]) -> bool:
    """Detect signals that justify a bounded counter-evidence probe."""
    anchors = intent.get("anchor_candidates") if isinstance(intent.get("anchor_candidates"), dict) else {}
    if anchors.get("documents") or anchors.get("provisions") or anchors.get("dates"):
        return True
    query = str(intent.get("resolved_query") or intent.get("original_sub_query") or "")
    return bool(re.search(r"(?i)hiệu lực|áp dụng|sửa đổi|bãi bỏ|thay thế|điều|khoản|văn bản|luật|thuế|doanh nghiệp", query))


def _probe_signals(intent: dict[str, Any], found: list[Any]) -> dict[str, Any]:
    anchors = intent.get("anchor_candidates") or {}
    documents = {str(d.get("number") or "").strip().casefold() for d in anchors.get("documents", []) if isinstance(d, dict) and d.get("number")}
    provisions = [p for p in anchors.get("provisions", []) if isinstance(p, dict) and p.get("article")]
    grounded = []
    for row in found:
        if not isinstance(row, dict) or row.get("anchor_mismatch") is True:
            continue
        meta = row.get("metadata") or {}
        document = str(meta.get("document_number") or meta.get("so_hieu") or "").strip().casefold()
        article = str(meta.get("article_number") or meta.get("dieu") or "")
        clause = str(meta.get("clause_number") or meta.get("khoan") or "")
        point = str(meta.get("point_number") or meta.get("diem") or "")
        identity = bool(row.get("storage_id") or row.get("node_id") or row.get("provenance"))
        exact = bool(documents and document in documents and (not provisions or any(
            str(p["article"]) == article and (not p.get("clause") or str(p["clause"]) == clause)
            and (not p.get("point") or str(p["point"]) == point) for p in provisions)))
        explicit = row.get("anchor_agreement") is True or row.get("anchor_match") is True
        if identity and (exact or explicit) and (row.get("text") or row.get("provenance")):
            grounded.append(row)
    contradiction = any(isinstance(r, dict) and r.get("anchor_mismatch") is True for r in found)
    verified = bool(grounded) and not contradiction
    return {"relevance": bool(found), "legal_alignment": verified,
            "anchor_agreement": verified, "provenance": verified,
            "consistency": not contradiction, "retrieval_quality": verified,
            "contradiction": contradiction, "completeness": False}


def scope_safety_gate(planner_output: dict[str, Any], store: Any = None, *, probe_top_k: int = 5) -> dict[str, Any]:
    """Return a per-intent, fail-closed scope verdict without execution authority."""
    output = planner_output if isinstance(planner_output, dict) else {}
    results: list[dict[str, Any]] = []
    intents = output.get("intents") if isinstance(output.get("intents"), list) else []
    for index, intent in enumerate(intents, start=1):
        if not isinstance(intent, dict):
            continue
        intent_id = str(intent.get("intent_id") or f"intent-{index}")
        raw_scope = intent.get("scope")
        scope = str(raw_scope).upper() if isinstance(raw_scope, str) and raw_scope else None
        base = {"intent_id": intent_id, "scope": scope, "scope_source": "planner", "signals": {}}
        if scope is None:
            base["scope_verdict"] = "UNKNOWN"
            results.append(base)
            continue
        if scope == "IN_DOMAIN":
            base["scope_verdict"] = "CONFIRMED_IN_DOMAIN"
            base["signals"] = {"planner_scope_accepted": True}
            results.append(base)
            continue
        if scope == "OUT_OF_DOMAIN" and not _suspicious_ood(intent):
            base["scope_verdict"] = "CONFIRMED_OUT_OF_DOMAIN"
            results.append(base)
            continue
        query = str(intent.get("resolved_query") or intent.get("original_query") or "")
        if store is None:
            base.update({"scope_verdict": "PROBE_FAILED", "scope_source": "safety_gate", "error": "store_unavailable"})
            results.append(base)
            continue
        try:
            found = store.search(query, top_k=probe_top_k, rerank_top_n=0)
        except Exception as exc:
            base.update({"scope_verdict": "PROBE_FAILED", "scope_source": "safety_gate", "error": type(exc).__name__})
            results.append(base)
            continue
        signals = _probe_signals(intent, found if isinstance(found, list) else [])
        base["signals"] = signals
        if signals["contradiction"]:
            verdict = "UNRESOLVED"
        elif signals["provenance"] and signals["anchor_agreement"] and signals["relevance"]:
            verdict = "LIKELY_IN_DOMAIN"
        elif signals["relevance"]:
            verdict = "UNRESOLVED"
        else:
            verdict = "UNKNOWN"
        base["scope_verdict"] = verdict
        if verdict == "LIKELY_IN_DOMAIN":
            base["scope"] = "IN_DOMAIN"
            base["scope_source"] = "counter_evidence"
        results.append(base)
    return {"intents": results, "planner_output": output}




@dataclass
class OrchestratorState:
    """Request-local execution state."""

    question: str = ""
    understanding: Any = None
    decision: Any = None
    internal_answer: LegalAnswer | None = None
    internal_hits: list[dict[str, Any]] = field(default_factory=list)
    web_result: Any = None
    web_results: list[Any] = field(default_factory=list)
    web_policy: list[dict[str, Any]] = field(default_factory=list)
    intent_results: list[dict[str, Any]] = field(default_factory=list)
    final_answer: str = ""
    follow_up: str = ""
    route: str = ""
    trace: list[str] = field(default_factory=list)
    planner_plan: dict[str, Any] | None = None
    planner_state: dict[str, Any] | None = None
    user_answer: str = ""
    query_time: str = ""
    request_id: str = ""
    claim_evidence_review: dict[str, Any] | None = None
    web_sources: list[dict[str, Any]] = field(default_factory=list)
    synthesis_metadata: dict[str, Any] = field(default_factory=dict)

    def note(self, step: str) -> None:
        self.trace.append(step)


class Orchestrator:
    """Own execution and final evidence selection for every intent."""

    def __init__(
        self,
        legal: LegalRetrievalAgent | None = None,
        web: WebSearchAgent | None = None,
        use_web: bool = True,
        tracer: Any = None,
    ) -> None:
        self.tracer = tracer
        if legal is not None:
            self.legal = legal
        else:
            from .LegalRetrieval import LegalRetrievalAgent
            self.legal = LegalRetrievalAgent(tracer=tracer)
        if web is not None:
            self.web = web
        else:
            from .WebSearchAgent import WebSearchAgent
            self.web = WebSearchAgent()
        self.use_web = use_web


    @staticmethod
    def update_state(
        prev: dict[str, Any] | None,
        planner_output: dict[str, Any] | None,
        execution_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Update bounded pending/legal context state in one place."""
        old = prev if isinstance(prev, dict) else {}
        output = planner_output if isinstance(planner_output, dict) else {}
        intents = output.get("intents") if isinstance(output.get("intents"), list) else []
        interaction = output.get("interaction_type")
        if interaction in {"GREETING", "THANKS", "GOODBYE", "CAPABILITY_QUERY"} and not (old.get("pending") or {}).get("active"):
            return {"schema_version": 1, "pending": {"active": False, "intent_ids": [], "original_question": "", "clarification_question": "", "missing_fields": []},
                    "legal_context": dict(old.get("legal_context") or {}), "last_interaction": interaction}
        pending_items = [
            item for item in intents
            if isinstance(item, dict) and (
                item.get("needs_clarification") is True
                or item.get("clarification_required") is True
            )
        ]
        anchor_refs: dict[str, list[str]] = {"documents": [], "provisions": [], "dates": []}
        topics: list[str] = []
        structured_anchors: list[dict[str, Any]] = []
        for item in intents:
            if not isinstance(item, dict):
                continue
            candidates = item.get("anchor_candidates") if isinstance(item.get("anchor_candidates"), dict) else {}
            if item.get("scope") == "IN_DOMAIN":
                structured_anchors.append({"intent_id":item.get("intent_id"),
                    "original_query":item.get("original_query"), "resolved_query":item.get("resolved_query"),
                    "anchor_candidates":candidates, "anchor_scope":item.get("anchor_scope"),
                    "temporal_mode":item.get("temporal_mode"), "temporal_targets":item.get("temporal_targets"),
                    "requires_freshness":item.get("requires_freshness"), "retrieval_query":item.get("retrieval_query")})
            for document in candidates.get("documents", []) if isinstance(candidates.get("documents"), list) else []:
                value = document.get("number") or document.get("name") if isinstance(document, dict) else document
                if str(value).strip():
                    anchor_refs["documents"].append(str(value))
            for provision in candidates.get("provisions", []) if isinstance(candidates.get("provisions"), list) else []:
                if isinstance(provision, dict):
                    value = provision.get("article") or provision.get("clause") or provision.get("point")
                else:
                    value = provision
                if str(value).strip():
                    anchor_refs["provisions"].append(str(value))
            anchor_refs["dates"].extend(str(value) for value in candidates.get("dates", []) if str(value).strip())
            group = item.get("domain")
            if str(group or "").strip() and str(group) not in topics:
                topics.append(str(group))
            if str(item.get("intent_type") or "").strip() and str(item.get("intent_type")) not in topics:
                topics.append(str(item.get("intent_type")))

        for key in anchor_refs:
            anchor_refs[key] = list(dict.fromkeys(anchor_refs[key]))
        subjects = list(dict.fromkeys(str(i.get("subject")).strip() for i in intents
                                      if isinstance(i, dict) and i.get("subject")))
        subject = "; ".join(subjects)
        if not subject and interaction in {"CLARIFICATION_RESPONSE", "CONTEXTUAL_FOLLOW_UP"} and output.get("pending_action") != "CANCEL_PENDING":
            subject = str((old.get("legal_context") or {}).get("subject") or "")
        resolved = str(output.get("resolved_query") or "")
        return {
            "schema_version": 1,
            "pending": {
                "active": bool(pending_items),
                "intent_ids": [str(item.get("intent_id")) for item in pending_items][:5],
                "original_question": str(output.get("original_query") or ""),
                "clarification_question": str(output.get("clarification_question") or (pending_items[0].get("clarification_question") if pending_items else "")),
                "missing_fields": list(dict.fromkeys(str(v) for item in pending_items for v in (item.get("missing_scope") or []) if isinstance(v, str))),
            },
            "legal_context": {
                "active": bool(resolved and structured_anchors),
                "subject": subject[:200],
                "topics": topics[:3],
                "anchor_refs": anchor_refs,
                "intent_anchors": structured_anchors,
                "last_resolved_query": resolved[:500],
                "last_turn_scope": str(output.get("scope") or "UNKNOWN"),
            },
            "last_interaction": str(output.get("interaction_type") or "NORMAL_QUERY"),
        }

    def verify_anchor(self, intent: dict[str, Any]) -> dict[str, Any]:
        """Resolve Planner anchors through the KG-owned resolver."""
        candidates = intent.get("anchor_candidates") if isinstance(intent.get("anchor_candidates"), dict) else {}
        exact_target = bool(candidates.get("provisions") or intent.get("temporal_mode") in {"current_status", "as_of_status", "effective_date"} and candidates.get("documents") and intent.get("intent_type") not in {"time_travel", "so_sanh"} or intent.get("intent_type") == "legal_relationship")
        if intent.get("anchor_scope") == "context":
            exact_target = False
        named_docs = any(isinstance(d, dict) and d.get("name") and d.get("number") for d in candidates.get("documents") or [])
        if not exact_target and not named_docs:
            return {"verified": False, "node_ids": [], "primary_evidence": [], "reason": "no_exact_target_for_intent", "checks": []}
        try:
            # Explicitness is derived from the original user wording, not a
            # model-generated resolved query. Preserve the original candidates.
            from copy import deepcopy
            candidates = deepcopy(candidates)
            original = str(intent.get("original_query") or "").casefold()
            confirmed = {str(n).casefold() for n in intent.get("confirmed_document_numbers") or []}
            for doc in candidates.get("documents") or []:
                if isinstance(doc, dict):
                    number = str(doc.get("number") or "").casefold()
                    doc["number_explicit"] = bool(number and (number in original or number in confirmed))
            result = self.legal.kg.resolve_anchor(candidates)
            if named_docs and result.get("reason") == "document_not_found" and any(not d.get("number_explicit") for d in candidates.get("documents") or [] if isinstance(d, dict) and d.get("name")):
                result = {**result, "reason":"document_name_unverified"}
            if not exact_target and result.get("verified"):
                return {"verified": False, "node_ids": [], "primary_evidence": [], "reason": "document_identity_verified_semantic_intent", "checks": []}
        except Exception as exc:
            return {
                "verified": False,
                "node_ids": [],
                "primary_evidence": [],
                "reason": f"anchor_verification_error:{type(exc).__name__}",
                "checks": [],
            }
        return {
            "verified": bool(result.get("verified")),
            "node_ids": list(result.get("node_ids") or []),
            "primary_evidence": list(result.get("primary_evidence") or []),
            "reason": str(result.get("reason") or "anchor_unresolved"),
            "checks": [],
        }

    def choose_lane(self, intent: dict[str, Any], verification: dict[str, Any]) -> dict[str, Any]:
        """Choose fast-track only after Orchestrator anchor verification."""
        if not verification.get("verified"):
            return {"route": "retrieval", "reason": "anchor_missing_or_unverified", "anchor": verification}
        try:
            nodes = self.legal.kg.lookup(verification.get("node_ids", []))
        except Exception:
            nodes = []
        if nodes:
            return {
                "route": "fast_track",
                "reason": "verified_anchor_and_kg_node",
                "anchor": verification,
                "nodes": nodes,
                "primary_evidence": list(verification.get("primary_evidence") or []),
            }
        return {"route": "retrieval", "reason": "verified_anchor_but_kg_empty_fallback", "anchor": verification}

    @staticmethod
    def merge_execution_eligibility(planner_output: dict[str, Any], safety_result: dict[str, Any]) -> list[dict[str, Any]]:
        """Merge intent-local Planner scope with the Safety Gate verdict."""
        safety_by_id = {
            str(item.get("intent_id")): item
            for item in safety_result.get("intents", [])
            if isinstance(item, dict)
        }
        merged: list[dict[str, Any]] = []
        for intent in planner_output.get("intents", []):
            if not isinstance(intent, dict):
                continue
            intent_id = str(intent.get("intent_id") or "")
            raw_scope = intent.get("scope")
            scope = str(raw_scope).upper() if isinstance(raw_scope, str) and raw_scope else None
            safety = safety_by_id.get(intent_id, {})
            verdict = str(safety.get("scope_verdict") or "")
            effective_scope = "IN_DOMAIN" if verdict == "LIKELY_IN_DOMAIN" else (scope or "UNKNOWN")
            if verdict in {"UNRESOLVED", "UNKNOWN", "PROBE_FAILED"}:
                effective_scope = "UNKNOWN"
            eligible = False
            status = "SKIPPED"
            reason = "intent_scope_missing" if scope is None else "scope_not_executable"

            if effective_scope == "IN_DOMAIN":
                if verdict not in {"CONFIRMED_IN_DOMAIN", "LIKELY_IN_DOMAIN"}:
                    status, reason = "SAFETY_UNRESOLVED", f"safety_verdict_{verdict.lower() or 'missing'}"
                elif intent.get("query_status") != "READY":
                    status, reason = "QUERY_NOT_READY", "query_status_not_ready"
                elif intent.get("needs_clarification"):
                    status, reason = "CLARIFICATION_REQUIRED", "planner_clarification_required"
                else:
                    eligible, status, reason = True, "READY", "planner_in_domain"
            elif effective_scope == "OUT_OF_DOMAIN" and verdict == "CONFIRMED_OUT_OF_DOMAIN":
                status, reason = "SKIPPED", "out_of_domain_confirmed"
            elif scope == "NOT_APPLICABLE":
                status, reason = "SKIPPED", "non_legal_interaction"
            elif scope is not None:
                status, reason = "SAFETY_UNRESOLVED", f"safety_verdict_{verdict.lower() or 'missing'}"

            merged.append({
                **intent,
                "planner_scope": scope,
                "safety_verdict": verdict,
                "effective_scope": effective_scope,
                "execution_eligible": eligible,
                "execution_status": status,
                "eligibility_reason": reason,
            })
        return merged

    @staticmethod
    def _canonical_intent_payload(intent: dict[str, Any], *, verification: dict[str, Any], lane: dict[str, Any], query_time: str) -> dict[str, Any]:
        """Build the intent-local payload handed to Retrieval."""
        return {
            key: intent.get(key)
            for key in (
                "intent_id", "original_query", "resolved_query", "domain", "intent_type",
                "subject", "object", "scope", "query_status", "anchor_candidates", "temporal_targets",
                "requires_freshness", "requires_relationship_verification", "temporal_mode", "retrieval_query",
            )
        } | {
            "safety_verdict": intent.get("safety_verdict"),
            "execution_eligibility": intent.get("execution_eligible"),
            "anchor_verification": verification,
            "lane_decision": lane,
            "query_time": query_time,
            "primary_evidence": list(lane.get("primary_evidence") or verification.get("primary_evidence") or []),
        }

    def execute_plan(self, planner_output: dict[str, Any], safety_result: dict[str, Any], *, query_time: str = "") -> list[dict[str, Any]]:
        """Execute eligible intents independently through verification and lane selection."""
        return self._route_intents(self.merge_execution_eligibility(planner_output,safety_result),query_time=query_time)

    def _route_intents(self, merged, *, query_time):
        results=[]
        for intent in merged:
            if not intent.get("execution_eligible"):
                results.append(intent)
                continue
            verification = self.verify_anchor(intent)
            lane = self.choose_lane(intent, verification)
            results.append({**intent, **self._canonical_intent_payload(intent, verification=verification, lane=lane, query_time=query_time)})
        return results




    @staticmethod
    def _freshness_required(item: dict[str, Any]) -> bool:
        from .TemporalResolution import temporal_requested
        return temporal_requested(item)

    @staticmethod
    def _relationship_required(item: dict[str, Any]) -> bool:
        return item.get('requires_relationship_verification') is True or item.get('intent_type') == 'legal_relationship'

    @staticmethod
    def _anchor_matches(row: dict, record: dict) -> bool:
        from .LegalIdentity import scope_key
        anchors = record.get('anchor_candidates') or {}
        docs = {str(d.get('number') or '').casefold() for d in anchors.get('documents') or [] if d.get('number')}
        provisions = [p for p in anchors.get('provisions') or [] if p.get('article')]
        key = scope_key(row)
        if docs and key[0] not in docs:
            return False
        if not provisions:
            return True
        for p in provisions:
            document = str(p.get('document_number') or (next(iter(docs)) if len(docs)==1 else '')).casefold()
            if len(docs)>1 and not document:
                continue
            if document and key[0] != document:
                continue
            if all(not p.get(name) or str(p[name]).casefold()==value for name,value in zip(('article','clause','point'),key[1:])):
                return True
        return False

    @staticmethod
    def _primary(record: dict) -> list[dict]:
        from retrieval.Reranker import ABSTAIN_THRESHOLD
        meta = record.get('internal_result') or {}
        quality = meta.get('retrieval_quality')
        if quality not in {'ranked','exact_anchor'}:
            return []
        return [e for e in record.get('primary_evidence') or []
                if e.get('evidence_id') and str(e.get('text') or '').strip()
                and (quality=='exact_anchor' or (e.get('score') is not None and float(e['score']) >= ABSTAIN_THRESHOLD))
                and Orchestrator._anchor_matches(e,record)]

    @staticmethod
    def _relation_gaps(record: dict) -> list[str]:
        from .WebQueryBuilder import day_key
        return [e['evidence_id'] for e in record.get('legal_context') or []
                if e.get('evidence_id') and (e.get('relation') or {}).get('direction') == 'incoming'
                and e.get('relation_type') in {'AMENDS','REPEALS','REPLACES'}
                and ((e.get('relation') or {}).get('canonical_status') == 'unverified'
                     or not day_key(e.get('relation_effective_date')) or not str(e.get('text') or '').strip())]

    @staticmethod
    def _web_decisions(state: OrchestratorState) -> list[dict[str, Any]]:
        """One post-retrieval Web policy, cached on each intent by run()."""
        from .WebQueryBuilder import build_web_queries
        from .LegalIdentity import scope_key
        decisions = []
        for item in state.intent_results:
            iid = str(item.get('intent_id') or '')
            primary = Orchestrator._primary(item)
            item["qualified_primary_evidence"] = primary
            anchors = item.get('anchor_candidates') or {}
            docs = {str(d.get('number') or '').casefold() for d in anchors.get('documents') or [] if d.get('number')}
            coverage = bool(primary) and docs.issubset({scope_key(e)[0] for e in primary})
            for p in anchors.get('provisions') or []:
                if p.get('article') and not any(Orchestrator._anchor_matches(e, {'anchor_candidates':{'documents':list(anchors.get('documents') or []),'provisions':[p]}}) for e in primary):
                    coverage = False
            meta = item.get('internal_result') or {}
            if not item.get('execution_eligible'):
                decision, reason = 'WEB_BLOCKED','intent_not_executable'
            elif Orchestrator._freshness_required(item) or item.get('requires_freshness') is True or Orchestrator._relationship_required(item):
                decision, reason = 'WEB_REQUIRED','explicit_verification'
            elif (item.get('anchor_verification') or {}).get('reason') in {'document_name_mismatch','document_name_unverified','document_not_found'}:
                decision, reason = 'WEB_ELIGIBLE','identity_unverified'
            elif not coverage or meta.get('status')=='ERROR' or meta.get('warnings') or Orchestrator._relation_gaps(item):
                decision, reason = 'WEB_ELIGIBLE','internal_evidence_incomplete'
            else:
                decision, reason = 'WEB_NOT_NEEDED','internal_candidates_available'
            queries = build_web_queries(item) if decision in {'WEB_REQUIRED','WEB_ELIGIBLE'} else []
            decisions.append({'intent_id':iid,'query':queries[0] if queries else '', 'queries':queries,
                              'web_decision':decision,'reason':reason,'internal_coverage':'candidate_available' if coverage else 'insufficient'})
        return decisions

    @staticmethod
    def _web_targets(state: OrchestratorState) -> list[tuple[str, str]]:
        return [(d['intent_id'],q) for d in state.web_policy for q in d['queries']]

    def _run_internal(self, state: OrchestratorState) -> OrchestratorState:
        state.note("internal: retrieve structured evidence")
        if not any(item.get("execution_eligible") for item in state.intent_results):
            return state
        payloads = [item for item in state.intent_results if item.get("execution_eligible") and item.get("lane_decision")]
        if not payloads:
            return state
        try:
            answer = self.legal.answer(state.question, canonical_payloads=payloads, query_time=state.query_time)
        except Exception:
            for record in payloads:
                record["internal_result"] = {"intent_id": record["intent_id"], "status": "ERROR", "warnings": ["internal_execution_failed"]}
                record["retrieval_status"] = "ERROR"
                record["primary_evidence"] = []
                record["legal_context"] = []
            return state
        state.internal_answer = answer
        state.route = answer.route
        state.follow_up = answer.follow_up
        by_id = {str(item.get("intent_id")): item for item in state.intent_results}
        returned = {}
        for item in (answer.metadata or {}).get("per_intent", []):
            if isinstance(item, dict):
                iid = str(item.get("intent_id") or "")
                if iid in returned:
                    raise ValueError("duplicate_retrieval_intent")
                returned[iid] = item
        if set(returned) - {str(p["intent_id"]) for p in payloads}:
            raise ValueError("unexpected_retrieval_intent")
        for payload in payloads:
            iid = str(payload["intent_id"])
            record = by_id[iid]
            item = returned.get(iid, {"intent_id": iid, "status": "ERROR", "warnings": ["missing_retrieval_result"]})
            record["internal_result"] = item
            record["node_ids"] = list(item.get("node_ids") or [])
            record["primary_evidence"] = list(item.get("primary_evidence") or [])
            record["legal_context"] = list(item.get("legal_context") or [])
            record["internal_evidence"] = record["primary_evidence"]
            record["retrieval_status"] = item.get("status")
        return state

    def _fetch_web_queries(self, queries, *, official_only=False):
        from concurrent.futures import ThreadPoolExecutor
        from .WebSearchAgent import WebResult
        if not queries:
            return {}
        def one(query):
            try:
                result = self.web.run(query, official_only=True) if official_only else self.web.run(query)
                if result is None:
                    raise ValueError("missing_web_result")
            except Exception:
                result = WebResult(available=False, reason="web_execution_failed")
            return result

        # Only exact identical query strings can share Web I/O. Each intent
        # still receives its own source/evidence identity and assessment.
        queries = list(dict.fromkeys(queries))
        with ThreadPoolExecutor(max_workers=min(4, len(queries))) as pool:
            futures = {query: pool.submit(contextvars.copy_context().run, one, query) for query in queries}
            return {query: future.result() for query, future in futures.items()}

    def _run_web(self, state: OrchestratorState, prefetched=None) -> OrchestratorState:
        from .LegalIdentity import legal_text
        from .WebQueryBuilder import followup_queries
        from .WebSearchAgent import document_url_key
        from .tracing import current_runtime_trace
        targets=self._web_targets(state)
        if not targets:
            return state
        fetched=dict(prefetched or {})
        fetched.update(self._fetch_web_queries([q for _,q in targets if q not in fetched]))
        by_id={str(r['intent_id']):r for r in state.intent_results}
        trace=current_runtime_trace()
        def accept(iid,query,result):
            r=by_id[iid]
            if query in r['web_queries']:
                return
            r['web_queries'].append(query)
            state.web_results.append((iid,query,result))
            r['web_available'] |= bool(result.available)
            reason=str(result.reason or '')
            if (reason or not result.available) and not reason.startswith('Không có nguồn'):
                r['web_failures'].append({'query':query,'reason':reason or 'web_unavailable'})
            rows=[s.to_dict() if hasattr(s,'to_dict') else s for s in result.sources or []]
            if trace is not None:
                trace.debug_event('web_candidates',intent_id=iid,query=query,available=result.available,reason=reason,sources=rows)
            for row in rows:
                if not isinstance(row,dict):continue
                if str(row.get('fetch_status') or '').startswith(('unavailable','truncated','empty')):
                    r['web_failures'].append({'query':query,'reason':row['fetch_status'],'url':row.get('url')})
                if not legal_text(row) or row.get('relevance_status')!='RELEVANT' or row.get('support_status')!='supported' or not row.get('evidence_id'):
                    continue
                row=dict(row);source_id=str(row['evidence_id'])
                row.update(source_evidence_id=source_id,intent_id=iid,evidence_id='web-'+hashlib.sha256(f'{iid}:{source_id}'.encode()).hexdigest()[:24])
                sources=r['web_sources']
                if any(w['evidence_id']==row['evidence_id'] for w in sources):continue
                same=next((w for w in sources if document_url_key(w['url'])==document_url_key(row['url'])),None)
                if same is None:
                    sources.append(row)
                elif row.get('primary_eligible') and not same.get('primary_eligible'):
                    sources[sources.index(same)]=row
                elif row.get('primary_eligible') and same.get('primary_eligible') and row.get('source_text') and row['source_text'] not in str(same.get('source_text') or ''):
                    # The same authenticated document may have a separate
                    # status page and text page. Keep their distinct evidence,
                    # but never count as two independent legal instruments.
                    sources.append(row)
        for iid in dict.fromkeys(i for i,_ in targets):
            by_id[iid].update(web_queries=[],web_failures=[],web_available=False,web_sources=[])
        for iid,q in targets:
            accept(iid,q,fetched[q])
        extras=[]
        for iid in dict.fromkeys(i for i,_ in targets):
            r=by_id[iid]
            if r['web_available'] or (r['web_queries'] and not r['web_failures']):
                extras.extend((iid,q) for q in followup_queries(r,r['web_queries']))
        # Deduplicate across the entire request.
        fetched.update(self._fetch_web_queries([q for _,q in extras if q not in fetched],official_only=True))
        for iid,q in extras:
            accept(iid,q,fetched[q])
        for iid in dict.fromkeys(i for i,_ in targets):
            state.note(f"web: intent={iid}; admissible={len(by_id[iid]['web_sources'])}")
        return state

    def _select_result(self, record: dict) -> dict:
        """The only answer-evidence selection. No independent veto or LLM review."""
        from .LegalIdentity import scope_key, scopes_overlap, legal_text, official_text, document_title_matches, is_number_only
        from .LegalSourceExtractor import web_events, internal_events
        from .TemporalResolution import compare_sources, provision_text, _current_observation
        from .WebQueryBuilder import day_key
        from graph.kg.loader import load_registry
        primary = list(record.pop("qualified_primary_evidence")) if "qualified_primary_evidence" in record else self._primary(record)
        anchors = record.get('anchor_candidates') or {}
        docs = {str(d.get('number') or '').casefold() for d in anchors.get('documents') or [] if d.get('number')}
        provisions = [p for p in anchors.get('provisions') or [] if p.get('article')]
        identity_unverified = (record.get('anchor_verification') or {}).get('reason') in {'document_name_mismatch','document_name_unverified'}
        if identity_unverified:
            primary = []
        gaps = self._relation_gaps(record)
        raw_related = list(record.get('legal_context') or [])
        related = [r for r in raw_related if r.get('evidence_id') and str(r.get('text') or '').strip()
                   and (r.get('relation') or {}).get('canonical_status') != 'unverified'
                   and (not r.get('primary_node_ids') or set(r['primary_node_ids']) & {e.get('node_id') for e in primary})]
        web = []
        for w in record.get('web_sources') or []:
            if not w.get('evidence_id') or not legal_text(w) or w.get('relevance_status')!='RELEVANT' or w.get('support_status')!='supported':
                continue
            ext = w.get('legal_extraction') or {}
            number = str(ext.get('source_document') or '').casefold()
            events = web_events(w)
            relates = any(e['target'][0] in docs and (not provisions or any(scopes_overlap(e['target'],(e['target'][0],str(p['article']).casefold(),str(p.get('clause') or '').casefold(),str(p.get('point') or '').casefold())) for p in provisions)) for e in events)
            if identity_unverified:
                explicit={str(n).casefold() for n in record.get('confirmed_document_numbers') or []}
                if explicit and number not in explicit:
                    continue
                if not any(d.get('name') and not is_number_only(d['name'],d.get('number') or '') and document_title_matches(d['name'],w.get('title',''),number) for d in anchors.get('documents') or []):
                    continue
            elif docs and number not in docs and not relates:
                continue
            if provisions and not relates:
                exact = [provision_text(str(w.get('source_text') or ''),(number,str(p['article']).casefold(),str(p.get('clause') or '').casefold(),str(p.get('point') or '').casefold())) for p in provisions if not p.get('document_number') or str(p['document_number']).casefold()==number]
                if not any(exact):
                    continue
                w = {**w,'selected_text':'\n\n'.join(x for x in exact if x)}
            web.append(w)
        official = [w for w in web if official_text(w)]
        copies = web if not official and not primary else []
        web = official + copies
        record['primary_evidence'],record['legal_context'],record['web_sources'] = primary,related,web
        temporal = compare_sources(record,primary,related,web) if self._freshness_required(record) else None
        ordinary_events = [] if temporal else internal_events(related) + [e for w in official for e in web_events(w)]
        # Facts are rendered by the application. Synthesis receives only chosen
        # source passages for exposition; it cannot choose a different status.
        warnings = []
        notices = []
        if record.get('web_failures'):
            warnings.append('web_verification_failed')
            notices.append('Tra cứu Web gặp lỗi hoặc không hoàn tất; chưa thể xác minh đầy đủ thông tin bên ngoài.')
        if record.get('web_decision') in {'WEB_REQUIRED','WEB_ELIGIBLE'} and not official:
            warnings.append('web_verification_incomplete')
            notices.append('Chưa tìm được căn cứ pháp lý chính thức từ Web đủ để đối chiếu.')
        if not primary and record.get('web_decision') in {'WEB_REQUIRED','WEB_ELIGIBLE'}:
            warnings.append('internal_evidence_missing_or_insufficient')
            notices.append('Kho nội bộ chưa có hoặc chưa truy xuất được căn cứ phù hợp cho yêu cầu này.')
        corpus = {str(n).casefold() for n in load_registry()}
        outside = [w['evidence_id'] for w in official if str(w['legal_extraction'].get('source_document') or '').casefold() not in corpus]
        if outside:
            warnings.append('external_document_not_in_corpus')
            notices.append('Có văn bản từ nguồn bên ngoài chưa được cập nhật vào kho LexAsk; vui lòng đối chiếu thêm với nguồn chính thức trước khi áp dụng.')
        if gaps:
            notices.append('Một số quan hệ sửa đổi hoặc bãi bỏ trong kho chưa có đủ căn cứ về nội dung/phạm vi; không khẳng định phần bị tác động đang áp dụng.')
        if identity_unverified and not official:
            notices.append('Chưa xác minh được tên và số hiệu văn bản yêu cầu.')
        all_rows = primary + related + web
        ids = {e['evidence_id'] for e in all_rows}
        sections = []
        fixed = []
        iid = str(record['intent_id'])
        from .GroundedSynthesis import excerpt_for
        def add_section(label, rows, *, day='', reference=False):
            row_ids = list(dict.fromkeys(e['evidence_id'] for e in rows if e['evidence_id'] in ids and excerpt_for(e)))
            if row_ids:
                sections.append({'section_id':f'{iid}:{len(sections)+1}', 'label':label,'date':day,'reference_only':reference,'evidence_ids':row_ids})
        def add_fact(text, evidence_ids):
            if text and evidence_ids and set(evidence_ids)<=ids:
                block = {'text':text,'evidence_ids':list(dict.fromkeys(evidence_ids))}
                if block not in fixed:
                    fixed.append(block)
        if temporal:
            direct_doc = bool(docs and not provisions and record.get('anchor_scope')!='context' and record.get('temporal_mode') in {'current_status','effective_date','as_of_status'})
            status_labels={'in_force':'còn hiệu lực','partially_in_force':'hết hiệu lực một phần','not_in_force':'hết hiệu lực toàn bộ','not_yet_in_force':'chưa có hiệu lực'}
            for f in temporal['facts']:
                if f['kind']=='entry_date' and (direct_doc or record.get('temporal_mode')=='effective_date'):
                    add_fact(f"{f['document'].upper()}: ngày hiệu lực ghi trong {'kho nội bộ' if f['origin']=='internal' else 'nguồn chính thức'} là {f['date']}.",f['evidence_ids'])
                elif f['kind']=='document_status' and direct_doc and f['document'] in docs:
                    add_fact(f"Nguồn chính thức ghi nhận {f['document'].upper()} {status_labels.get(f['status'],f['status'])} tại ngày tra cứu {f['date']}.",f['evidence_ids'])
                elif f['kind']=='publication' and record.get('temporal_mode')=='latest_publication':
                    add_fact(f"Nguồn chính thức ghi ngày ban hành của {f['document'].upper()} là {f['date']}.",f['evidence_ids'])
                elif f['kind']=='change' and (not docs or f['target'][0] in docs):
                    if f.get('quote') and (not direct_doc or not f['target'][1]):
                        add_fact(f"Sự kiện pháp lý ghi nhận ngày hiệu lực {f['date']} — {f['document']}: {f['quote']}",f['evidence_ids'])
            if direct_doc and not fixed:
                add_section('Thông tin văn bản từ kho nội bộ và nguồn tra cứu',primary+official,reference=True)
            if not direct_doc:
                for group in temporal['groups']:
                    date = group['date']; affected=set(group['affected_internal_ids'])
                    rows=[r for r in primary if r['evidence_id'] in group['internal_ids'] and r['evidence_id'] not in affected]
                    rows += [w for w in official if w['evidence_id'] in group['web_ids']]
                    add_section('Nội dung nguồn tại mốc '+date, rows, day=date,reference=not group['verified'])
                    if group.get('corroborated_scopes'):
                        notices.append(f'Đã đối chiếu trùng nội dung tại {len(group["corroborated_scopes"])} phạm vi điều khoản ở mốc {date}; không suy rộng thành xác nhận toàn bộ hiệu lực.')
                    if not rows:
                        notices.append(f'Chưa tìm được căn cứ nội dung phù hợp tại mốc {date}.')
                if not temporal['groups']:
                    add_section('Nội dung nguồn tham khảo; mốc cụ thể chưa xác định',primary+official,reference=True)
                if record.get('temporal_mode')=='latest_publication':
                    # Not-yet-effective acts may answer latest publication,
                    # but must not be described as operative rules.
                    add_section('Văn bản có ngày hiệu lực sau mốc truy vấn',[w for w in official if any(day_key(w['legal_extraction'].get('effective_date')) and day_key(w['legal_extraction']['effective_date'])>g['date'] for g in temporal['groups'])],reference=True)
            if temporal['unresolved_difference']:
                notices.append('Hai nguồn có khác biệt về cùng định danh/phạm vi hoặc ngày ghi nhận; chưa đủ căn cứ đồng nhất các thông tin đó.')
            if not temporal['verified']:
                notices.append('Nội dung đã dẫn là thông tin từ nguồn; chưa xác minh đầy đủ tình trạng hiệu lực hoặc quy định áp dụng tại mốc yêu cầu.')
        else:
            # Known canonical changes are relevant even for ordinary lookups.
            # Keep the original text in the trace, not in operative answer material.
            from .WebQueryBuilder import requested_days
            day = (requested_days(record) or [''])[0]
            events = ordinary_events
            incoming = [e for e in events if e['day'] and e['day'] <= day and any(scopes_overlap(scope_key(r),e['target']) for r in primary)]
            affected = {r['evidence_id'] for r in primary if any(scopes_overlap(scope_key(r),e['target']) for e in incoming)}
            gap_rows=[r for r in raw_related if r.get('evidence_id') in gaps]
            uncertain={r['evidence_id'] for r in primary if any(not g.get('primary_node_ids') or r.get('node_id') in g['primary_node_ids'] for g in gap_rows)}
            # A word-level change must not erase the whole clause when the
            # exact quoted phrase occurs once. Do not construct a version:
            # present the original and operation as a single attributed block.
            main = [r for r in primary if r['evidence_id'] not in affected|uncertain]
            changed_documents = {e['target'][0] for e in events if e['day'] and e['day'] <= day}
            eligible_web = []
            observed_statuses = {}
            for w in official:
                ext = w['legal_extraction']
                number = str(ext.get('source_document') or '').casefold()
                if number in changed_documents:
                    continue
                eligible_web.append(w)
                if ext.get('document_status_identity_verified') and _current_observation(w, day):
                    observed_statuses.setdefault(number, set()).add(ext['document_effective_status'])

            def current_document(w):
                ext = w['legal_extraction']
                number = str(ext.get('source_document') or '').casefold()
                entry = ext.get('entry_date_evidence') or {}
                start = day_key(ext.get('effective_date')) if ext.get('document_entry_date_verified') else ''
                # A general status alone cannot resolve special start dates or transitional scope.
                return bool(observed_statuses.get(number) == {'in_force'} and start and start <= day
                            and not entry.get('exceptions') and not entry.get('has_transition'))

            main += [w for w in eligible_web if current_document(w)]
            add_section('',main)
            unverified_web = [w for w in eligible_web if not current_document(w)]
            if not primary:
                add_section('Nội dung văn bản từ nguồn chính thức, chưa xác minh hiệu lực tại mốc áp dụng', unverified_web, reference=True)
            if unverified_web or (official and not eligible_web):
                warnings.append('web_verification_incomplete')
                notices.append('Chưa xác minh được quy định từ Web còn áp dụng cho trường hợp được hỏi.')
            add_section('Nội dung bản lưu chưa xác minh đầy đủ quan hệ tác động',[r for r in primary if r['evidence_id'] in uncertain and r['evidence_id'] not in affected],reference=True)
            for row in primary:
                changes=[e for e in incoming if scopes_overlap(scope_key(row),e['target'])]
                if not changes:continue
                add_section('Nội dung bản lưu có sửa đổi/bãi bỏ — đọc cùng căn cứ tác động bên dưới',[row],reference=True)
                for e in changes:
                    add_fact(f"Căn cứ tác động, ngày hiệu lực {e['day']}: {e['quote']}",[e['evidence_id']])
            used={e['evidence_id'] for e in incoming}
            # Other related provisions can support explanation, but cannot
            # turn historical wording into an operative conclusion.
            complementary=[r for r in related if r['evidence_id'] not in used and r.get('relation_type') not in {'AMENDS','REPEALS','REPLACES'}]
            add_section('Căn cứ liên quan',complementary,reference=True)
            if self._relationship_required(record):
                for e in events:
                    if e['day'] and e['quote']:
                        add_fact(f"Sự kiện pháp lý ghi ngày hiệu lực {e['day']}: {e['quote']}",[e['evidence_id']])
        if copies:
            add_section('Nội dung văn bản từ Thư Viện Pháp Luật, chưa xác minh hiệu lực', copies, reference=True)
        allowed = list(dict.fromkeys([e for section in sections for e in section['evidence_ids']]+[e for block in fixed for e in block['evidence_ids']]))
        partial_temporal = bool(temporal and (not temporal['verified'] or not primary or not official or record.get('web_failures')))
        relation_missing = bool(gaps or (self._relationship_required(record) and not (any(f['kind']=='change' for f in temporal['facts']) if temporal else ordinary_events)))
        if relation_missing and not gaps:
            notices.append('Chưa có đủ căn cứ xác minh quan hệ pháp lý được hỏi.')
        return {'evidence_status':'candidate' if allowed else 'retrieval_error' if (record.get('internal_result') or {}).get('status')=='ERROR' and not web else 'insufficient',
                'allowed_claim_evidence_ids':allowed,'excluded_claim_evidence_ids':sorted(ids-set(allowed)), 'sections':sections,'fixed_claims':fixed,'notices':list(dict.fromkeys(notices)),
                'warnings':warnings,'temporal':temporal,'temporal_active':temporal is not None,'temporal_verified':bool(temporal and temporal['verified']),
                'partial_temporal':partial_temporal,'partial_relation_gap':relation_missing,'partial_source_verification':bool(record.get('web_failures') or 'web_verification_incomplete' in warnings or outside),'outside_corpus_evidence_ids':outside}

    def _resolve(self, state: OrchestratorState) -> OrchestratorState:
        policy = {d['intent_id']:d for d in state.web_policy}
        for record in state.intent_results:
            decision = policy[str(record['intent_id'])]
            record['web_decision'],record['web_decision_reason'] = decision['web_decision'],decision['reason']
            if not record.get('execution_eligible'):
                record['evidence_status'] = 'out_of_domain' if record.get('effective_scope')=='OUT_OF_DOMAIN' else 'scope_unresolved'
                continue
            if not self.use_web and decision['queries']:
                record['web_failures']=[{'reason':'web_disabled'}]
            result=self._select_result(record)
            record['resolution']=result
            record['evidence_status']=result['evidence_status']
            selected=set(result['allowed_claim_evidence_ids'])
            for field in ('primary_evidence','legal_context','web_sources'):
                record[field]=[e for e in record.get(field) or [] if e['evidence_id'] in selected]
        state.note('resolved: single intent-local evidence selection')
        return state

    def _synthesize(self, state: OrchestratorState) -> OrchestratorState:
        from .GroundedSynthesis import generate, LIMITATIONS, excerpt_for
        records=state.intent_results
        primary=[e for r in records for e in r.get('primary_evidence') or []]
        related=[e for r in records for e in r.get('legal_context') or []]
        web=[e for r in records for e in r.get('web_sources') or []]
        labels={e['evidence_id']:f'[{i}]' for i,e in enumerate(primary+related,1)}
        labels.update({e['evidence_id']:f'[Web {i}]' for i,e in enumerate(web,1)})
        generated,meta=generate(getattr(self.legal, "llm", None),state.question,records)
        state.synthesis_metadata=meta
        answers=[]
        for index,record in enumerate(records,1):
            resolution=record.get('resolution') or {}
            status=record.get('evidence_status','insufficient')
            claims=[];parts=[]
            def render(block):
                claims.append(block)
                return block['text'].strip()+' '+' '.join(labels[e] for e in block['evidence_ids'])
            if status=='candidate':
                rows={e['evidence_id']:e for field in ('primary_evidence','legal_context','web_sources') for e in record.get(field) or []}
                for section in resolution['sections']:
                    blocks=generated.get(section['section_id'])
                    if not blocks:
                        # Expose failure explicitly; do not lose retrieved material.
                        blocks=[{'text':excerpt_for(rows[eid]),'evidence_ids':[eid]} for eid in section['evidence_ids'] if excerpt_for(rows[eid])]
                        record['presentation_fallback']=True
                    if blocks:
                        title=section['label']
                        if section['reference_only'] and section.get('date'):
                            title += ' (tham khảo, chưa xác nhận áp dụng)'
                        elif section['reference_only'] and not title:
                            title='Nội dung tham khảo'
                        parts.append(('**'+title+'**\n\n' if title else '')+'\n\n'.join(render(b) for b in blocks))
                if resolution['fixed_claims']:
                    parts.append('\n\n'.join(render(b) for b in resolution['fixed_claims']))
                status='answered' if claims else 'insufficient'
            if status=='out_of_domain':
                topic=' '.join(str(record.get('original_query') or record.get('resolved_query') or '').split())[:240]
                parts=[f'Yêu cầu “{topic}” nằm ngoài phạm vi hỗ trợ của LexAsk. Hệ thống chỉ tra cứu pháp luật doanh nghiệp, thuế GTGT, thuế TNDN và quản lý thuế Việt Nam.']
            elif not parts:
                parts=[LIMITATIONS.get(status,LIMITATIONS['insufficient'])]
            if record.get('presentation_fallback'):
                parts.append('Không hoàn tất phần diễn đạt tự động; nội dung trên là trích đoạn trực tiếp từ nguồn đã chọn.')
            parts.extend(resolution.get('notices') or [])
            record['answer']='\n\n'.join(parts)
            record['claims']=claims;record['evidence_status']=status
            record['execution_status']='COMPLETED' if status=='answered' else 'SKIPPED' if status in {'out_of_domain','scope_unresolved'} else 'ERROR' if status=='retrieval_error' else 'INSUFFICIENT'
            heading=f"### {index}. {record.get('original_query') or record.get('resolved_query') or ''}\n\n" if len(records)>1 else ''
            answers.append(heading+record['answer'])
        state.final_answer='\n\n'.join(answers)
        state.web_sources=web
        state.claim_evidence_review={'status':'structural_validation_only','claims':[{'intent_id':r['intent_id'],**c} for r in records for c in r.get('claims') or []]}
        state.note(f"synthesis: {meta['status']}; calls={meta['calls']}")
        return state

    def run(
        self,
        planner_output: dict[str, Any] | None = None,
        safety_result: dict[str, Any] | None = None,
        conversation_state: dict[str, Any] | None = None,
        query_time: str = "",
    ) -> dict[str, Any]:
        """Execute the validated plan and synthesize one response."""
        planner_plan = planner_output if isinstance(planner_output, dict) else {}
        base = {"planner_plan": planner_plan, "safety_gate": safety_result if isinstance(safety_result, dict) else {"intents": []}}
        if planner_plan.get("planner_contract") != "unified_v1" or planner_plan.get("planner_error"):
            return {**base, "answer": "", "route": "error", "execution_status": "FAILED", "failure_stage": "planner", "failure_reason": "invalid_contract", "trace": ["planner: invalid contract"]}
        safety = base["safety_gate"]
        interaction = planner_plan.get("interaction_type")
        if planner_plan.get("pending_action") == "CANCEL_PENDING":
            return {**base, "answer": "Đã hủy yêu cầu đang chờ làm rõ. Bạn có thể đặt câu hỏi mới.",
                    "route": "interaction", "execution_status": "COMPLETED", "intent_results": [], "trace": ["pending request cancelled"]}
        if interaction in {"GREETING", "THANKS", "GOODBYE", "CAPABILITY_QUERY"}:
            messages = {
                "GREETING": "Xin chào! Tôi có thể hỗ trợ bạn tra cứu pháp luật doanh nghiệp và thuế Việt Nam.",
                "THANKS": "Rất vui được hỗ trợ bạn. Bạn có thể tiếp tục đặt câu hỏi pháp luật.",
                "GOODBYE": "Cảm ơn bạn đã sử dụng LexAsk. Hẹn gặp lại!",
                "CAPABILITY_QUERY": "Tôi hỗ trợ tra cứu pháp luật doanh nghiệp và thuế Việt Nam, gồm thủ tục đăng ký kinh doanh, quy định thuế, điều khoản pháp luật và thông tin hiệu lực khi có đủ căn cứ. Bạn có thể đặt câu hỏi bằng ngôn ngữ tự nhiên.",
            }
            return {**base, "answer": messages[interaction], "route": "interaction",
                    "execution_status": "COMPLETED", "intent_results": [], "trace": ["non-legal interaction"]}
        stage = "execution"
        try:
            merged = self.merge_execution_eligibility(planner_plan, safety)
            needs_clarification = bool(planner_plan.get("needs_clarification")) or any(
                i.get("needs_clarification") or i.get("query_status") == "NEEDS_CLARIFICATION"
                for i in merged if i.get("effective_scope") != "OUT_OF_DOMAIN")
            with RuntimeStage("anchor_routing"):
                execution = merged if needs_clarification else self._route_intents(merged, query_time=query_time)
            state = OrchestratorState(
                question=str(planner_plan.get("original_query") or ""),
                planner_plan=planner_plan,
                planner_state=conversation_state if isinstance(conversation_state, dict) else None,
                query_time=query_time,
            )
            state.intent_results = execution
            state.note("planner output accepted")
            state.note("scope safety result accepted")
            state.note("execution eligibility merged")
            if not needs_clarification:
                state.note("anchor verification and lane selection completed")
            clarification_items = [
                item for item in execution
                if isinstance(item, dict) and item.get("effective_scope") != "OUT_OF_DOMAIN" and (
                    item.get("needs_clarification") is True
                    or item.get("clarification_required") is True
                    or str(item.get("query_status") or "").upper() == "NEEDS_CLARIFICATION"
                )
            ]
            root_needs_clarification = (
                planner_plan.get("needs_clarification") is True
                or str(planner_plan.get("query_status") or "").upper() == "NEEDS_CLARIFICATION"
            )
            if root_needs_clarification or clarification_items:
                question = str(
                    planner_plan.get("clarification_question")
                    or next((item.get("clarification_question") for item in clarification_items
                             if item.get("clarification_question")), "")
                ).strip()
                state.final_answer = question or "Vui lòng làm rõ yêu cầu pháp lý trước khi tra cứu."
                state.route = "clarification"
                state.note("clarification: early return")
                return {
                    **base, "answer": state.final_answer, "route": "clarification",
                    "execution_status": "CLARIFICATION_REQUIRED", "per_intent": execution,
                    "intent_results": execution, "trace": state.trace,
                    "clarification_question": state.final_answer,
                }
            stage = "internal"
            # Required Web queries are known after Planner/safety/anchor routing.
            # Workers only fetch; the orchestrator alone mutates intent state.
            from .WebQueryBuilder import build_web_queries
            required_queries = [q
                                for r in state.intent_results if r.get("execution_eligible")
                                and not r.get("needs_clarification") and r.get("query_status") == "READY"
                                and (self._freshness_required(r) or r.get('requires_freshness') is True or self._relationship_required(r))
                                for q in build_web_queries(r)] if self.use_web else []
            required_queries = [q for q in required_queries if q]
            prefetched = {}
            if required_queries:
                from concurrent.futures import ThreadPoolExecutor
                def required_web():
                    with RuntimeStage("required_web_prefetch"):
                        return self._fetch_web_queries(required_queries)
                with ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(contextvars.copy_context().run, required_web)
                    with RuntimeStage("internal_retrieval"):
                        self._run_internal(state)
                    prefetched = future.result()
            else:
                with RuntimeStage("internal_retrieval"):
                    self._run_internal(state)
            stage = "web_decision"
            with RuntimeStage("web_decision"):
                state.web_policy = self._web_decisions(state)
                self._emit_web_decision(state)
            next_stage = "web" if self.use_web and self._web_targets(state) else "synthesize"
            if next_stage == "web":
                stage = "web"
                with RuntimeStage("web_stage"):
                    self._run_web(state, prefetched=prefetched)
            stage = "resolution"
            with RuntimeStage("resolution"):
                self._resolve(state)
            stage = "synthesis"
            with RuntimeStage("synthesis"):
                self._synthesize(state)
            statuses = [r.get("evidence_status") for r in state.intent_results]
            errors = {"retrieval_error", "synthesis_failed"}
            all_failed = bool(statuses) and all(x in errors for x in statuses)
            primary = [e for r in state.intent_results for e in (r.get("primary_evidence") or [])]
            related = [e for r in state.intent_results for e in (r.get("legal_context") or [])]
            result = {
                **base, "answer": state.final_answer, "route": "error" if all_failed else (state.route or next_stage),
                "execution_status": "FAILED" if all_failed else ("PARTIAL" if any(x in errors for x in statuses) else "COMPLETED"),
                "per_intent": state.intent_results, "intent_results": state.intent_results,
                "trace": state.trace, "evidence": primary + related, "primary_evidence": primary, "legal_context": related,
                "web_sources": state.web_sources, "claim_evidence_review": state.claim_evidence_review,
                "synthesis_metadata": state.synthesis_metadata, "planner_state": conversation_state or {},
                "metadata": _field(state.internal_answer, "metadata", {}) or {},
            }
            if all_failed:
                result["failure_stage"] = "synthesis" if "synthesis_failed" in statuses else "retrieval"
            return result
        except Exception as exc:
            return {**base, "answer": "Không thể hoàn tất xử lý do lỗi kỹ thuật.",
                    "route": "error", "execution_status": "FAILED", "failure_stage": stage,
                    "failure_reason": type(exc).__name__, "upstream_status": getattr(exc, "status_code", None), "per_intent": locals().get("execution", []),
                    "intent_results": locals().get("state", OrchestratorState()).intent_results,
                    "trace": locals().get("state", OrchestratorState()).trace + [f"{stage}: failed"]}


    def _emit_web_decision(self, state: OrchestratorState) -> None:
        if self.tracer is not None:
            from .tracing import OK, SKIPPED
            self.tracer.emit("web_decision", OK if self.use_web and self._web_targets(state) else SKIPPED,
                             reason="per_intent_web_policy", data={"enabled": self.use_web, "decisions": state.web_policy})


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """Đọc field từ object HOẶC dict (LangGraph serialize -> dict)."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)



__all__ = ["Orchestrator", "OrchestratorState"]