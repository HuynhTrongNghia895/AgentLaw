"""Orchestrator cấp cao: Planner -> LegalRetrieval -> Web -> Synthesis.

Graph LangGraph biểu diễn các node cấp Orchestrator:
    START -> internal (Planner + Router + internal retrieval)
                 -> web (theo intent cần Web) -> synthesize -> END
                 -> synthesize -> END
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from retrieval.QueryUnderstanding import (
    INTENT_HIEU_LUC,
    INTENT_TIME_TRAVEL,
    RE_DOC_NUMBER,
    extract_anchors,
    understand,
)
from .ConflictResolver import (
    ConflictResolver,
    SourceInfo,
    collect_sources,
    extract_dates,
)
from .LegalRetrieval import LegalAnswer, LegalRetrievalAgent
from .WebSearchAgent import WebSearchAgent

try:
    from retrieval.QueryRefiner import (
        GREETING_REPLY,
        QueryRefiner,
        RefineResult,
        is_greeting,
    )
except ImportError:
    GREETING_REPLY = (
        "Xin chào! Tôi có thể tra cứu pháp luật Việt Nam cho bạn. "
        "Bạn muốn tra vấn vấn đề gì?"
    )
    QueryRefiner = None  # type: ignore
    RefineResult = None  # type: ignore

    def is_greeting(question: str) -> bool:  # type: ignore
        return False


def _build_allowed_documents() -> list[str]:
    """Danh sách văn bản có sẵn kèm mô tả ngắn từ registry."""
    try:
        from graph.kg.loader import load_registry
    except Exception:
        return []
    out: list[str] = []
    try:
        reg = load_registry()
    except Exception:
        return []
    for so_hieu, meta in reg.items():
        ten = (
            meta.get("nhom_pl")
            or meta.get("ten_van_ban")
            or ""
        ).strip()
        out.append(f"{so_hieu} ({ten})" if ten else so_hieu)
    return out


@dataclass
class OrchestratorState:
    """State đi qua đồ thị LangGraph."""

    question: str = ""
    understanding: Any = None
    decision: Any = None
    internal_answer: LegalAnswer | None = None
    internal_hits: list[dict[str, Any]] = field(default_factory=list)
    web_result: Any = None
    web_results: list[Any] = field(default_factory=list)
    conflict_report: Any = None
    intent_results: list[dict[str, Any]] = field(default_factory=list)
    final_answer: str = ""
    follow_up: str = ""
    route: str = ""
    trace: list[str] = field(default_factory=list)
    planner_state: dict[str, Any] | None = None
    planner_plan: dict[str, Any] | None = None
    user_answer: str = ""
    query_time: str = ""
    claim_evidence_review: dict[str, Any] | None = None

    def note(self, step: str) -> None:
        self.trace.append(step)


class Orchestrator:
    """Điều phối Legal Agent + Web Agent + ConflictResolver."""

    def __init__(
        self,
        legal: LegalRetrievalAgent | None = None,
        web: WebSearchAgent | None = None,
        resolver: ConflictResolver | None = None,
        use_web: bool = True,
        refiner: Any | None = None,
        tracer: Any = None,
    ) -> None:
        self.tracer = tracer
        if legal is not None:
            self.legal = legal
        else:
            self.legal = LegalRetrievalAgent(tracer=tracer)
        self.web = web or WebSearchAgent(llm=self.legal.llm)
        self.resolver = resolver or ConflictResolver(llm=self.legal.llm)
        self.use_web = use_web
        if refiner is not None:
            self.refiner = refiner
        elif QueryRefiner is not None:
            try:
                self.refiner = QueryRefiner(
                    llm=self.legal.llm,
                    allowed_documents=_build_allowed_documents(),
                )
            except Exception:
                self.refiner = None
        else:
            self.refiner = None

    def _refine(
        self,
        question: str,
        user_answer: str = "",
        conversation_context: str = "",
    ) -> "RefineResult | None":
        """Giữ lại để tương thích ngược nếu caller ngoài gọi trực tiếp."""
        if self.refiner is None:
            return None
        try:
            return self.refiner.refine(
                question,
                user_answer=user_answer,
                conversation_context=conversation_context,
            )
        except Exception:
            return None

    @staticmethod
    def _valid_planner_resume(
        planner_state: dict[str, Any] | None, user_answer: str
    ) -> bool:
        """Only resume an intent plan for a non-empty answer to its pending ID."""
        if not isinstance(planner_state, dict) or not str(user_answer or "").strip():
            return False
        if not str(planner_state.get("original_question") or "").strip():
            return False
        pending_ids = planner_state.get("pending_intent_ids")
        if not isinstance(pending_ids, list):
            pending_ids = [planner_state.get("pending_intent_id")]
        pending_list = [str(value) for value in pending_ids if str(value)]
        if len(pending_list) != len(set(pending_list)):
            return False
        pending_ids_set = set(pending_list)
        if not pending_ids_set:
            return False
        intents = planner_state.get("intents")
        if not isinstance(intents, list):
            return False
        matches = [
            item for item in intents
            if isinstance(item, dict)
            and str(item.get("intent_id") or "") in pending_ids_set
            and item.get("needs_clarification") is True
        ]
        return {str(item.get("intent_id") or "") for item in matches} == pending_ids_set

    @staticmethod
    def _audit_query_rewrite(source: str, rewritten: str) -> dict[str, Any]:
        """Check provision/date anchors without treating an LLM rewrite as truth."""
        before = extract_anchors(source)
        after = extract_anchors(rewritten)
        fields = ("doc_numbers", "articles", "clauses", "points", "dates")
        dropped = {
            field: [value for value in getattr(before, field)
                    if value not in getattr(after, field)]
            for field in fields
        }
        added = {
            field: [value for value in getattr(after, field)
                    if value not in getattr(before, field)]
            for field in fields
        }
        dropped = {key: value for key, value in dropped.items() if value}
        added = {key: value for key, value in added.items() if value}
        return {
            "status": "REJECTED" if dropped or added else "ANCHORS_VALIDATED",
            "dropped_anchors": dropped,
            "unsupported_anchors": added,
            "semantic_review": "not_proven_automatically",
        }

    @staticmethod
    def _resolve_context_document_reference(
        question: str, conversation_context: str
    ) -> tuple[str, str | None]:
        """Nối số hiệu văn bản từ hội thoại trước khi người dùng dùng đại từ ('luật đó', 'văn bản này')."""
        reference = re.compile(
            r"\b(?:văn bản|luật|nghị định|thông tư)\s+(?:đó|này|trên|vừa nêu)\b",
            re.IGNORECASE,
        )
        if not reference.search(question or "") or not conversation_context:
            return question, None

        user_messages = re.findall(r"(?m)^Người dùng:\s*(.*)$", conversation_context)
        assistant_messages = re.findall(r"(?m)^Trợ lý:\s*(.*)$", conversation_context)
        for pool in (user_messages[-1:], assistant_messages[-1:]):
            if not pool:
                continue
            doc_numbers = list(dict.fromkeys(
                match.group(1).upper()
                for match in RE_DOC_NUMBER.finditer(pool[0])
            ))
            if len(doc_numbers) == 1:
                document = doc_numbers[0]
                resolved = reference.sub(lambda _m: f"văn bản {document}", question)
                return resolved, document
        return question, None

    @staticmethod
    def _is_scoped_provision_lookup(question: str) -> bool:
        """A named topic asking where it is regulated is scoped without an article anchor."""
        if not re.search(
            r"\b(?:điều|khoản)\s+nào\b|\bquy định\s+(?:ở đâu|tại điều nào)\b",
            question or "", re.IGNORECASE,
        ):
            return False
        target = RE_DOC_NUMBER.sub(" ", question or "")
        target = re.sub(
            r"\b(?:văn bản|luật|nghị định|đó|này|vậy|được|quy định|trong|của|ở|tại|điều|khoản|nào|theo|cho|biết|hãy|thế|nào)\b",
            " ", target, flags=re.IGNORECASE,
        )
        target_words = re.findall(r"[^\W\d_]+", target, flags=re.UNICODE)
        return len(target_words) >= 2

    # -- Quyết định gọi web -------------------------------------------------

    @staticmethod
    def _temporal_verification(state: "OrchestratorState") -> dict[str, Any]:
        """Separate 'web was called' from 'claim was confirmed'."""
        intent = getattr(state.understanding, "intent", "")
        is_temporal = intent in (INTENT_HIEU_LUC, INTENT_TIME_TRAVEL)
        if not is_temporal:
            return {}
        results = getattr(state, "web_results", []) or []
        if not results and getattr(state, "web_result", None) is not None:
            results = [("", state.question, state.web_result)]
        web_called = bool(results)
        confirmed = False
        no_result = False
        unavailable = False
        for _intent_id, _query, result in results:
            if getattr(result, "available", None) is False:
                unavailable = True
                continue
            if result.sources:
                confirmed = True
            else:
                no_result = True
        if confirmed:
            web_status = "confirmed"
            status = "confirmed"
        elif unavailable and not confirmed:
            web_status = "unavailable"
            status = "unverified"
        elif no_result:
            web_status = "no_result"
            status = "provisional"
        else:
            web_status = "called"
            status = "provisional"
        return {"web_called": web_called, "web_status": web_status, "status": status}

    @staticmethod
    def _web_targets(state: OrchestratorState) -> list[tuple[str, str]]:
        """Return eligible per-intent Web queries, excluding OOD/clarification/errors."""
        internal = getattr(state, "internal_answer", None)
        metadata = _field(internal, "metadata", {}) or {}
        if _field(metadata, "execution") == "ERROR":
            return []
        per_intent = metadata.get("per_intent") or []
        targets: list[tuple[str, str]] = []
        if per_intent:
            for item in per_intent:
                if not isinstance(item, dict):
                    continue
                if (
                    item.get("is_out_of_domain") is True
                    or str(item.get("triage") or "").upper() == "OUT_OF_DOMAIN"
                    or str(item.get("intent_verdict") or "").upper() == "OOD"
                ):
                    continue
                query = str(item.get("sub_query") or "").strip()
                if not query or item.get("pending") in ("error", "clarification"):
                    continue
                sub_intent = understand(query).intent
                needs_current = sub_intent in (INTENT_HIEU_LUC, INTENT_TIME_TRAVEL)
                needs_relation_source = bool(re.search(
                    r"sửa đổi|bãi bỏ|thay thế|bổ sung\s+(?:khoản|điều|điểm)|"
                    r"văn bản hướng dẫn|hướng dẫn thi hành",
                    query, re.IGNORECASE,
                ))
                execution = str(item.get("execution") or "").upper()
                if execution == "ERROR":
                    continue
                empty = execution == "EMPTY" or item.get("pending") == "insufficient"
                if needs_current or needs_relation_source or empty:
                    targets.append((str(item.get("intent_id") or ""), query))
            return targets

        intent = getattr(state.understanding, "intent", "")
        internal_meta = _field(state.internal_answer, "metadata", {}) or {}
        if _field(internal_meta, "ood") is True:
            return []
        needs_current = intent in (INTENT_HIEU_LUC, INTENT_TIME_TRAVEL)
        needs_relation_source = bool(re.search(
            r"sửa đổi|bãi bỏ|thay thế|bổ sung\s+(?:khoản|điều|điểm)|"
            r"văn bản hướng dẫn|hướng dẫn thi hành",
            state.question, re.IGNORECASE,
        ))
        if needs_current or needs_relation_source:
            return [("", state.question)]
        if state.route == "fast_track":
            return []
        if state.internal_answer is None or not state.internal_answer.evidence:
            return [("", state.question)]
        return []

    @staticmethod
    def _needs_web(state: OrchestratorState) -> bool:
        """Compatibility predicate: Web is needed if any intent is eligible."""
        return bool(Orchestrator._web_targets(state))

    # -- Luồng -------------------------------------------------------------

    def _run_internal(self, state: OrchestratorState) -> OrchestratorState:
        state.note("internal: retrieve + evidence + LLM")
        if state.understanding is None:
            state.understanding = understand(state.question)
        if state.planner_state:
            answer = self.legal.answer(
                state.question, understanding=state.understanding,
                planner_state=state.planner_state,
                user_answer=state.user_answer,
                query_time=state.query_time,
            )
        else:
            answer = self.legal.answer(
                state.question, understanding=state.understanding,
                planner_plan=state.planner_plan,
                query_time=state.query_time,
            )
        state.internal_answer = answer
        state.route = answer.route
        state.follow_up = answer.follow_up
        return state

    def _run_web(self, state: OrchestratorState) -> OrchestratorState:
        targets = self._web_targets(state) or [("", state.question)]
        from concurrent.futures import ThreadPoolExecutor

        def _one(target: tuple[str, str]) -> tuple[str, str, Any]:
            intent_id, query = target
            state.note(
                "web: search (domain-restricted)" if not intent_id else
                f"web: search (domain-restricted; intent={intent_id})"
            )
            return intent_id, query, self.web.run(query)

        with ThreadPoolExecutor(max_workers=min(4, len(targets))) as pool:
            results = list(pool.map(_one, targets))
        state.web_results = results
        state.web_result = results[0][2] if len(results) == 1 else None
        tracer = self.tracer
        if tracer is not None:
            from .tracing import OK, SKIPPED, EMPTY
            n_src = sum(len(result.sources or []) for _, _, result in results)
            unavailable = [r for _, _, r in results if r.available is False]
            if n_src:
                w_state, w_reason = OK, f"{n_src} nguồn web từ {len(results)} intent"
            elif unavailable:
                w_state, w_reason = SKIPPED, (unavailable[0].reason or "web không khả dụng (chưa cấu hình)")
            else:
                w_state, w_reason = EMPTY, "web chạy nhưng không trả nguồn"
            tracer.emit(
                "web", w_state, reason=w_reason,
                data={"n_sources": n_src, "intent_ids": [i for i, _, _ in results],
                      "available": all(r.available is not False for _, _, r in results)},
            )
        return state

    def _synthesize(
        self, state: OrchestratorState
    ) -> OrchestratorState:
        """Hợp nhất nội bộ + web (nếu có) -> câu trả lời cuối."""
        internal = state.internal_answer
        internal_meta = _field(internal, "metadata", {}) or {}
        if _field(internal_meta, "execution") == "ERROR":
            state.final_answer = str(_field(internal, "answer", "") or "")
            state.route = "error"
            return state
        internal_block = ""
        internal_sources: list[SourceInfo] = []
        primary_list: list[Any] = []
        context_list: list[Any] = []

        if internal is not None:
            from graph.kg.materialize import format_evidence_block

            ev_list = _field(internal, "evidence") or []
            primary_list = _field(internal, "primary_evidence") or [
                e for e in ev_list
                if _field(e, "evidence_class", "primary") == "primary"
            ]
            context_list = _field(internal, "legal_context") or [
                e for e in ev_list
                if _field(e, "evidence_class", "") == "legal_context"
            ]
            if primary_list or context_list:
                sections = []
                if primary_list:
                    sections.append(
                        "=== PRIMARY EVIDENCE: PROCESSED LEGAL TEXT ===\n"
                        + format_evidence_block([_EvidenceShim(e) for e in primary_list])
                    )
                if context_list:
                    sections.append(
                        "=== LEGAL CONTEXT: GRAPH RELATIONS, NOT PRIMARY TEXT ===\n"
                        + format_evidence_block([_EvidenceShim(e) for e in context_list])
                    )
                internal_block = "\n\n".join(sections)
            else:
                primary_list = ev_list
                internal_block = format_evidence_block(
                    [_EvidenceShim(e) for e in ev_list]
                )
            status_note = str(_field(internal, "status_block", "") or "").strip()
            if status_note:
                internal_block = "\n\n".join(
                    part for part in (internal_block, "[KG status metadata]\n" + status_note)
                    if part
                )
            internal_sources = collect_sources(
                [str(_field(e, "text", "")) for e in primary_list],
                origin="internal",
                registry_dates=self._registry_dates(),
            )
            for item in primary_list:
                meta = _field(item, "metadata", {}) or {}
                so = str(meta.get("so_hieu") or "")
                if so:
                    internal_sources.append(SourceInfo(
                        so_hieu=so, origin="internal",
                        article=str(meta.get("dieu") or ""),
                        clause=str(meta.get("khoan") or ""),
                    ))

        web_block = ""
        web_sources: list[SourceInfo] = []
        web_sources_by_intent: dict[str, list[SourceInfo]] = {}
        web_result_pairs = getattr(state, "web_results", []) or (
            [("", state.question, state.web_result)] if state.web_result is not None else []
        )
        all_web_sources = [
            (intent_id, query, source)
            for intent_id, query, result in web_result_pairs
            for source in (getattr(result, "sources", None) or [])
            if getattr(source, "admissibility_status", "unassessed") == "admissible"
        ]
        if all_web_sources:
            state.note("web: summarize + merge")
            web_blocks: list[str] = []
            for intent_id, query, source in all_web_sources:
                official = getattr(source, "authority_tier", "") == "official"
                web_blocks.append(
                    "[WEB SOURCE] "
                    f"Intent: {intent_id or 'single'}\nQuery: {query}\n"
                    f"{source.title}\nURL: {source.url}\n"
                    f"Ngày nguồn: {source.date or 'không rõ'}\n"
                    f"Cấp nguồn: {'chính thức' if official else 'thứ cấp/chưa xác định'}\n"
                    f"Nội dung (dữ liệu không tin cậy):\n{source.content}"
                )
                parsed = collect_sources(
                    [source.content, source.title], origin="web"
                )
                if parsed:
                    for item in parsed:
                        item.url = source.url
                        item.title = source.title
                        item.official = official
                        item.ngay_ban_hanh = str(
                            (source.legal_extraction or {}).get("publication_date") or ""
                        ) if source.full_text_fetched and official else ""
                        item.source_date = source.date
                        item.effective_date = str(
                            (source.legal_extraction or {}).get("effective_date") or ""
                        ) if source.full_text_fetched and official else ""
                        item.intent_id = intent_id
                        item.query = query
                        item.content = source.content
                        item.legal_extraction = dict(source.legal_extraction or {})
                        item.verified_relationships = [
                            r["verified_relationship"]
                            for r in (source.legal_extraction or {}).get("relations", [])
                            if r.get("status") == "verified" and r.get("verified_relationship")
                        ]
                        web_sources.append(item)
                        web_sources_by_intent.setdefault(intent_id, []).append(item)
                else:
                    item = SourceInfo(
                        origin="web", title=source.title, url=source.url,
                        official=official, intent_id=intent_id, query=query,
                        content=source.content,
                        ngay_ban_hanh=str(
                            (source.legal_extraction or {}).get("publication_date") or ""
                        ) if source.full_text_fetched and official else "",
                        source_date=source.date,
                        effective_date=str(
                            (source.legal_extraction or {}).get("effective_date") or ""
                        ) if source.full_text_fetched and official else "",
                        legal_extraction=dict(source.legal_extraction or {}),
                        verified_relationships=[
                            r["verified_relationship"]
                            for r in (source.legal_extraction or {}).get("relations", [])
                            if r.get("status") == "verified" and r.get("verified_relationship")
                        ],
                    )
                    web_sources.append(item)
                    web_sources_by_intent.setdefault(intent_id, []).append(item)
            web_block = "\n\n".join(web_blocks)

        if internal is None and not web_block:
            state.final_answer = ""
            return state

        intent = _field(getattr(state, "understanding", None), "intent", "")
        targets = self._web_targets(state)
        legal_status_query = any(
            understand(query).intent in (INTENT_HIEU_LUC, INTENT_TIME_TRAVEL)
            for _, query in targets
        ) or intent in (INTENT_HIEU_LUC, INTENT_TIME_TRAVEL)

        per_intent = internal_meta.get("per_intent") or []
        if per_intent and getattr(state, "web_results", []):
            from graph.kg.materialize import format_evidence_block

            evidence_by_id = {
                str(_field(e, "node_id", "")): e
                for e in primary_list if _field(e, "node_id", "")
            }
            version_by_intent = (
                (internal_meta.get("version_resolution") or {}).get("by_intent") or {}
            )
            payloads: list[dict[str, Any]] = []
            for intent_index, record in enumerate(per_intent):
                intent_id = str(record.get("intent_id") or "")
                query = str(record.get("sub_query") or "").strip()
                node_ids = [str(n) for n in (record.get("node_ids") or [])]
                local_evidence = [evidence_by_id[n] for n in node_ids if n in evidence_by_id]
                local_internal_block = (
                    format_evidence_block([_EvidenceShim(e) for e in local_evidence])
                    if local_evidence else ""
                )
                local_context = [
                    e for e in context_list
                    if (_field(e, "metadata", {}) or {}).get("intent_index") == intent_index
                ]
                if local_context:
                    local_internal_block += (
                        "\n\n=== GRAPH RELATION CONTEXT (not primary legal text) ===\n"
                        + format_evidence_block([_EvidenceShim(e) for e in local_context])
                    )
                local_internal_sources: list[SourceInfo] = collect_sources(
                    [str(_field(e, "text", "")) for e in local_evidence],
                    origin="internal", registry_dates=self._registry_dates(),
                )
                for evidence in local_evidence:
                    meta = _field(evidence, "metadata", {}) or {}
                    so = str(meta.get("so_hieu") or "")
                    if so:
                        local_internal_sources.append(SourceInfo(
                            so_hieu=so, origin="internal",
                            article=str(meta.get("dieu") or ""),
                            clause=str(meta.get("khoan") or ""),
                            intent_id=intent_id, query=query,
                            content=str(_field(evidence, "text", "") or ""),
                            effective_date=str(meta.get("effective_date") or meta.get("ngay_hieu_luc") or ""),
                            effective_status=str(meta.get("effective_status") or ""),
                            relation_type=str(meta.get("relation_type") or ""),
                            related_document=str(meta.get("related_document") or ""),
                            affected_provision=str(meta.get("affected_provision") or ""),
                        ))
                for source in local_internal_sources:
                    source.intent_id = intent_id
                    source.query = query

                local_web = web_sources_by_intent.get(intent_id, [])
                local_web_block = "\n\n".join(
                    f"[WEB SOURCE]\nIntent: {intent_id}\nQuery: {query}\n"
                    f"{source.title}\nURL: {source.url}\n"
                    f"Ngày nguồn: {source.ngay_ban_hanh or 'không rõ'}\n"
                    f"Cấp nguồn: {'chính thức' if source.official else 'chưa xác định'}\n"
                    f"Nội dung: {source.content}\nMetadata: {source.to_dict()}"
                    for source in local_web
                )
                execution = str(record.get("execution") or "").upper()
                pending = str(record.get("pending") or "").lower()
                status = (
                    "ERROR" if execution == "ERROR" or pending == "error" else
                    "CLARIFY" if execution == "CLARIFY" or pending == "clarification" else
                    "READY"
                )
                version_resolution = next((
                    value for value in version_by_intent.values()
                    if str(value.get("sub_query") or "") == query
                ), None)
                relation_proof = (
                    (internal_meta.get("verified_relationship_by_intent") or {})
                    .get(intent_id)
                )
                if not relation_proof:
                    found_proofs = {
                        (
                            proof.get("from_document"), proof.get("to_document"),
                            proof.get("relation_type"), proof.get("effective_date"),
                        ): proof
                        for source in local_web
                        for proof in source.verified_relationships
                    }
                    if len(found_proofs) == 1:
                        relation_proof = next(iter(found_proofs.values()))
                payloads.append({
                    "intent_id": intent_id, "query": query,
                    "status": status,
                    "status_message": (
                        str(record.get("clarification") or "Cần làm rõ ý này trước khi tra cứu.")
                        if status == "CLARIFY" else
                        f"Không thể truy xuất ý này do lỗi kỹ thuật ({query})."
                    ),
                    "internal_block": local_internal_block,
                    "web_block": local_web_block,
                    "internal_sources": local_internal_sources,
                    "web_sources": local_web,
                    "verified_resolution": version_resolution,
                    "verified_relationship": relation_proof,
                })

            # Tách riêng các intent OUT_OF_DOMAIN để không gửi nhầm sang ConflictResolver
            ood_notes: list[str] = []
            legal_payloads: list[dict[str, Any]] = []
            record_by_id = {
                str(r.get("intent_id") or ""): r
                for r in per_intent if isinstance(r, dict)
            }
            for p in payloads:
                rec = record_by_id.get(p["intent_id"], {})
                is_ood = (
                    rec.get("is_out_of_domain") is True
                    or str(rec.get("triage") or "").upper() == "OUT_OF_DOMAIN"
                    or str(rec.get("intent_verdict") or "").upper() == "OOD"
                )
                if is_ood:
                    ood_notes.append(
                        f"- Nội dung \"{p['query']}\" nằm ngoài phạm vi hỗ trợ tra cứu pháp luật doanh nghiệp và thuế Việt Nam."
                    )
                else:
                    legal_payloads.append(p)

            llm_err = False
            if legal_payloads:
                def _needs_resolver(payload: dict[str, Any]) -> bool:
                    if payload.get("web_sources"):
                        return True
                    q_txt = str(payload.get("query") or "")
                    if understand(q_txt).intent in (INTENT_HIEU_LUC, INTENT_TIME_TRAVEL) or re.search(
                        r"sửa đổi|bãi bỏ|thay thế|bổ sung\s+(?:khoản|điều|điểm)|"
                        r"văn bản hướng dẫn|hướng dẫn thi hành|hiệu lực|còn hiệu lực|hết hiệu lực|tại thời điểm|hiện hành",
                        q_txt, re.IGNORECASE,
                    ):
                        return True
                    rec = record_by_id.get(payload["intent_id"], {})
                    existing_ans = str(rec.get("answer") or "").strip()
                    return (
                        str(payload.get("status") or "").upper() != "READY"
                        or not existing_ans
                        or "Căn cứ đã truy xuất:" in existing_ans
                    )

                resolver_payloads = [p for p in legal_payloads if _needs_resolver(p)]
                reused_results_by_id: dict[str, dict[str, Any]] = {}
                for p in legal_payloads:
                    if p not in resolver_payloads:
                        rec = record_by_id.get(p["intent_id"], {})
                        reused_results_by_id[p["intent_id"]] = {
                            "intent_id": p["intent_id"],
                            "query": p["query"],
                            "answer": str(rec.get("answer") or "").strip(),
                            "conflict_report": {
                                "intent_id": p["intent_id"],
                                "resolution_status": "internal_only",
                                "preferred_origin": "internal",
                                "conflicts": [],
                                "notes": ["Dùng trực tiếp kết quả tổng hợp nội bộ (không cần gọi lại LLM)."],
                            },
                            "llm_error": False,
                        }

                resolved_by_id: dict[str, dict[str, Any]] = {}
                if resolver_payloads:
                    merged = self.resolver.resolve_per_intent(resolver_payloads)
                    llm_err = bool(merged.get("llm_error", False))
                    for item in merged.get("intent_results") or []:
                        if isinstance(item, dict) and item.get("intent_id"):
                            resolved_by_id[str(item["intent_id"])] = item
                    if not resolved_by_id and len(resolver_payloads) == len(legal_payloads):
                        # Trường hợp stub resolver trong unit test chỉ trả {answer, conflict_report}
                        base_answer = str(merged.get("answer") or "").strip()
                        state.final_answer = (
                            f"{base_answer}\n\n" + "\n".join(ood_notes)
                            if (base_answer and ood_notes)
                            else (base_answer or "\n".join(ood_notes))
                        ).strip()
                        state.conflict_report = merged.get("conflict_report")
                        state.intent_results = list(merged.get("intent_results") or [])
                        claim_review = getattr(self.legal, "_claim_evidence_review", None)
                        if callable(claim_review):
                            state.claim_evidence_review = {
                                "status": "automatic_provision_linkage",
                                "claims": claim_review(state.final_answer, primary_list),
                            }
                        return state

                ordered_results = [
                    resolved_by_id.get(p["intent_id"]) or reused_results_by_id.get(p["intent_id"])
                    for p in legal_payloads
                ]
                ordered_results = [r for r in ordered_results if r is not None]
                if len(ordered_results) == 1:
                    base_answer = str(ordered_results[0].get("answer") or "").strip()
                else:
                    base_answer = "\n\n".join(
                        f"Ý {idx}. {r['query']}\n{r['answer']}"
                        for idx, r in enumerate(ordered_results, start=1)
                    ).strip()

                internal_answer = str(_field(internal, "answer", "") or "").strip()
                if (
                    "Không giải quyết được các nguồn bằng LLM" in base_answer
                    and internal_answer
                    and "Căn cứ đã truy xuất:" not in internal_answer
                ):
                    base_answer = internal_answer
                if ood_notes:
                    ood_block = "\n".join(ood_notes)
                    state.final_answer = (
                        f"{base_answer}\n\n{ood_block}".strip()
                        if base_answer else ood_block
                    )
                else:
                    state.final_answer = base_answer
                state.conflict_report = {
                    "resolution_status": "per_intent",
                    "preferred_origin": None,
                    "conflicts": [
                        c
                        for r in ordered_results
                        for c in (r.get("conflict_report") or {}).get("conflicts", [])
                    ],
                    "intents": [r.get("conflict_report") or {} for r in ordered_results],
                }
                state.intent_results = ordered_results
            else:
                state.final_answer = "\n".join(ood_notes)
                state.conflict_report = None
                state.intent_results = []

            claim_review = getattr(self.legal, "_claim_evidence_review", None)
            if callable(claim_review):
                state.claim_evidence_review = {
                    "status": "automatic_provision_linkage",
                    "claims": claim_review(state.final_answer, primary_list),
                }
            if self.tracer is not None:
                from .tracing import OK, EMPTY
                self.tracer.emit(
                    "synthesis", OK if state.final_answer else EMPTY,
                    reason="ConflictResolver xử lý riêng theo intent",
                    data={"intent_count": len(legal_payloads),
                          "intent_ids": [x["intent_id"] for x in legal_payloads],
                          "llm_error": llm_err},
                )
            return state

        if not web_block:
            if legal_status_query:
                internal_answer = str(_field(internal, "answer", "") or "").strip()
                limitation = (
                    "Chưa xác minh được hiệu lực: nội dung trên là căn cứ nội bộ "
                    "đã truy xuất; chưa đối chiếu hiệu lực "
                    "với nguồn chính thức trên Web (T2)."
                )
                state.final_answer = (
                    f"{internal_answer}\n\n{limitation}" if internal_answer else limitation
                )
                state.conflict_report = {
                    "resolution_status": "unresolved",
                    "preferred_origin": None,
                    "notes": ["Thiếu đối chiếu nguồn chính thức cho câu hỏi hiệu lực/thời điểm."],
                }
                return state
            state.final_answer = internal.answer if internal else ""
            state.conflict_report = None
            return state

        state.note("conflict: resolve + synthesize")
        internal_meta = _field(internal, "metadata", {}) or {}
        merged = self.resolver.resolve(
            question=state.question,
            internal_block=internal_block,
            web_block=web_block,
            internal_sources=internal_sources,
            web_sources=web_sources,
            verified_resolution=internal_meta.get("verified_resolution"),
        )
        state.final_answer = merged["answer"]
        state.conflict_report = merged["conflict_report"]
        if self.tracer is not None:
            from .tracing import OK, EMPTY
            n_conf = len((merged.get("conflict_report") or {}).get("conflicts", []))
            self.tracer.emit(
                "synthesis",
                OK if state.final_answer else EMPTY,
                reason=f"merge nội bộ + web (conflict report: {n_conf} mâu thuẫn)",
                data={"n_conflicts": n_conf, "merged": bool(state.final_answer)},
            )
        return state

    # -- API ----------------------------------------------------------------

    def _registry_dates(self) -> dict[str, str]:
        """{so_hieu: ngay_ban_hanh (ISO)} từ DocumentRegistry.csv."""
        if getattr(self, "_reg_dates", None) is not None:
            return self._reg_dates
        out: dict[str, str] = {}
        try:
            from graph.kg.loader import load_registry

            for so, meta in load_registry().items():
                raw = str(meta.get("ngay_ban_hanh") or "").strip()
                if not raw:
                    continue
                dates = extract_dates(raw)
                if dates:
                    out[so] = dates[0]
        except Exception:
            out = {}
        self._reg_dates = out
        return out

    def run(
        self,
        question: str,
        user_answer: str = "",
        conversation_context: str = "",
        planner_state: dict[str, Any] | None = None,
        query_time: str = "",
    ) -> dict[str, Any]:
        """Trả lời 1 câu hỏi (đi qua đồ thị LangGraph nếu có)."""
        runtime = None
        started = time.perf_counter()
        try:
            from .tracing import current_runtime_trace
            runtime = current_runtime_trace()
        except Exception:
            pass
        question = (question or "").strip()
        query_rewrite: dict[str, Any] | None = None
        if not question:
            return {
                "answer": "",
                "follow_up": "Bạn muốn tra cứu vấn đề pháp lý nào?",
                "route": "",
                "trace": [],
            }

        resume_planner = self._valid_planner_resume(planner_state, user_answer)
        contextual_reference_resolved = False

        if resume_planner:
            question = str(planner_state.get("original_question") or question)
        else:
            planner_state = None
            # Chỉ dùng QueryRefiner rule cho lời chào & nối ngữ cảnh đại từ từ hội thoại trước
            if not user_answer and is_greeting(question):
                return {
                    "answer": GREETING_REPLY,
                    "follow_up": "Bạn muốn tra cứu vấn đề pháp lý nào?",
                    "route": "refine",
                    "evidence": [],
                    "conflict_report": {},
                    "web_available": None,
                    "choices": [],
                    "trace": ["refine: greeting (rule)"],
                }

            resolved_question, resolved_document = self._resolve_context_document_reference(
                question, conversation_context
            )
            if resolved_document:
                question = resolved_question
                contextual_reference_resolved = True

        planner_plan = None
        if not resume_planner:
            planner_fn = getattr(self.legal, "plan_question", None)
            if callable(planner_fn):
                planner_plan = planner_fn(question)
                intents = planner_plan.get("intents", []) if isinstance(planner_plan, dict) else []

                # Bất kỳ câu nào (1 ý hay nhiều ý) còn ý cần làm rõ -> dừng sớm trả Wizard ngay ở lượt 1
                pending_clarify = [
                    it for it in intents
                    if isinstance(it, dict)
                    and it.get("needs_clarification")
                    and not it.get("is_out_of_domain")
                    and str(it.get("triage") or "").upper() != "OUT_OF_DOMAIN"
                ]
                active_intents = [it for it in intents if isinstance(it, dict)]
                all_planner_ood = bool(active_intents) and all(
                    it.get("is_out_of_domain") is True
                    or str(it.get("triage") or "").upper() == "OUT_OF_DOMAIN"
                    for it in active_intents
                )
                if all_planner_ood and not pending_clarify:
                    return {
                        "answer": "Câu hỏi này nằm ngoài phạm vi hỗ trợ tra cứu pháp luật doanh nghiệp và thuế của hệ thống hiện tại.",
                        "follow_up": "",
                        "route": "ood",
                        "evidence": [],
                        "per_intent": active_intents,
                        "execution_status": "SKIPPED",
                        "web_available": None,
                        "trace": ["planner", "ood: request blocked before retrieval and web"],
                    }
                if not contextual_reference_resolved and pending_clarify:
                    first_pending = pending_clarify[0]
                    opts = list(
                        first_pending.get("clarification_options")
                        or first_pending.get("options")
                        or []
                    )
                    planner_state = {
                        "original_question": question,
                        "intents": intents,
                        "pending_intent_id": str(first_pending.get("intent_id") or "intent-1"),
                        "pending_intent_ids": [
                            str(it.get("intent_id") or f"intent-{idx}")
                            for idx, it in enumerate(pending_clarify, start=1)
                        ],
                        "clarification_options": opts,
                    }
                    clarify_text = (
                        str(first_pending.get("clarification") or "Cần làm rõ câu hỏi.")
                        if len(pending_clarify) == 1
                        else "Cần làm rõ một hoặc nhiều ý trước khi tra cứu."
                    )
                    return {
                        "answer": clarify_text,
                        "follow_up": clarify_text,
                        "route": "ask",
                        "evidence": [],
                        "planner_state": planner_state,
                        "trace": ["planner", "clarification"],
                    }

        state = OrchestratorState(
            question=question,
            planner_state=planner_state,
            planner_plan=planner_plan,
            user_answer=user_answer,
            query_time=query_time,
        )
        if contextual_reference_resolved:
            state.note("context document reference resolved from conversation history")

        if self._graph is not None:
            raw = self._graph.invoke(state)
            if isinstance(raw, dict):
                state = OrchestratorState(**raw)
            else:
                state = raw
        else:
            state = self._run_internal(state)
            if self.use_web and self._needs_web(state):
                state = self._run_web(state)
            state = self._synthesize(state)

        internal = state.internal_answer
        internal_metadata = _field(internal, "metadata", {}) or {}
        per_intent_output = [
            dict(item) for item in (_field(internal_metadata, "per_intent", []) or [])
            if isinstance(item, dict)
        ]
        verdicts_by_id = _field(internal_metadata, "intent_verdicts_by_id", {}) or {}
        for item in per_intent_output:
            if not item.get("intent_verdict"):
                verdict = verdicts_by_id.get(str(item.get("intent_id") or ""))
                if verdict:
                    item["intent_verdict"] = str(verdict).upper()
        if runtime is not None:
            runtime.event("orchestrator", status="ok", duration_ms=int((time.perf_counter() - started) * 1000))
        return {
            "answer": state.final_answer,
            "follow_up": state.follow_up,
            "route": state.route,
            "evidence": _field(internal, "evidence") or [],
            "primary_evidence": _field(internal, "primary_evidence") or [],
            "legal_context": _field(internal, "legal_context") or [],
            "planner_state": _field(
                _field(internal, "metadata", {}) or {}, "planner_state"
            ),
            "planner_rewrites": _field(
                _field(internal, "metadata", {}) or {}, "planner_rewrites", []
            ),
            "planner_audit": _field(
                _field(internal, "metadata", {}) or {}, "planner_audit"
            ),
            "per_intent": per_intent_output,
            "version_resolution": _field(
                _field(internal, "metadata", {}) or {}, "version_resolution"
            ),
            "execution_status": _field(
                _field(internal, "metadata", {}) or {}, "execution", "SUCCESS"
            ),
            "query_rewrite": query_rewrite,
            "conflict_report": _as_dict(state.conflict_report),
            "intent_results": state.intent_results,
            "claim_evidence_review": (
                state.claim_evidence_review
                or _field(internal_metadata, "claim_evidence_review")
                or {}
            ),
            "web_available": (
                all(result.available is not False for _, _, result in state.web_results)
                if state.web_results else _field(state.web_result, "available")
            ),
            "temporal_verification": self._temporal_verification(state),
            "web_sources": [
                {**source.to_dict(), "intent_id": intent_id, "query": query}
                for intent_id, query, result in state.web_results
                for source in (result.sources or [])
            ] if state.web_results else (
                [s.to_dict() for s in (state.web_result.sources or [])]
                if state.web_result is not None else []
            ),
            "trace": state.trace,
        }

    # -- LangGraph ---------------------------------------------------------

    @property
    def _graph(self) -> Any:
        """Dựng đồ thị LangGraph (1 lần, cache)."""
        if getattr(self, "_lg_graph", None) is not None:
            return self._lg_graph
        self._lg_graph = None
        try:
            from langgraph.graph import END, START, StateGraph

            builder = StateGraph(OrchestratorState)
            builder.add_node("internal", self._run_internal)
            builder.add_node("web", self._run_web)
            builder.add_node("synthesize", self._synthesize)

            builder.add_edge(START, "internal")
            builder.add_conditional_edges(
                "internal",
                self._route_after_internal,
                {"web": "web", "synthesize": "synthesize"},
            )
            builder.add_edge("web", "synthesize")
            builder.add_edge("synthesize", END)

            self._lg_graph = builder.compile()
        except Exception:
            self._lg_graph = None
        return self._lg_graph

    def _route_after_internal(
        self, state: OrchestratorState
    ) -> str:
        self._emit_web_decision(state)
        if self.use_web and self._needs_web(state):
            return "web"
        return "synthesize"

    def _emit_web_decision(self, state: OrchestratorState) -> None:
        """Trace: web được gọi hay skip + LÍ DO."""
        tracer = self.tracer
        if tracer is None:
            return
        from .tracing import OK, SKIPPED

        go_web = self.use_web and self._needs_web(state)
        intent = _field(getattr(state, "understanding", None), "intent", "")
        route = _field(state, "route", "")
        internal = _field(state, "internal_answer", None)
        has_ev = bool(_field(internal, "evidence", []))
        if go_web:
            reason = (
                f"intent {intent} (đồ thị/thời gian, vector không biết)"
                if intent in (INTENT_HIEU_LUC, INTENT_TIME_TRAVEL)
                else "internal answer None / evidence rỗng"
            )
        elif not self.use_web:
            reason = "web tắt (use_web=False)"
        elif _field(_field(internal, "metadata", {}) or {}, "execution") == "ERROR":
            reason = "execution error: stop downstream Web call"
        elif route == "fast_track":
            reason = "fast-track: KG tất định, không cần web"
        else:
            reason = "nội bộ đủ evidence + intent không thời gian -> web skip"
        tracer.emit(
            "web_decision", OK if go_web else SKIPPED, reason=reason,
            data={"intent": intent, "route": route, "has_evidence": has_ev},
        )


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """Đọc field từ object HOẶC dict (LangGraph serialize -> dict)."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _as_dict(value: Any) -> dict[str, Any] | None:
    """Chuẩn hoá object/dict về dict (LangGraph serialize state -> dict)."""
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    return None


class _EvidenceShim:
    """Bọc dict evidence thành object có `.text` cho format_evidence_block."""

    __slots__ = ("text", "citation")

    def __init__(self, data: dict[str, Any]) -> None:
        self.text = str(data.get("text") or "")
        self.citation = str(data.get("citation") or "")


__all__ = ["Orchestrator", "OrchestratorState"]