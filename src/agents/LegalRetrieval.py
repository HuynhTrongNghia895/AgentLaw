"""LegalRetrieval Agent (P7) — nối P1→P5.

Luồng:
    QueryUnderstanding (P3)
      -> QueryRouter (P4): fast-track | vector
      -> FAISS hybrid (BGE-M3) + Reranker (BGE-Reranker-M3)
      -> KG duyệt (Neo4j, P5): quan hệ sửa/bãi/hướng dẫn + hiệu lực
      -> materialize() evidence (P2) -> cây Điều/Khoản/Điểm + citation
      -> LLM sinh câu trả lời kèm căn cứ & biên tập thống nhất

Nguyên tắc:
  - KHÔNG đưa node "trần" cho LLM — luôn evidence có ranh giới + citation.
  - Không đủ căn cứ -> trả NO_EVIDENCE_MESSAGE, KHÔNG bịa.
  - Câu hỏi thiếu thông tin (không rõ văn bản/điều) -> `follow_up`
    (hỏi ngược user, trần mềm ~3 câu — quyết định #7).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
import re
from typing import Any

from retrieval.QueryRouter import (
    ROUTE_FAST_TRACK,
    ROUTE_VECTOR,
    QueryRouter,
    RouteDecision,
    anchor_node_ids,
)
from retrieval.QueryUnderstanding import (
    QueryUnderstanding, understand, parse_temporal_constraint,
)
from retrieval.vector_store import VectorStore
from graph.kg.materialize import format_evidence_block
from utils.BuildPrompt import build_legal_prompt
from .KgAccess import KgAccess
from .llm import BaseLLM, get_llm
from .tracing import (
    EMPTY, FAILED, INSUFFICIENT, OK, SKIPPED, TracedLLM, TraceRecorder,
    RuntimeStage, current_runtime_trace, coverage_state,
)
from .QueryDecomposer import (
    MAX_EVIDENCE,
    QueryDecomposer,
    VERDICT_COVERED,
    VERDICT_FAILED,
    VERDICT_INSUFFICIENT,
    VERDICT_OOD,
    default_sub_query_rewriter,
    format_intent_clarifications,
    is_multi_intent,
    parse_intent_clarification_answers,
)
from .prompts import (
    NO_EVIDENCE_MESSAGE,
    build_legal_prompt as build_legal_prompt_text,
)


# Số node trả cho LLM (quyết định #8: top-k = 5)
DEFAULT_TOP_K = 5
# Số ứng viên trước rerank
DEFAULT_RERANK_TOP_N = 10
# Trần mềm số câu hỏi ngược (quyết định #7)
MAX_FOLLOW_UP = 3


def _intent_evidence_budget(sub_query: str) -> int:
    """Compute dynamic primary evidence cap based on provision specificity."""
    q = (sub_query or "").strip()
    has_clause_or_point = bool(re.search(r"(?i)\b(?:điểm|khoản)\s*[0-9a-zđ]+", q))
    has_article = bool(re.search(r"(?i)\bđiều\s*[0-9]+", q))
    if has_clause_or_point:
        return 2
    if has_article:
        return 12
    return 6


# Sentinel: chưa cache rerank_fn (khác với None = đã thử, không có).
_UNSET = object()

# Ngưỡng OOD (P7 X4). Điểm rerank top-1 (sigmoid 0..1) THẤP hơn ngưỡng
# này (VÀ câu không có anchor) -> xét là câu hỏi NGOÀI PHẠM VI DB ->
# chặn, không để LLM bịa.
OOD_REJECT_THRESHOLD = 0.10

OOD_NO_ANSWER_MESSAGE = (
    "Chưa tìm thấy quy định phù hợp trong dữ liệu hiện có. "
    "Cụm từ bạn hỏi không khớp với văn bản nào trong cơ sở dữ liệu."
)

OOD_OUT_OF_SCOPE_MESSAGE = (
    "Câu hỏi này nằm ngoài phạm vi hỗ trợ tra cứu pháp luật doanh nghiệp và thuế "
    "của hệ thống hiện tại. Bạn có thể đặt câu hỏi liên quan đến quy định doanh nghiệp, "
    "thuế GTGT, thuế TNDN, hóa đơn - chứng từ hoặc quản lý thuế để mình hỗ trợ chi tiết."
)


@dataclass
class LegalAnswer:
    """Kết quả trả lời của Legal Agent."""

    answer: str
    evidence: list[dict[str, Any]] = field(default_factory=list)
    route: str = ""
    confidence: float = 0.0
    follow_up: str = ""
    status_block: str = ""
    dataset: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    primary_evidence: list[dict[str, Any]] = field(default_factory=list)
    legal_context: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "evidence": self.evidence,
            "route": self.route,
            "confidence": round(self.confidence, 4),
            "follow_up": self.follow_up,
            "status_block": self.status_block,
            "dataset": self.dataset,
            "metadata": self.metadata,
            "primary_evidence": self.primary_evidence,
            "legal_context": self.legal_context,
        }


class LegalRetrievalAgent:
    """Agent tra cứu pháp luật nội bộ (FAISS + Neo4j + LLM)."""

    def __init__(
        self,
        store: VectorStore | None = None,
        kg: KgAccess | None = None,
        llm: BaseLLM | None = None,
        router: QueryRouter | None = None,
        graphiti: Any = None,
        rerank_fn: Any = None,
        top_k: int = DEFAULT_TOP_K,
        rerank_top_n: int = DEFAULT_RERANK_TOP_N,
        decomposer: Any = None,
        tracer: TraceRecorder | None = None,
    ) -> None:
        self.store = store or self._default_store()
        self.kg = kg or KgAccess()
        self.tracer = tracer
        if tracer is not None:
            self.llm = TracedLLM(llm or get_llm(), tracer)
        else:
            self.llm = llm or get_llm()
        self.router = router or QueryRouter(
            store=self.store,
            graph_lookup=self.kg.lookup,
        )
        self.graphiti = graphiti
        self._graphiti_cache: Any = None
        self.rerank_fn = rerank_fn
        self.top_k = top_k
        self.rerank_top_n = rerank_top_n
        self._rerank_fn_cache: Any = _UNSET
        self.decomposer = decomposer or QueryDecomposer(
            llm=self.llm,
            sub_query_rewriter=default_sub_query_rewriter(self.llm),
        )
        self.last_gap_meta: dict[str, Any] = {"filled": 0, "rounds": 0}
        self._graph_relation_keys: set[tuple[str, str, str | None]] = set()
        self._graph_relations_cache: dict[tuple[str, str, str | None], list[dict[str, Any]]] = {}
        self._enrich_window = 5
        self._route_classify_budget = 1
        self._route_budget_used = 0

    def plan_question(self, question: str) -> dict[str, Any] | None:
        """Expose planning to Orchestrator so refinement happens after planning."""
        planner = getattr(self.decomposer, "plan", None)
        if not callable(planner):
            return None
        try:
            result = planner((question or "").strip())
        except Exception:
            return {"planned": True, "status": "planner_error", "intents": []}
        return result if isinstance(result, dict) else None

    # -- PC-1: pin verified (chống bịa nút vb chết, degrade an toàn) -----

    def _pin_ids(self, u: QueryUnderstanding) -> list[str]:
        """Node phải PIN (provision được hỏi, không cho rerank/OOD đẩy)."""
        pins = list(getattr(self, "_verified_pins", []) or [])
        if pins:
            return pins
        return list(anchor_node_ids(u))

    # -- P7: gap-filling (câu nhiều ý) ----------------------------------

    def _evidence_for_subquestion(
        self, sub_question: str
    ) -> list[Any]:
        """Chạy pipeline cho 1 sub-question -> evidence."""
        sub_u = understand(sub_question)
        sub_decision = self.router.route(sub_question)
        five_route, verified_pins = self._five_route_for_intent(sub_question)
        sub_decision.five_route = five_route
        tracer = getattr(self, "tracer", None)
        if tracer is not None:
            tracer.set_intent(sub_question)
            tracer.emit("route_decision", OK,
                        reason="route selected for planned sub-question",
                        data={"five_route": five_route, "actual_route": five_route,
                              "router_route": sub_decision.route,
                              "intent_id": getattr(self, "_active_intent_id", ""),
                              "target_node_ids": list(verified_pins or [])})
            tracer.set_intent(None)
        temporal = parse_temporal_constraint(sub_question)
        version_sensitive = bool(temporal) or sub_u.intent == "hieu_luc"
        if five_route == "exact" and verified_pins:
            exact_ids = list(verified_pins)
            if version_sensitive:
                target_date = (
                    str(temporal.get("normalized_target_date")) if temporal
                    else str(getattr(self, "_query_time", "") or "")
                )
                exact_ids = self._enrich_with_graph_relations(
                    sub_u, exact_ids, as_of_date=target_date or None,
                    relation_types={"AMENDS", "REPEALS"},
                )
            return self.kg.evidence_for_many(exact_ids)
        if five_route == "anchor_unresolved":
            return self.kg.evidence_for_many(verified_pins)
        sub_hits = self._vector_hits(sub_question, sub_decision)
        sub_node_ids = self._node_ids_from_hits(sub_hits)
        for nid in verified_pins or anchor_node_ids(sub_u):
            if nid not in sub_node_ids:
                sub_node_ids.append(nid)
        sub_node_ids = self._enrich_with_graph_relations(
            sub_u, sub_node_ids,
            as_of_date=(str(temporal.get("normalized_target_date")) if temporal else None),
            relation_types=({"AMENDS", "REPEALS"} if version_sensitive else None),
        )
        return self.kg.evidence_for_many(sub_node_ids)

    def _graphiti_bridge(self) -> Any:
        """Lazy bridge; trả None nếu không dùng được (offline degrade)."""
        if self.graphiti is not None:
            return self.graphiti
        cached = self._graphiti_cache
        if cached is None:
            try:
                from agents.GraphitiBridge import GraphitiBridge

                cached = GraphitiBridge(use_llm=False)
            except Exception:
                cached = False
        self._graphiti_cache = cached
        self.graphiti = cached or None
        return self.graphiti

    def graphiti_block(
        self, question: str, top_n: int = 5
    ) -> tuple[str, list[dict[str, Any]]]:
        """Trả (text_block, facts) từ graphiti."""
        bridge = self._graphiti_bridge()
        if bridge is None:
            return "", []

        results = self._graphiti_search(bridge, question, top_n)
        if not results:
            return "", []
        lines = []
        facts = []
        for r in results:
            src = r.get("source_node") or {}
            dst = r.get("target_node") or {}
            fact = (r.get("fact") or "").strip()
            name = r.get("name") or ""
            bit = f"- {name}: {src.get('citation', '?')} → {dst.get('citation', '?')}"
            if fact and fact != name:
                bit += f" ({fact})"
            lines.append(bit)
            facts.append({
                "source": "graphiti",
                "fact": fact,
                "name": name,
                "citation": bit,
                "text": (src.get("text") or dst.get("text") or "")[:400],
                "metadata": {
                    "valid_at": r.get("valid_at"),
                    "source_node": src.get("kg_id"),
                    "target_node": dst.get("kg_id"),
                    "match": r.get("match"),
                },
            })
        return "\n".join(lines), facts

    def _graphiti_search(
        self, bridge: Any, question: str, top_n: int
    ) -> list[dict[str, Any]]:
        """Chọn chiến lược search graphiti theo anchor của câu hỏi.

        Nếu câu hỏi đã nêu số hiệu văn bản (`docs`), chỉ tra exact theo
        anchor; tuyệt đối không fallback sang vector search toàn đồ thị để
        tránh kéo quan hệ của văn bản không liên quan vào `legal_context`.
        """
        try:
            u = understand(question)
        except Exception:
            u = None

        docs = list(u.anchors.doc_numbers) if u else []
        arts = list(u.anchors.articles) if u else []

        if docs or arts:
            try:
                exact = bridge.search_exact(
                    docs, arts, query=question, num_results=top_n
                )
            except Exception:
                exact = []
            if exact:
                return exact
            if docs:
                return []

        try:
            return bridge.search_with_nodes(question, num_results=top_n)
        except Exception:
            return []

    @staticmethod
    def _filter_relevant_graphiti_facts(
        graphiti_facts: list[dict[str, Any]],
        primary_evidence: list[dict[str, Any]],
        u: QueryUnderstanding | None = None,
    ) -> list[dict[str, Any]]:
        """Chỉ giữ quan hệ Graphiti liên quan trực tiếp tới văn bản trong primary_evidence hoặc anchor."""
        if not graphiti_facts:
            return []
        doc_re = re.compile(r"\b\d{1,4}\s*/\s*\d{4}\s*/\s*[A-ZĐ0-9-]+\b", re.I)

        def canon(val: str) -> str:
            return re.sub(r"\s+", "", str(val or "")).upper()

        allowed_docs: set[str] = set()
        for item in primary_evidence or []:
            meta = item.get("metadata") or {}
            so = canon(meta.get("so_hieu") or "")
            if so:
                allowed_docs.add(so)
            cit = str(item.get("citation") or "")
            for m in doc_re.finditer(cit):
                allowed_docs.add(canon(m.group(0)))

        if u is not None and getattr(u, "anchors", None) is not None:
            for d in u.anchors.doc_numbers or []:
                cd = canon(d)
                if cd:
                    allowed_docs.add(cd)

        if not allowed_docs:
            return list(graphiti_facts)

        filtered: list[dict[str, Any]] = []
        for gf in graphiti_facts:
            meta = gf.get("metadata") or {}
            haystack = " ".join([
                str(gf.get("citation") or ""),
                str(gf.get("fact") or ""),
                str(gf.get("text") or ""),
                str(meta.get("source_node") or ""),
                str(meta.get("target_node") or ""),
            ])
            found_docs = {canon(m.group(0)) for m in doc_re.finditer(haystack)}
            if found_docs & allowed_docs:
                filtered.append(gf)
                continue
            norm_haystack = re.sub(r"[^A-Z0-9]", "", haystack.upper())
            if any(re.sub(r"[^A-Z0-9]", "", d) in norm_haystack for d in allowed_docs):
                filtered.append(gf)
        return filtered

    @staticmethod
    def _default_store() -> VectorStore:
        root = Path(__file__).resolve().parents[2]
        return VectorStore(
            processed_root=root / "data" / "processed",
            index_root=root / "data" / "vector_db",
        )

    # -- Hỏi ngược user ---------------------------------------------------

    @staticmethod
    def _follow_up_question(u: QueryUnderstanding) -> str:
        """Câu hỏi làm rõ, hỏi đúng thông tin đang thiếu."""
        if not u.legal_group:
            return (
                "Câu hỏi chưa rõ thuộc lĩnh vực nào (doanh nghiệp, thuế GTGT, "
                "thuế TNDN hay quản lý thuế). Bạn tra cứu về vấn đề gì?"
            )
        if not u.anchors.doc_numbers:
            return (
                "Bạn muốn tra cứu quy định nào cụ thể (số hiệu văn bản, hoặc "
                "điều/khoản) trong "
                f"{u.legal_group.replace('_', ' ')}?"
            )
        return (
            "Bạn muốn tra cứu điều/khoản nào trong "
            f"{', '.join(u.anchors.doc_numbers)}?"
        )

    # -- PC-1: 5-route (verify-by-level) + per-intent routing --------------

    def anchor_verify_source(self) -> Any | None:
        """Nguồn verify-by-level (PC-1): KgAccess thật."""
        kg = self.kg
        reg_fn = getattr(kg, "registry", None)
        if reg_fn is None or not callable(reg_fn):
            return None
        return kg

    def _route_classify_llm(self) -> Any:
        """LLM dùng cho route_classify, giới hạn ngân sách toàn lượt tối đa 1 call."""
        agent = self

        class _RouteBudgetLLM:
            def __init__(self, inner: Any) -> None:
                self._inner = inner
                self._purpose = ""

            @property
            def name(self) -> str:
                return getattr(self._inner, "name", "route")

            def available(self) -> bool:
                return self._inner.available()

            def active_backend(self) -> Any:  # type: ignore[no-redef]
                return self._inner.active_backend()

            def set_purpose(self, p: str) -> None:
                self._purpose = p
                sp = getattr(self._inner, "set_purpose", None)
                if sp:
                    sp(p)

            def complete(self, prompt: str) -> str:
                if self._purpose != "route_classify":
                    return self._inner.complete(prompt)
                used = getattr(agent, "_route_budget_used", 0)
                if used >= agent._route_classify_budget:
                    return '{"route": "anchor_semantic"}'
                agent._route_budget_used = used + 1
                return self._inner.complete(prompt)

        return _RouteBudgetLLM(self.llm)

    def _five_route_for_intent(
        self, sub_query: str
    ) -> tuple[str, list[str]]:
        """PC-1 (R11/R12): phân loại 1 intent con -> (five_route, pin_node_ids)."""
        cache = getattr(self, "_intent_route_cache", None)
        key = (sub_query or "").strip()
        if isinstance(cache, dict) and key in cache:
            return cache[key]
        try:
            from retrieval.AnchorVerifier import classify_query

            res = classify_query(
                sub_query, understand(sub_query),
                llm=self._route_classify_llm(),
                source=self.anchor_verify_source(),
            )
            out = (res.route, res.pin_node_ids())
            if isinstance(cache, dict):
                cache[key] = out
            return out
        except Exception:
            return "", []

    # -- Thu thập evidence -------------------------------------------------

    def _vector_hits(
        self,
        question: str,
        decision: RouteDecision,
    ) -> list[dict[str, Any]]:
        if self.store is None:
            return []
        dataset = decision.datasets[0] if decision.datasets else None
        pool_k = (self.top_k + self.rerank_top_n) if self.rerank_fn is None else self.top_k
        hits = self.store.search(
            question,
            dataset=dataset,
            top_k=pool_k,
            rerank_top_n=self.rerank_top_n,
            rerank_fn=self.rerank_fn,
        )
        if getattr(decision, "five_route", "") == "anchor_semantic":
            anchors = understand(question).anchors.doc_numbers
            if anchors:
                normalized = {"".join(x.upper().split()) for x in anchors}
                hits = [
                    hit for hit in hits
                    if "".join(str((hit.get("metadata") or {}).get(
                        "document_number") or "").upper().split()) in normalized
                ]
        return hits

    def _node_ids_from_hits(
        self, hits: list[dict[str, Any]]
    ) -> list[str]:
        """Suy ra node_id KG từ metadata của hit vector."""
        from graph.kg.loader import _vb_key

        out: list[str] = []
        for hit in hits:
            meta = hit.get("metadata") or {}
            so = str(meta.get("document_number") or "").strip()
            if not so:
                continue
            key = _vb_key(so)
            dieu = str(meta.get("article_number") or "").strip()
            khoan = str(meta.get("clause_number") or "").strip()
            if dieu and khoan:
                nid = f"{key}_D{dieu}_K{khoan}"
            elif dieu:
                nid = f"{key}_D{dieu}"
            else:
                continue
            if nid not in out:
                out.append(nid)
        return out

    def _enrich_with_graph_relations(
        self,
        u: QueryUnderstanding,
        node_ids: list[str],
        *,
        as_of_date: str | None = None,
        relation_types: set[str] | None = None,
    ) -> list[str]:
        """B1: kéo thêm provision của "văn bản sửa" vào pool."""
        if not node_ids:
            return node_ids

        from graph.kg.loader import _vb_key

        seen = set(node_ids)
        targets: set[tuple[str, str]] = set()
        self._last_graph_relations = []
        self._last_graph_relation_node_ids: list[str] = []
        for nid in node_ids[: self._enrich_window]:
            node = self.kg.node(nid)
            if node is None or not node.so_hieu or not node.dieu:
                continue
            key = (node.so_hieu, node.dieu)
            if key in targets:
                continue
            targets.add(key)

        normalized_date = str(as_of_date).strip() if as_of_date else None
        for so_hieu, dieu in targets:
            lookup_key = (so_hieu, dieu, normalized_date)
            if lookup_key in self._graph_relations_cache:
                rels = self._graph_relations_cache[lookup_key]
            else:
                try:
                    rels = (
                        self.kg.relations_of(so_hieu, article=dieu)
                        if normalized_date is None
                        else self.kg.relations_of(
                            so_hieu, article=dieu, as_of_date=normalized_date
                        )
                    )
                except TypeError:
                    rels = self.kg.relations_of(so_hieu, article=dieu)
                self._graph_relations_cache[lookup_key] = list(rels)
            for rel in rels:
                if relation_types and str(rel.get("relation_type") or "").upper() not in relation_types:
                    continue
                self._graph_relation_keys.add(lookup_key)
                by_doc = str(rel.get("by_document") or "").strip()
                by_art = str(rel.get("by_article") or "").strip()
                by_khoan = str(rel.get("by_clause") or "").strip()
                relation = {
                    "from": by_doc,
                    "relation_type": str(rel.get("relation_type") or ""),
                    "to": so_hieu,
                    "from_article": by_art,
                    "from_clause": by_khoan,
                    "to_article": dieu,
                    "to_clauses": str(rel.get("clauses") or ""),
                    "relation_id": rel.get("relation_id"),
                    "effective_date": rel.get("effective_date"),
                }
                relation_key = (
                    str(relation.get("relation_id") or ""),
                    relation["from"], relation["relation_type"],
                    relation["to"], relation["from_article"],
                    relation["from_clause"], relation["to_article"],
                    relation["to_clauses"],
                )
                if relation_key not in {
                    (
                        str(existing.get("relation_id") or ""),
                        existing.get("from", ""), existing.get("relation_type", ""),
                        existing.get("to", ""), existing.get("from_article", ""),
                        existing.get("from_clause", ""), existing.get("to_article", ""),
                        existing.get("to_clauses", ""),
                    )
                    for existing in self._last_graph_relations
                }:
                    self._last_graph_relations.append(relation)
                if not by_doc or not by_art:
                    continue
                tkey = _vb_key(by_doc)
                cand = (
                    f"{tkey}_D{by_art}_K{by_khoan}"
                    if by_khoan
                    else f"{tkey}_D{by_art}"
                )
                if cand not in getattr(self, "_last_graph_relation_node_ids", []):
                    self._last_graph_relation_node_ids.append(cand)
                if not by_khoan:
                    clause_children = self.kg.children(cand)
                    relation_text = str(rel.get("clauses") or "")
                    matched_children: list[Any] = []
                    for child in clause_children:
                        child_text = str(getattr(child, "text", "") or "")
                        child_clause = str(getattr(child, "khoan", "") or "")
                        if child_clause and relation_text:
                            clauses = re.findall(r"\d+", relation_text)
                            if clauses and any(
                                re.search(
                                    rf"(?:khoản|khoan)\s*{re.escape(clause)}",
                                    child_text,
                                    re.I,
                                ) or re.search(
                                    rf"^Khoản\s*{re.escape(clause)}",
                                    child_text,
                                    re.I,
                                )
                                for clause in clauses
                            ):
                                matched_children.append(child)
                    for child in matched_children:
                        child_id = str(getattr(child, "node_id", "") or "")
                        if child_id and child_id not in seen:
                            seen.add(child_id)
                            node_ids.append(child_id)
                            if child_id not in getattr(self, "_last_graph_relation_node_ids", []):
                                self._last_graph_relation_node_ids.append(child_id)
                if cand in seen:
                    continue
                seen.add(cand)
                node_ids.append(cand)
        tracer = getattr(self, "tracer", None)
        if tracer is not None:
            tracer.set_intent(str(getattr(self, "_active_intent_id", "") or "") or None)
            tracer.emit(
                "kg_relations", OK if self._last_graph_relations else EMPTY,
                reason="relations returned by KG lookup",
                data={"actual_relations": list(self._last_graph_relations),
                      "intent_id": str(getattr(self, "_active_intent_id", "") or "")},
            )
            tracer.set_intent(None)
        return node_ids

    def _status_block(
        self, node_ids: list[str], u: QueryUnderstanding
    ) -> str:
        """Tóm tắt trạng thái hiệu lực từ đồ thị (P5)."""
        lines: list[str] = []
        seen: set[tuple[str, str]] = set()
        for nid in node_ids:
            node = self.kg.node(nid)
            if node is None or not node.dieu:
                continue
            key = (node.so_hieu, node.dieu)
            if key in seen:
                continue
            seen.add(key)
            st = self.kg.status_of(node.so_hieu, node.dieu)
            status = st.get("status", "unknown")
            bits = [f"{node.so_hieu} Điều {node.dieu}: {status}"]
            for rel in st.get("relations", [])[:3]:
                bits.append(
                    f"  - {rel.get('relation_type')} bởi "
                    f"{rel.get('by_document')} (hiệu lực "
                    f"{rel.get('effective_date') or 'không rõ'})"
                )
            lines.append("\n".join(bits))
        return "\n".join(lines)

    def _resolve_versions(
        self, evidences: list[Any], u: QueryUnderstanding, *,
        as_of_date: str | None = None,
        temporal_constraint: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Consult Neo4j's provision resolver; never treat graph absence as proof."""
        dates = list(getattr(u.anchors, "dates", []) or [])
        temporal_value = temporal_constraint or parse_temporal_constraint(
            str(getattr(u, "query", "") or "")
        )
        temporal = dict(temporal_value) if temporal_value else None
        as_of = None
        if temporal:
            if temporal.get("operator") == "CURRENT":
                as_of = str(as_of_date or "").strip()
                if as_of:
                    temporal["normalized_target_date"] = as_of
                    temporal["resolution_date_source"] = "query_time"
                    temporal["temporal_constraint_source"] = (
                        temporal.get("temporal_constraint_source") or "query_time_current"
                    )
            else:
                as_of = str(temporal.get("normalized_target_date") or "")
        elif u.intent in {"time_travel", "hieu_luc"} and dates:
            try:
                d, m, y = dates[0].split("/")
                as_of = date(int(y), int(m), int(d)).isoformat()
                temporal = {
                    "operator": "AT", "raw_date": as_of,
                    "normalized_target_date": as_of, "inclusive": True,
                    "temporal_constraint_source": "query_date_fallback",
                }
            except (ValueError, TypeError):
                return "", {"verified": False, "status": "invalid_query_time",
                             "as_of_date": None, "items": [], "temporal_constraint": temporal}
        elif u.intent == "time_travel":
            return "", {
                "verified": False, "status": "missing_query_time",
                "as_of_date": None, "items": [], "temporal_constraint": temporal,
            }

        if not as_of:
            qt = str(as_of_date or "").strip()
            if not qt:
                return "", {
                    "verified": False, "status": "missing_query_time",
                    "as_of_date": None, "items": [],
                }
            try:
                parsed = date.fromisoformat(qt)
                if parsed.isoformat() != qt:
                    raise ValueError("query_time must be YYYY-MM-DD")
                as_of = parsed.isoformat()
            except (ValueError, TypeError):
                return "", {
                    "verified": False, "status": "invalid_query_time",
                    "as_of_date": None, "items": [],
                }

        if temporal is None and u.intent == "hieu_luc":
            temporal = {
                "operator": "AT", "raw_date": None,
                "normalized_target_date": as_of, "inclusive": True,
                "temporal_constraint_source": "query_time_current",
            }

        rows: list[dict[str, Any]] = []
        lines: list[str] = []
        governing = getattr(self.kg, "governing", None)
        if not callable(governing):
            return "", {
                "verified": False,
                "status": "governing_lookup_unavailable",
                "as_of_date": as_of,
                "items": [],
                "reason": "KG adapter does not expose provision-level governing lookup.",
            }
        seen: set[tuple[str, str, str]] = set()
        for ev in evidences:
            meta = getattr(ev, "metadata", {}) or {}
            so = str(meta.get("so_hieu") or "")
            article = str(meta.get("dieu") or "")
            clause = str(meta.get("khoan") or "") or None
            key = (so, article, clause or "")
            if not so or not article or key in seen:
                continue
            seen.add(key)
            result = governing(
                so, article, as_of_date=as_of, clause=clause
            )
            rows.append(result)
            lines.append(
                f"{so} Điều {article}"
                + (f" Khoản {clause}" if clause else "")
                + f": graph_status={result.get('status', 'unknown')}; "
                + f"as_of={as_of}; effective_date="
                + f"{result.get('effective_date_used') or 'unknown'}; "
                + f"source={result.get('effective_date_source') or 'unknown'}"
            )
        all_graph_resolved = bool(rows) and all(
            r.get("status") != "unknown"
            and r.get("provision_in_effect_at_T") is not None
            and r.get("effective_date_source") != "unknown"
            for r in rows
        )
        return "\n".join(lines), {
            "verified": False,
            "status": "graph_resolved_needs_primary_source"
            if all_graph_resolved else "unknown",
            "as_of_date": as_of,
            "items": rows,
            "temporal_constraint": temporal,
            "reason": "KG status is structural evidence, not T2 legal verification.",
        }

    # -- Helpers bảo vệ domain, fallback rewrite & gợi ý văn bản ----------

    _IN_DOMAIN_PATTERN = re.compile(
        r"(?i)\b(?:thuế|gtgt|tndn|tncn|môn\s*bài|hộ\s*kinh\s*doanh|cá\s*nhân\s*kinh\s*doanh|"
        r"doanh\s*nghiệp|công\s*ty|hóa\s*đơn|chứng\s*từ|kê\s*khai|nộp\s*thuế|hoàn\s*thuế|"
        r"khấu\s*trừ|vốn\s*điều\s*lệ|cổ\s*phần|thành\s*viên|mã\s*số\s*thuế|"
        r"đăng\s*ký\s*kinh\s*doanh|quản\s*lý\s*thuế|59/2020|108/2025|67/2025|116/2025|"
        r"168/2025|296/2026)\b"
    )

    @classmethod
    def _is_clearly_in_domain(cls, text: str) -> bool:
        return bool(cls._IN_DOMAIN_PATTERN.search(text or ""))

    @staticmethod
    def _fallback_merge_clarification(
        original_sub_query: str, user_answer: str
    ) -> str:
        base = (original_sub_query or "").strip().rstrip("?.! ")
        ans = (user_answer or "").strip()
        if not base:
            return ans
        if not ans:
            return base
        return f"{base} ({ans})"

    def _enrich_clarification_options(self, intent: dict[str, Any]) -> None:
        """Tự bổ sung options từ KG registry khi intent thiếu số hiệu văn bản."""
        if not intent.get("needs_clarification"):
            return
        existing = [str(x).strip() for x in (intent.get("options") or []) if str(x).strip()]
        if existing:
            return
        kg = getattr(self, "kg", None)
        reg_fn = getattr(kg, "registry", None) if kg is not None else None
        if not callable(reg_fn):
            return
        try:
            reg = reg_fn()
        except Exception:
            return

        doc_ids: list[str] = []
        if isinstance(reg, dict):
            for k, v in reg.items():
                val = (
                    v.get("so_hieu") or v.get("document_number") or k
                    if isinstance(v, dict)
                    else k
                )
                s_val = str(val or "").strip()
                if s_val and s_val not in doc_ids:
                    doc_ids.append(s_val)
        elif isinstance(reg, (list, tuple, set)):
            for entry in reg:
                if isinstance(entry, dict):
                    val = entry.get("so_hieu") or entry.get("document_number") or entry.get("id")
                    if val and str(val).strip() not in doc_ids:
                        doc_ids.append(str(val).strip())
                elif entry and str(entry).strip() not in doc_ids:
                    doc_ids.append(str(entry).strip())
        if not doc_ids:
            return

        sub_q = str(intent.get("sub_query") or "")
        num_matches = re.findall(
            r"(?:nghị\s*định|luật|thông\s*tư|quyết\s*định)\s*(\d{1,4})\b",
            sub_q,
            re.I,
        )
        matched_docs: list[str] = []
        for num in num_matches:
            for d in doc_ids:
                if re.match(rf"^{re.escape(num)}\s*/", d) and d not in matched_docs:
                    matched_docs.append(d)

        if not matched_docs:
            art_match = re.search(r"(?i)\bđiều\s*(\d+[a-z]?)\b", sub_q)
            if art_match:
                try:
                    from graph.kg.loader import _vb_key
                    art = art_match.group(1)
                    for d in doc_ids:
                        if self.kg.node(f"{_vb_key(d)}_D{art}") is not None and d not in matched_docs:
                            matched_docs.append(d)
                except Exception:
                    pass

        if matched_docs:
            intent["options"] = matched_docs[:5]

    # -- Trả lời -----------------------------------------------------------

    def answer(
        self,
        question: str,
        understanding: QueryUnderstanding | None = None,
        planner_state: dict[str, Any] | None = None,
        user_answer: str = "",
        planner_plan: dict[str, Any] | None = None,
        query_time: str = "",
    ) -> LegalAnswer:
        """Trả lời 1 câu hỏi pháp luật."""
        question = (question or "").strip()
        if not question:
            return LegalAnswer(
                answer=NO_EVIDENCE_MESSAGE,
                follow_up="Bạn muốn tra cứu vấn đề pháp lý nào?",
            )

        with RuntimeStage("legal_query_understanding", input_count=1) as _query_stage:
            u = understanding or understand(question)
        self._graph_relation_keys = set()
        self._graph_relations_cache = {}
        self._route_budget_used = 0
        self._intent_route_cache = {}
        self._verified_pins: list[str] = []
        self._query_time = str(query_time or date.today().isoformat()).strip()

        tracer = getattr(self, "tracer", None)

        planner = getattr(getattr(self, "decomposer", None), "plan", None)
        planner_rewrites: list[dict[str, Any]] = []
        if planner_state:
            planned_intents = [dict(item) for item in planner_state.get("intents", [])]
            pending_ids = planner_state.get("pending_intent_ids")
            if not isinstance(pending_ids, list):
                pending_ids = [planner_state.get("pending_intent_id")]
            pending_ids = [str(value) for value in pending_ids if str(value)]
            if len(pending_ids) != len(set(pending_ids)):
                return LegalAnswer(
                    answer="Không thể khôi phục các ý đang chờ do trạng thái Planner bị trùng ID.",
                    route="error",
                    metadata={"planner_state_error": "duplicate_pending_intent_id",
                              "execution": "ERROR"},
                )
            answers = parse_intent_clarification_answers(pending_ids, user_answer)
            pending_by_id = {
                str(item.get("intent_id") or ""): item
                for item in planned_intents
                if item.get("needs_clarification") is True
            }
            if not pending_ids or not set(pending_ids).issubset(pending_by_id):
                return LegalAnswer(
                    answer=NO_EVIDENCE_MESSAGE, route="error",
                    follow_up="Không thể khôi phục đúng các ý đang chờ làm rõ.",
                    metadata={"planner_state_error": "pending_intent_not_found",
                              "execution": "ERROR"},
                )
            if not answers:
                return LegalAnswer(
                    answer="Chưa ánh xạ được câu trả lời vào từng ý đang chờ.",
                    route="ask",
                    follow_up=format_intent_clarifications(planned_intents),
                    metadata={"planner_state": planner_state,
                              "planner_state_error": "clarification_answer_unmapped"},
                )
            def _rewrite_one(pair: tuple[str, str]) -> tuple[str, str, str, str, dict[str, Any]]:
                intent_id, response = pair
                item = pending_by_id[intent_id]
                original_sub_query = str(
                    item.get("original_sub_query") or item.get("sub_query") or ""
                ).strip()
                rewriter = getattr(self.decomposer, "rewrite_clarified_intent", None)
                if not callable(rewriter):
                    rewritten, audit = "", {
                        "status": "ERROR", "reason": "intent_rewriter_unavailable",
                        "intent_id": intent_id,
                    }
                else:
                    rewritten, audit = rewriter(
                        original_question=str(planner_state.get("original_question") or question),
                        original_sub_query=original_sub_query,
                        clarification=str(item.get("clarification") or ""),
                        user_answer=response,
                    )
                    audit["intent_id"] = intent_id
                return intent_id, response, original_sub_query, rewritten, audit

            answer_pairs = list(answers.items())
            if len(answer_pairs) >= 2:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=min(4, len(answer_pairs))) as pool:
                    rewritten_items = list(pool.map(_rewrite_one, answer_pairs))
            else:
                rewritten_items = [_rewrite_one(pair) for pair in answer_pairs]

            for intent_id, response, original_sub_query, rewritten, audit in rewritten_items:
                item = pending_by_id[intent_id]
                planner_rewrites.append(audit)
                if tracer is not None:
                    tracer.set_intent(intent_id)
                    tracer.emit(
                        "planner_rewrite",
                        OK if audit.get("status") == "ANCHORS_VALIDATED" else FAILED,
                        reason=str(audit.get("status") or "rewrite failed"),
                        data=audit,
                    )
                    tracer.set_intent(None)
                if audit.get("status") in {"ERROR", "REJECTED"} or not str(rewritten or "").strip():
                    rewritten = self._fallback_merge_clarification(
                        original_sub_query, response
                    )
                    audit["fallback_used"] = True
                item["original_sub_query"] = original_sub_query
                item["clarification_answer"] = response
                item["rewritten_sub_query"] = rewritten
                item["sub_query"] = rewritten
                item["needs_clarification"] = False
                item["clarification"] = ""
            plan = {"planned": True, "status": "planned", "intents": planned_intents}
        else:
            plan = planner_plan if isinstance(planner_plan, dict) else (
                planner(question) if callable(planner) else None
            )
        planned_intents = (
            plan.get("intents", []) if isinstance(plan, dict) else []
        )
        seen_intent_ids: set[str] = set()
        for index, intent in enumerate(planned_intents, start=1):
            intent_id = str(intent.get("intent_id") or f"intent-{index}")
            if intent_id in seen_intent_ids:
                intent_id = f"intent-{index}"
            intent["intent_id"] = intent_id
            seen_intent_ids.add(intent_id)
            sub_text = f"{intent.get('sub_query') or ''} {intent.get('source_clause') or ''}"
            if intent.get("is_out_of_domain") is True and self._is_clearly_in_domain(sub_text):
                intent["is_out_of_domain"] = False
            self._enrich_clarification_options(intent)
        if tracer is not None:
            tracer.set_intent(None)
            planner_status = (plan or {}).get("status", "unavailable") if isinstance(plan, dict) else "unavailable"
            planner_failed = planner_status in {"llm_error", "parse_error", "invalid_plan", "planner_error"}
            tracer.emit(
                "planner", FAILED if planner_failed else (OK if isinstance(plan, dict) and planned_intents else EMPTY),
                reason=str((plan or {}).get("status", "planner unavailable"))
                if isinstance(plan, dict) else "planner unavailable",
                data={
                    "planner_status": (plan or {}).get("status", "unavailable")
                    if isinstance(plan, dict) else "unavailable",
                    "planner_diagnostic": (plan or {}).get("planner_diagnostic")
                    if isinstance(plan, dict) else None,
                    "intent_count": len(planned_intents),
                    "intents": [{
                        "intent_id": str(item.get("intent_id") or ""),
                        "sub_query": str(item.get("sub_query") or ""),
                        "source_clause": str(item.get("source_clause") or ""),
                        "temporal_constraint": item.get("temporal_constraint"),
                        "temporal_expression": str(item.get("temporal_expression") or ""),
                        "is_out_of_domain": bool(item.get("is_out_of_domain")),
                        "needs_clarification": bool(item.get("needs_clarification")),
                        "clarification": str(item.get("clarification") or ""),
                        "options": list(item.get("options") or []),
                    } for item in planned_intents],
                },
            )

        if (
            not planner_state
            and len(planned_intents) == 1
            and planned_intents[0].get("is_out_of_domain") is True
        ):
            return self._ood_answer(
                u,
                RouteDecision(
                    route=ROUTE_VECTOR,
                    understanding=u,
                    reason="planner marked single intent out of domain",
                    five_route="semantic",
                ),
                0.0,
                original_question=question,
            )

        def current_planner_state() -> dict[str, Any]:
            pending = [
                item for item in planned_intents
                if item.get("needs_clarification")
                and str(item.get("clarification") or "").strip()
            ]
            pending_ids = [str(item.get("intent_id") or "") for item in pending]
            return {
                "original_question": str(
                    (planner_state or {}).get("original_question") or question
                ),
                "intents": planned_intents,
                "pending_intent_id": pending_ids[0] if pending_ids else "",
                "pending_intent_ids": pending_ids,
            }

        def pending_follow_up() -> str:
            return format_intent_clarifications(planned_intents)

        def current_planner_audit() -> dict[str, Any]:
            return {
                "original_question": str(
                    (planner_state or {}).get("original_question") or question
                ),
                "intents": [{
                    "intent_id": str(item.get("intent_id") or ""),
                    "original_sub_query": str(
                        item.get("original_sub_query") or item.get("sub_query") or ""
                    ),
                    "is_out_of_domain": bool(item.get("is_out_of_domain")),
                    "clarification": str(item.get("clarification") or ""),
                    "options": list(item.get("options") or []),
                    "clarification_answer": str(item.get("clarification_answer") or ""),
                    "rewritten_sub_query": str(item.get("rewritten_sub_query") or ""),
                    "needs_clarification": bool(item.get("needs_clarification")),
                } for item in planned_intents],
            }

        multi_planned = bool(
            isinstance(plan, dict) and plan.get("status") == "planned"
            and len(planned_intents) >= 2
        )
        if multi_planned:
            decision = RouteDecision(
                route=ROUTE_VECTOR, understanding=u,
                reason="multi-intent plan; route each sub-question",
                five_route="full",
            )
        if (
            is_multi_intent(question)
            and (not isinstance(plan, dict) or plan.get("status") != "planned")
        ):
            return LegalAnswer(
                answer=(
                    "Chưa thể xử lý câu hỏi nhiều ý do Planner không tạo được "
                    "kế hoạch phân rã hợp lệ. Vui lòng thử lại sau."
                ),
                route="error",
                metadata={"five_route": "full", "planner": plan,
                          "planner_status": (plan or {}).get("status")
                          if isinstance(plan, dict) else "unavailable",
                          "execution": "ERROR"},
            )
        if not multi_planned:
            question_temporal = parse_temporal_constraint(question)
            if (u.intent == "time_travel" and not u.anchors.dates
                    and (question_temporal or {}).get("operator") != "CURRENT"):
                if tracer is not None:
                    tracer.set_intent(question)
                    tracer.emit("legal_version", INSUFFICIENT,
                                reason="query time missing; clarification required",
                                data={"actual_version": {
                                    "as_of_date": None,
                                    "status": "missing_query_time",
                                    "items": [], "verified": False,
                                }})
                    tracer.set_intent(None)
                return LegalAnswer(
                    answer="Chưa rõ mốc thời điểm cần áp dụng quy định.",
                    route="ask",
                    follow_up="Bạn muốn xác định hiệu lực tại ngày/tháng/năm nào?",
                    metadata={"version_resolution": {
                        "verified": False, "status": "missing_query_time",
                    }},
                )
            with RuntimeStage("legal_query_routing", input_count=1) as _route_stage:
                decision = self.router.route(question)
        if (
            isinstance(plan, dict) and plan.get("planned")
            and plan.get("status") == "planned"
            and planned_intents
        ):
            decision.five_route = "full"
            active: list[dict[str, Any]] = []
            all_evidence: list[Any] = []
            seen_nodes: set[str] = set()
            clarifications: list[str] = []
            remaining = MAX_EVIDENCE
            for intent_index, intent in enumerate(planned_intents):
                sub_query = str(intent.get("sub_query") or "").strip()
                if not sub_query:
                    continue
                if intent.get("is_out_of_domain") is True:
                    active.append({
                        "intent_id": str(intent.get("intent_id") or ""),
                        "intent_index": intent_index,
                        "sub_query": sub_query,
                        "original_sub_query": str(intent.get("original_sub_query") or sub_query),
                        "source_clause": str(intent.get("source_clause") or ""),
                        "node_ids": [], "status": "stopped",
                        "execution": "SKIPPED", "evidence_status": "ood",
                        "pending": "ood_gate", "intent_verdict": "OOD",
                        "is_out_of_domain": True,
                    })
                    continue
                sub_understanding = understand(sub_query)
                intent_temporal = (
                    intent.get("temporal_constraint")
                    or parse_temporal_constraint(sub_query)
                )
                if (sub_understanding.intent == "time_travel"
                        and not sub_understanding.anchors.dates
                        and (intent_temporal or {}).get("operator") != "CURRENT"):
                    if tracer is not None:
                        tracer.set_intent(str(intent.get("intent_id") or sub_query))
                        tracer.emit("legal_version", INSUFFICIENT,
                                    reason="query time missing; clarification required",
                                    data={"actual_version": {
                                        "as_of_date": None,
                                        "status": "missing_query_time",
                                        "items": [], "verified": False,
                                    }, "intent_id": str(intent.get("intent_id") or "")})
                        tracer.set_intent(None)
                    intent["needs_clarification"] = True
                    intent["clarification"] = (
                        "Bạn muốn xác định hiệu lực của ý này tại ngày/tháng/năm nào?"
                    )
                    clarifications.append(intent["clarification"])
                    continue
                if intent.get("needs_clarification"):
                    clarification = str(intent.get("clarification") or "").strip()
                    if clarification:
                        clarifications.append(clarification)
                    continue
                try:
                    self._last_graph_relations = []
                    self._active_intent_id = str(intent.get("intent_id") or "")
                    rank_spans_before = sum(
                        1 for span in (getattr(tracer, "spans", []) if tracer is not None else [])
                        if getattr(span, "layer", "") == "retrieval_rank"
                        and getattr(span, "intent", None) == self._active_intent_id
                    )
                    if tracer is not None:
                        tracer.set_intent(self._active_intent_id or None)
                    found = self._evidence_for_subquestion(sub_query)
                    execution = "SUCCESS" if found else "EMPTY"
                    if tracer is not None:
                        rank_span_count = sum(
                            1 for span in getattr(tracer, "spans", [])
                            if getattr(span, "layer", "") == "retrieval_rank"
                            and getattr(span, "intent", None) == self._active_intent_id
                        )
                        if rank_span_count == rank_spans_before:
                            tracer.set_intent(self._active_intent_id or None)
                            tracer.emit("retrieval_rank", OK if found else EMPTY,
                                        reason="exact/direct retrieval result order",
                                        data={"node_ids_ranked": [
                                            str(getattr(ev, "node_id", "") or "") for ev in found
                                            if getattr(ev, "node_id", None)],
                                            "ranking_stage": "direct_retrieval_result",
                                            "top_k": self.top_k,
                                            "intent_id": self._active_intent_id})
                except Exception:
                    found, execution = [], "ERROR"
                finally:
                    self._active_intent_id = ""
                    if tracer is not None:
                        tracer.set_intent(None)
                if tracer is not None:
                    tracer.set_intent(str(intent.get("intent_id") or ""))
                    tracer.emit(
                        "kg_relations",
                        OK if self._last_graph_relations else EMPTY,
                        reason="relations returned by KG lookup for this intent",
                        data={"actual_relations": list(self._last_graph_relations),
                              "intent_id": str(intent.get("intent_id") or "")},
                    )
                    tracer.set_intent(None)
                local_evidence: list[Any] = []
                for ev in found:
                    nid = str(getattr(ev, "node_id", "") or "")
                    if remaining <= 0:
                        break
                    if nid and nid not in seen_nodes:
                        seen_nodes.add(nid)
                        all_evidence.append(ev)
                        local_evidence.append(ev)
                        remaining -= 1
                    elif nid and nid in seen_nodes:
                        local_evidence.append(ev)
                active.append({
                    "intent_id": str(intent.get("intent_id") or ""),
                    "intent_index": intent_index,
                    "sub_query": sub_query,
                    "original_sub_query": str(intent.get("original_sub_query") or sub_query),
                    "original_sub_question": str(intent.get("original_sub_question") or intent.get("original_sub_query") or sub_query),
                    "source_clause": str(intent.get("source_clause") or ""),
                    "rewritten_sub_query": str(intent.get("rewritten_sub_query") or ""),
                    "graph_node_ids": list(getattr(self, "_last_graph_relation_node_ids", [])),
                    "temporal_constraint": intent_temporal,
                    "temporal_expression": str(
                        intent.get("temporal_expression")
                        or (intent_temporal or {}).get("temporal_expression") or ""
                    ),
                    "node_ids": [
                        str(getattr(ev, "node_id", ""))
                        for ev in local_evidence if getattr(ev, "node_id", None)
                    ],
                    "status": "covered" if local_evidence else "stopped",
                    "execution": execution,
                    "evidence_status": (
                        "covered" if local_evidence else
                        "error" if execution == "ERROR" else "empty"
                    ),
                    "pending": None if local_evidence else (
                        "error" if execution == "ERROR" else "insufficient"
                    ),
                })

            if not active:
                pending_intent = next((
                    item for item in planned_intents
                    if item.get("needs_clarification")
                    and str(item.get("clarification") or "").strip()
                ), None)
                clarification_records = [{
                    "intent_id": str(item.get("intent_id") or ""),
                    "intent_index": index,
                    "sub_query": str(item.get("sub_query") or ""),
                    "node_ids": [], "status": "clarification",
                    "execution": "CLARIFY", "evidence_status": "clarification",
                    "pending": "clarification",
                    "clarification": str(item.get("clarification") or ""),
                    "options": list(item.get("options") or []),
                } for index, item in enumerate(planned_intents)
                    if item.get("needs_clarification")]
                metadata = {"five_route": "full", "planner": plan,
                            "planner_audit": current_planner_audit()}
                if clarification_records:
                    metadata["per_intent"] = clarification_records
                if pending_intent:
                    metadata["planner_state"] = current_planner_state()
                if planner_rewrites:
                    metadata["planner_rewrites"] = planner_rewrites
                return LegalAnswer(
                    answer="Cần làm rõ một hoặc nhiều ý trước khi tra cứu.",
                    route="ask",
                    follow_up=(pending_follow_up()
                               if pending_intent else ""),
                    metadata=metadata,
                )
            if not all_evidence:
                clarification_records = [{
                    "intent_id": str(item.get("intent_id") or ""),
                    "intent_index": index,
                    "sub_query": str(item.get("sub_query") or ""),
                    "node_ids": [], "status": "clarification",
                    "execution": "CLARIFY", "evidence_status": "clarification",
                    "pending": "clarification",
                    "clarification": str(item.get("clarification") or ""),
                    "options": list(item.get("options") or []),
                } for index, item in enumerate(planned_intents)
                    if item.get("needs_clarification")]
                all_ood = (
                    bool(active)
                    and not clarifications
                    and all(item.get("is_out_of_domain") is True for item in active)
                )
                if all_ood:
                    ood_ans = self._ood_answer(
                        u, decision, 0.0, original_question=question
                    )
                    ood_ans.metadata.update({
                        "five_route": "full",
                        "planner": plan,
                        "planner_audit": current_planner_audit(),
                        "per_intent": active,
                    })
                    return ood_ans
                metadata = {
                    "five_route": "full", "planner": plan,
                    "planner_audit": current_planner_audit(),
                    "per_intent": active + clarification_records,
                }
                if clarifications:
                    metadata["planner_state"] = current_planner_state()
                if planner_rewrites:
                    metadata["planner_rewrites"] = planner_rewrites
                ood_queries = [
                    str(item.get("sub_query") or "").strip()
                    for item in active
                    if item.get("is_out_of_domain") is True and str(item.get("sub_query") or "").strip()
                ]
                reply_text = NO_EVIDENCE_MESSAGE
                if clarifications and ood_queries:
                    reply_text = (
                        f"Nội dung ({'; '.join(ood_queries)}) nằm ngoài phạm vi hỗ trợ tra cứu "
                        "pháp luật doanh nghiệp và thuế. Với phần còn lại, vui lòng làm rõ thông tin bên dưới:"
                    )
                elif clarifications:
                    reply_text = "Cần làm rõ một hoặc nhiều ý trước khi tra cứu."
                return LegalAnswer(
                    answer=reply_text,
                    route="ask" if clarifications else decision.route,
                    follow_up=(pending_follow_up() if clarifications else "") or
                        "Chưa tìm thấy đủ căn cứ cho các ý đã nêu; vui lòng bổ sung văn bản hoặc điều khoản.",
                    metadata=metadata,
                )
            if multi_planned:
                for record in active:
                    record["_is_multi_intent_plan"] = True
            planned_answer = self._synthesize(
                question, u, decision, all_evidence, per_intent=active
            )
            if clarifications:
                planned_answer.follow_up = pending_follow_up()
                planned_answer.metadata["clarifications"] = [
                    item.get("clarification") for item in planned_intents
                    if item.get("needs_clarification") and item.get("clarification")
                ]
                planned_answer.metadata["planner_state"] = current_planner_state()
            if planner_rewrites:
                planned_answer.metadata["planner_rewrites"] = planner_rewrites
            planned_answer.metadata["planner"] = plan
            planned_answer.metadata["planner_audit"] = current_planner_audit()
            verdict_by_query = planned_answer.metadata.get("intent_verdicts") or {}
            verdict_by_id = planned_answer.metadata.get("intent_verdicts_by_id") or {}
            if not isinstance(verdict_by_query, dict):
                verdict_by_query = {}
            if not isinstance(verdict_by_id, dict):
                verdict_by_id = {}
            for record in active:
                record.pop("_is_multi_intent_plan", None)
                record_answer = (
                    planned_answer.metadata.get("per_intent_answers") or {}
                ).get(str(record.get("intent_id") or ""))
                if record_answer is not None:
                    record["answer"] = str(record_answer)
                verdict = str(
                    verdict_by_id.get(str(record.get("intent_id") or ""))
                    or verdict_by_query.get(record.get("sub_query") or "") or ""
                ).upper()
                if verdict:
                    record["intent_verdict"] = verdict
                if verdict == "INSUFFICIENT":
                    record["evidence_status"] = "insufficient"
                    record["pending"] = "insufficient"
                elif verdict in ("FAILED", "ERROR"):
                    record["evidence_status"] = "error"
                    record["pending"] = "error"
                    record["execution"] = "ERROR"
                elif verdict == "OOD":
                    record["evidence_status"] = "ood"
                    record["pending"] = "ood_gate"
            planned_answer.metadata["per_intent"] = active + [{
                "intent_id": str(item.get("intent_id") or ""),
                "intent_index": index,
                "sub_query": str(item.get("sub_query") or ""),
                "node_ids": [], "status": "clarification",
                "execution": "CLARIFY", "evidence_status": "clarification",
                "pending": "clarification",
                "clarification": str(item.get("clarification") or ""),
                "options": list(item.get("options") or []),
            } for index, item in enumerate(planned_intents) if item.get("needs_clarification")]
            return planned_answer

        from retrieval.AnchorVerifier import (
            ROUTE_ANCHOR_UNRESOLVED,
            classify_query,
        )

        five_route_res = None
        try:
            five_route_res = classify_query(
                question, u,
                llm=self._route_classify_llm(),
                source=self.anchor_verify_source(),
            )
        except Exception:
            five_route_res = None
        decision.five_route = (
            "full" if is_multi_intent(question) else
            (five_route_res.route if five_route_res else "")
        )
        self._verified_pins = (
            five_route_res.pin_node_ids() if five_route_res else []
        )
        if tracer is not None:
            tracer.emit(
                "router", OK,
                reason=f"route={decision.route} mode={getattr(decision, 'mode', '-')}",
                data={
                    "route": decision.route,
                    "confidence": round(decision.confidence, 4),
                    "target_node_ids": list(decision.target_node_ids or []),
                },
            )
            tracer.emit(
                "route_decision",
                OK if five_route_res is not None else SKIPPED,
                reason=(five_route_res.reason if five_route_res else "degrade"),
                data={
                    "five_route": decision.five_route,
                    "is_full": is_multi_intent(question),
                    "llm_calls_added": (
                        five_route_res.llm_calls_added if five_route_res else 0
                    ),
                    "n_checks": len(five_route_res.checks) if five_route_res else 0,
                    "pins": five_route_res.pin_node_ids() if five_route_res else [],
                },
            )

        if (
            five_route_res is not None
            and five_route_res.route == ROUTE_ANCHOR_UNRESOLVED
            and not is_multi_intent(question)
        ):
            pins = five_route_res.pin_node_ids()
            evidences = self.kg.evidence_for_many(pins) if pins else []
            if tracer is not None:
                tracer.emit(
                    "anchor_verify", FAILED,
                    reason=five_route_res.reason,
                    data={
                        "missing": [
                            {"vb": c.vb, "level": c.level,
                             "missing": c.missing, "ok": c.ok}
                            for c in five_route_res.checks
                        ],
                        "n_pins": len(evidences),
                    },
                )
            if evidences:
                ans = self._synthesize(question, u, decision, evidences)
                ans.follow_up = five_route_res.follow_up or ans.follow_up
                return ans
            return LegalAnswer(
                answer=(
                    "Không tra được điều/khoản bạn chỉ định trong dữ liệu "
                    "hiện có (văn bản hoặc điều/khoản chưa có trong cơ sở "
                    "dữ liệu). " + OOD_NO_ANSWER_MESSAGE
                ),
                evidence=[],
                route=decision.route,
                confidence=decision.confidence,
                follow_up=five_route_res.follow_up
                or "Bạn có thể nêu rõ số hiệu văn bản hoặc điều/khoản "
                   "cần tra không?",
                dataset=(
                    decision.datasets[0] if decision.datasets else None
                ),
                metadata={"anchor_unresolved": True, "five_route": "anchor_unresolved"},
            )

        from retrieval.AnchorVerifier import ROUTE_EXACT
        if (
            five_route_res is not None
            and five_route_res.route == ROUTE_EXACT
            and self._verified_pins
        ):
            with RuntimeStage("legal_exact_retrieval", input_count=len(self._verified_pins)) as _exact_stage:
                exact_evidences = self.kg.evidence_for_many(self._verified_pins)
                _exact_stage.data["output_count"] = len(exact_evidences)
            if tracer is not None:
                tracer.emit(
                    "kg_lookup", OK if exact_evidences else EMPTY,
                    reason="verified EXACT: direct provision lookup",
                    data={"n_nodes": len(self._verified_pins),
                          "n_evidence": len(exact_evidences)},
                )
            if exact_evidences:
                return self._synthesize(
                    question, u, decision, exact_evidences
                )

        if decision.route == ROUTE_FAST_TRACK:
            node_ids = decision.target_node_ids
            evidences = self.kg.evidence_for_many(node_ids)
            if tracer is not None:
                tracer.emit(
                    "kg_lookup",
                    OK if evidences else EMPTY,
                    reason="fast-track: tra KG tất định",
                    data={"n_nodes": len(node_ids), "n_evidence": len(evidences)},
                )
            if evidences:
                return self._synthesize(
                    question, u, decision, evidences
                )

        with RuntimeStage("legal_vector_retrieval", input_count=1) as _vector_stage:
            hits = self._vector_hits(question, decision)
            node_ids = self._node_ids_from_hits(hits)
            _vector_stage.data["output_count"] = len(hits)
        if tracer is not None:
            tracer.emit(
                "faiss", OK if hits else EMPTY,
                reason="vector recall (hybrid dense+sparse + RRF)",
                data={"n_hits": len(hits)},
            )

        pins = self._verified_pins or list(anchor_node_ids(u))
        for nid in pins:
            if nid not in node_ids:
                node_ids.append(nid)

        with RuntimeStage("legal_graph_expansion", input_count=len(node_ids)) as _graph_stage:
            node_ids = self._enrich_with_graph_relations(
                u, node_ids
            )
            _graph_stage.data["output_count"] = len(node_ids)
        if tracer is not None:
            tracer.emit(
                "graph_b1", OK,
                reason="mở rộng quan hệ AMENDS/REPEALS/GUIDES (B1)",
                data={"pool_after_b1": len(node_ids)},
            )

        with RuntimeStage("legal_evidence_fusion", input_count=len(node_ids)) as _fusion_stage:
            evidences = self.kg.evidence_for_many(node_ids)
            _fusion_stage.data["output_count"] = len(evidences)
        if tracer is not None:
            tracer.emit(
                "merge", OK if evidences else EMPTY,
                reason="merge/dedup: materialize node -> evidence (dedup theo node_id)",
                data={"pool": len(node_ids), "n_evidence": len(evidences)},
            )

        with RuntimeStage("legal_gap_fill", input_count=len(evidences)) as _gap_stage:
            evidences, gap_meta = self.decomposer.fill(
                question, evidences, self._evidence_for_subquestion
            )
        self.last_gap_meta = gap_meta
        if tracer is not None:
            cov_state, cov_reason = coverage_state(gap_meta)
            tracer.emit(
                "coverage", cov_state, reason=cov_reason,
                data={
                    "stop_reason": gap_meta.get("stop_reason", ""),
                    "filled": gap_meta.get("filled", 0),
                    "rounds": gap_meta.get("rounds", 0),
                    "n_intents": len(gap_meta.get("per_intent") or []),
                },
            )

        if not evidences:
            return LegalAnswer(
                answer=NO_EVIDENCE_MESSAGE,
                route=decision.route,
                confidence=decision.confidence,
                follow_up=(
                    gap_meta.get("clarify")
                    or "Chưa tìm thấy quy định phù hợp trong dữ liệu hiện có. "
                       "Bạn hãy nêu rõ số hiệu văn bản hoặc điều/khoản cần tra."
                ),
                dataset=decision.datasets[0] if decision.datasets else None,
                primary_evidence=[],
                legal_context=[],
                metadata={"abstain": True, "retrieval_status": "INSUFFICIENT",
                          "decomposition": gap_meta},
            )

        answer = self._synthesize(
            question, u, decision, evidences,
            per_intent=gap_meta.get("per_intent"),
        )
        if gap_meta.get("clarify"):
            answer.follow_up = str(gap_meta["clarify"])
            answer.metadata["decomposition_clarify"] = str(gap_meta["clarify"])
        return answer

    def _needs_relation(
        self, evidences: list[Any], u: QueryUnderstanding
    ) -> bool:
        """Có cần lớp Graphiti (quan hệ) không?"""
        if u.intent in ("hieu_luc", "time_travel", "so_sanh"):
            return True
        if self._has_relation_keyword(u.query):
            return True
        if not evidences:
            return True
        return False

    @staticmethod
    def _has_relation_keyword(query: str) -> bool:
        """Từ khóa quan hệ (đồng bộ với bộ trong GraphitiBridge)."""
        try:
            from agents.GraphitiBridge import GraphitiBridge

            keys: list[str] = []
            for rel_keys in GraphitiBridge.RELATION_KEYWORDS.values():
                keys.extend(rel_keys)
            keys.extend(("hiệu lực", "còn hiệu lực", "phạm vi áp dụng"))
            q = (query or "").lower()
            return any(k in q for k in keys)
        except Exception:
            return False

    def _final_rerank(
        self,
        question: str,
        evidences: list[Any],
        graphiti_facts: list[dict[str, Any]],
        anchor_node_ids: list[str] | None = None,
    ) -> tuple[list[Any], list[dict[str, Any]], float]:
        """X2: rerank CHUNG trên pool đã gộp (nội bộ + graphiti)."""
        if not evidences and not graphiti_facts:
            return evidences, graphiti_facts, 0.0

        rerank_fn = self.rerank_fn or self._default_rerank_fn()
        anchor_ids = set(anchor_node_ids or [])

        if rerank_fn is None:
            out_int = []
            for idx, r in enumerate(evidences):
                nid = str(getattr(r, "node_id", "") or "")
                boost = 1.0 if nid in anchor_ids else 0.0
                out_int.append((boost - idx * 0.001, idx, r))
            out_int.sort(key=lambda x: x[0], reverse=True)
            return [x[2] for x in out_int][: self.top_k], [], 0.0

        pool: list[dict[str, Any]] = []
        for ev in evidences:
            pool.append({
                "text": getattr(ev, "text", "") or "",
                "_origin": "internal",
                "_ev": ev,
            })
        for gf in graphiti_facts:
            pool.append({
                "text": gf.get("text") or gf.get("fact") or "",
                "_origin": "graphiti",
                "_gf": gf,
            })

        try:
            ranked = rerank_fn(question, pool)
        except Exception:
            return evidences, graphiti_facts, 0.0

        if not ranked:
            return evidences, graphiti_facts, 0.0

        best_score = max(float(r.get("score") or 0.0) for r in ranked)
        ranked = ranked[: self.top_k]

        pinned: list[Any] = []
        pinned_ids: set[str] = set()
        if anchor_ids:
            for item in ranked:
                ev = item.get("_ev")
                if ev is None:
                    continue
                nid = getattr(ev, "node_id", None) or ""
                if nid in anchor_ids and nid not in pinned_ids:
                    pinned.append(ev)
                    pinned_ids.add(nid)
            for ev in evidences:
                nid = getattr(ev, "node_id", None) or ""
                if nid in anchor_ids and nid not in pinned_ids:
                    pinned.append(ev)
                    pinned_ids.add(nid)

        out_internal: list[Any] = []
        out_graphiti: list[dict[str, Any]] = []
        seen_ids: set[str] = set(pinned_ids)
        for item in ranked[: max(0, self.top_k - len(pinned))]:
            origin = item.get("_origin")
            if origin == "internal":
                ev = item.get("_ev")
                if ev is None:
                    continue
                nid = getattr(ev, "node_id", None) or ""
                if nid in seen_ids:
                    continue
                seen_ids.add(nid)
                out_internal.append(ev)
            elif origin == "graphiti":
                gf = item.get("_gf")
                if gf is not None:
                    out_graphiti.append(gf)

        return pinned + out_internal, out_graphiti, best_score

    def _polish_unified_message(
        self,
        original_question: str,
        draft_text: str,
        all_evidence: list[dict[str, Any]],
        primary_evidence: list[dict[str, Any]],
        *,
        is_ood_only: bool = False,
    ) -> str:
        """Biên tập đầu ra thống nhất qua Luna, khóa chặt citation chống bịa."""
        clean_draft = (draft_text or "").strip()
        if not clean_draft:
            return clean_draft
        llm = getattr(self, "llm", None)
        if llm is None or not getattr(llm, "available", lambda: False)():
            return clean_draft
        if is_ood_only:
            prompt = (
                "Bạn là Luna — trợ lý tra cứu pháp luật doanh nghiệp và thuế Việt Nam.\n"
                "Người dùng vừa gửi câu hỏi ngoài phạm vi tra cứu pháp luật doanh nghiệp/thuế.\n"
                f"Câu hỏi người dùng: {original_question}\n"
                f"Nội dung cần truyền đạt: {clean_draft}\n\n"
                "Hãy viết lại phản hồi ngắn gọn, tự nhiên, lịch sự bằng tiếng Việt, nêu rõ nội dung "
                "này nằm ngoài phạm vi hỗ trợ pháp luật doanh nghiệp & thuế và gợi ý người dùng "
                "đặt câu hỏi trong lĩnh vực này. Tuyệt đối không nêu số hiệu văn bản hay điều luật."
            )
        else:
            prompt = (
                "Bạn là Luna — trợ lý tra cứu pháp luật doanh nghiệp và thuế Việt Nam.\n"
                "Hãy biên tập lại phần tổng hợp kết quả dưới đây thành câu trả lời mạch lạc, "
                "đồng nhất văn phong, dễ đọc cho người dùng.\n\n"
                f"Câu hỏi gốc: {original_question}\n\n"
                f"Kết quả đã xác minh theo từng ý:\n{clean_draft}\n\n"
                "QUY TẮC BẮT BUỘC:\n"
                "1. Giữ nguyên đầy đủ nội dung pháp lý và tất cả trích dẫn văn bản/điều/khoản có trong bản nháp.\n"
                "2. Tuyệt đối KHÔNG tự thêm số hiệu văn bản, số điều hoặc số khoản mới không có trong bản nháp.\n"
                "3. Với ý ngoài phạm vi hỗ trợ (OOD) hoặc ý thiếu thông tin, giữ rõ thông báo tương ứng, không suy diễn.\n"
                "4. Không chèn thẻ kỹ thuật kiểu [[INTENT:1]] trong câu trả lời cuối cùng."
            )
        try:
            sp = getattr(llm, "set_purpose", None)
            if sp:
                sp("unified_synthesis")
            polished = str(llm.complete(prompt) or "").strip()
        except Exception:
            return clean_draft
        if not polished:
            return clean_draft
        if is_ood_only:
            if re.search(r"\b\d{1,4}\s*/\s*\d{4}\s*/\s*[A-ZĐ0-9-]+\b", polished, re.I):
                return clean_draft
            return polished
        unsupported = (
            self._unsupported_document_citations(polished, all_evidence)
            + self._unsupported_provision_citations(polished, primary_evidence)
        )
        if unsupported:
            return clean_draft
        return polished

    def _ood_answer(
        self,
        u: QueryUnderstanding,
        decision: RouteDecision,
        rerank_score: float,
        original_question: str = "",
    ) -> LegalAnswer:
        """Trả lời an toàn khi câu hỏi ngoài phạm vi DB (P7 X4)."""
        return LegalAnswer(
            answer=OOD_OUT_OF_SCOPE_MESSAGE,
            evidence=[],
            route=decision.route,
            confidence=decision.confidence,
            follow_up="",
            dataset=u.legal_group,
            metadata={
                "ood": True,
                "rerank_score": round(rerank_score, 4),
            },
        )

    def _default_rerank_fn(self) -> Any | None:
        """Lấy reranker (BGE-Reranker-M3). None nếu không dùng được."""
        if self._rerank_fn_cache is not _UNSET:
            return self._rerank_fn_cache
        fn = None
        try:
            from retrieval.Reranker import rerank_for_search

            fn = rerank_for_search
        except Exception:
            fn = None
        self._rerank_fn_cache = fn
        return fn

    def _synthesize(
        self,
        question: str,
        u: QueryUnderstanding,
        decision: RouteDecision,
        evidences: list[Any],
        per_intent: list[dict[str, Any]] | None = None,
    ) -> LegalAnswer:
        """Ghép evidence -> prompt -> LLM -> câu trả lời kèm căn cứ."""
        is_multi_intent_plan = any(
            bool(item.get("_is_multi_intent_plan")) for item in (per_intent or [])
        )
        if per_intent and (is_multi_intent_plan or len(per_intent) >= 2):
            return self._synthesize_per_intent(
                question, u, decision, evidences, per_intent
            )

        # Rerank internal evidence first so Graphiti cannot rescue an OOD/low-score
        # request. The final pass still ranks the admissible internal + Graphiti pool.
        preflight_evidences, _, preflight_score = self._final_rerank(
            question, evidences, [], anchor_node_ids=self._pin_ids(u)
        )
        has_anchor = bool(self._pin_ids(u))
        preflight_ood = (
            not has_anchor
            and preflight_score > 0.0
            and preflight_score < OOD_REJECT_THRESHOLD
        )
        if not preflight_ood and self._needs_relation(preflight_evidences, u):
            graphiti_text, graphiti_facts = self.graphiti_block(question)
        else:
            graphiti_text, graphiti_facts = "", []

        evidences, graphiti_facts, rerank_score = self._final_rerank(
            question,
            preflight_evidences,
            graphiti_facts,
            anchor_node_ids=self._pin_ids(u),
        )
        if preflight_ood:
            return self._ood_answer(u, decision, preflight_score, original_question=question)
        pins_single = self._pin_ids(u)
        tracer = getattr(self, "tracer", None)
        if tracer is not None:
            tracer.emit(
                "rerank", OK,
                reason="rerank CHUNG (nội bộ + graphiti), pin anchor đầu pool",
                data={
                    "n_internal": len(evidences),
                    "n_graphiti": len(graphiti_facts),
                    "best_score": round(rerank_score, 4),
                },
            )

        if (
            not list(pins_single)
            and rerank_score > 0.0
            and rerank_score < OOD_REJECT_THRESHOLD
        ):
            if tracer is not None:
                tracer.emit(
                    "ood_gate", FAILED,
                    reason=(
                        "chặn OOD: rerank top-1 "
                        f"{round(rerank_score, 4)} < {OOD_REJECT_THRESHOLD}, "
                        "không có anchor -> không bịa, trả 'chưa có trong DB'"
                    ),
                    data={"best_score": round(rerank_score, 4)},
                )
            return self._ood_answer(
                u, decision, rerank_score, original_question=question
            )

        status_block = self._status_block(
            [e.node_id for e in evidences], u
        )
        version_resolution = None
        if u.intent in ("hieu_luc", "time_travel"):
            with RuntimeStage("legal_version_resolution", input_count=len(evidences)) as _version_stage:
                status_block, version_resolution = self._resolve_versions(
                    evidences, u, as_of_date=self._query_time
                )
            if tracer is not None:
                tracer.set_intent(question)
                tracer.emit(
                    "legal_version",
                    OK if version_resolution.get("items") else EMPTY,
                    reason=str(version_resolution.get("status") or "version result recorded"),
                    data={"actual_version": {
                        "as_of_date": version_resolution.get("as_of_date"),
                        "status": version_resolution.get("status"),
                        "items": version_resolution.get("items", []),
                        "verified": bool(version_resolution.get("verified")),
                    }},
                )
                if tracer is not None:
                    tracer.set_intent(None)
            if not version_resolution.get("verified"):
                prim = self._tag_evidence_group(evidences, "primary", "processed_kb")
                ctx = self._filter_relevant_graphiti_facts(
                    self._tag_evidence_group(graphiti_facts, "legal_context", "graphiti"),
                    prim,
                    u,
                )
                return LegalAnswer(
                    answer=(
                        "Chưa đủ căn cứ để kết luận hiệu lực theo thời điểm hỏi. "
                        "KG chỉ cung cấp trạng thái/các quan hệ đã ingest; cần "
                        "đối chiếu văn bản chính thức và phạm vi điều khoản."
                    ),
                    evidence=prim + ctx,
                    primary_evidence=prim,
                    legal_context=ctx,
                    route=decision.route,
                    confidence=decision.confidence,
                    status_block=status_block,
                    dataset=u.legal_group,
                    metadata={
                        "five_route": decision.five_route,
                        "version_resolution": version_resolution,
                    },
                )

        primary_evidence = self._tag_evidence_group(
            evidences, "primary", "processed_kb"
        )
        raw_legal_context = self._tag_evidence_group(
            graphiti_facts, "legal_context", "graphiti"
        )
        legal_context = self._filter_relevant_graphiti_facts(
            raw_legal_context, primary_evidence, u
        )
        if not legal_context:
            graphiti_text = ""
        all_evidence = primary_evidence + legal_context

        prompt = build_legal_prompt(
            question, evidences, status_block, graphiti_text
        )

        if not self._anchor_match_ok(u, primary_evidence):
            return LegalAnswer(
                answer=(
                    "Chưa đủ căn cứ: câu hỏi nêu đích danh điều khoản "
                    "nhưng nguồn đã truy xuất không chứa provision khớp "
                    "đúng điều đó. Vui lòng nêu rõ lại số hiệu văn bản "
                    "và điều/khoản cần tra."
                ),
                evidence=all_evidence,
                primary_evidence=primary_evidence,
                legal_context=legal_context,
                route=decision.route,
                confidence=decision.confidence,
                status_block=status_block,
                dataset=u.legal_group,
                metadata={
                    "five_route": decision.five_route,
                    "retrieval_status": "INSUFFICIENT",
                    "abstain": True,
                    "anchor_mismatch": True,
                },
            )

        try:
            with RuntimeStage("legal_synthesis", input_count=len(all_evidence)) as _synth_stage:
                _sp = getattr(self.llm, "set_purpose", None)
                if _sp:
                    _sp("synthesis")
                text = self.llm.complete(prompt)
        except Exception:
            fallback_text = self._grounded_fallback_text(
                1, question, primary_evidence
            )
            return LegalAnswer(
                answer=fallback_text,
                evidence=all_evidence,
                primary_evidence=primary_evidence,
                legal_context=legal_context,
                route=decision.route,
                confidence=decision.confidence,
                status_block=status_block,
                dataset=u.legal_group,
                metadata={
                    "llm_error": True,
                    "claim_evidence_review": {
                        "status": "automatic_provision_linkage",
                        "claims": self._claim_evidence_review(
                            fallback_text, primary_evidence
                        ),
                    },
                },
            )

        with RuntimeStage("legal_evidence_validation", input_count=len(all_evidence)) as _validation_stage:
            unsupported = (
                self._unsupported_document_citations(text, all_evidence)
                + self._unsupported_provision_citations(text, primary_evidence)
            )
        if unsupported:
            return LegalAnswer(
                answer=(
                    "Chưa thể dùng câu trả lời được tạo vì có số hiệu văn bản "
                    "không xuất hiện trong nguồn đã truy xuất. Cần kiểm tra lại nguồn."
                ),
                evidence=all_evidence,
                primary_evidence=primary_evidence,
                legal_context=legal_context,
                route=decision.route,
                confidence=decision.confidence,
                status_block=status_block,
                dataset=u.legal_group,
                metadata={"synthesis_validation": {
                    "passed": False,
                    "unsupported_document_citations": unsupported,
                }},
            )

        is_insufficient_answer = bool(
            NO_EVIDENCE_MESSAGE in (text or "")
            or (
                "hiện chưa tìm thấy đủ căn cứ pháp lý" in (text or "").lower()
                and "chưa thể đưa ra kết luận" in (text or "").lower()
            )
        )
        return LegalAnswer(
            answer=text,
            evidence=all_evidence,
            primary_evidence=primary_evidence,
            legal_context=legal_context,
            route=decision.route,
            confidence=decision.confidence,
            status_block=status_block,
            dataset=u.legal_group,
            metadata={
                "five_route": decision.five_route,
                "pins": list(getattr(self, "_verified_pins", []) or []),
                "abstain": is_insufficient_answer,
                **({"retrieval_status": "INSUFFICIENT"} if is_insufficient_answer else {}),
                "synthesis_validation": {"passed": True},
                "claim_evidence_review": {
                    "status": "automatic_provision_linkage",
                    "claims": self._claim_evidence_review(text, primary_evidence),
                },
                **({"version_resolution": version_resolution}
                   if version_resolution is not None else {}),
            },
        )

    @staticmethod
    def _unsupported_document_citations(
        answer: str, evidence: list[dict[str, Any]]
    ) -> list[str]:
        """Reject explicit legal document numbers absent from retrieved sources."""
        pattern = re.compile(r"\b\d{1,4}\s*/\s*\d{4}\s*/\s*[A-ZĐ0-9-]+\b", re.I)

        def canonical(value: str) -> str:
            return re.sub(r"\s+", "", value).upper()

        source_text = []
        for item in evidence:
            source_text.append(str(item.get("citation") or ""))
            source_text.append(str(item.get("text") or ""))
            metadata = item.get("metadata") or {}
            source_text.append(str(metadata.get("so_hieu") or ""))
        allowed = {
            canonical(match.group(0))
            for match in pattern.finditer(" ".join(source_text))
        }
        cited = {canonical(match.group(0)) for match in pattern.finditer(answer or "")}
        return sorted(cited - allowed)

    @staticmethod
    def _tag_evidence_group(
        items: list[Any], evidence_class: str, origin: str
    ) -> list[dict[str, Any]]:
        tagged: list[dict[str, Any]] = []
        for item in items:
            data = item.to_dict() if hasattr(item, "to_dict") else dict(item)
            data["evidence_class"] = evidence_class
            metadata = data.get("metadata") or {}
            data["provenance"] = {
                "origin": origin,
                "node_id": data.get("node_id") or metadata.get("source_node"),
                "citation": data.get("citation"),
                "source_node": metadata.get("source_node"),
                "target_node": metadata.get("target_node"),
            }
            tagged.append(data)
        return tagged

    @staticmethod
    def _anchor_match_ok(u: QueryUnderstanding, primary_evidence: list[dict[str, Any]]) -> bool:
        """Fix C: query nêu đích danh (văn bản + điều) thì primary evidence phải khớp."""
        anchors = getattr(u, "anchors", None)
        if anchors is None:
            return True
        docs = [str(d).strip() for d in (getattr(anchors, "doc_numbers", None) or []) if str(d).strip()]
        articles = [str(a).strip() for a in (getattr(anchors, "articles", None) or []) if str(a).strip()]
        if not docs or not articles:
            return True

        def canon(value: str) -> str:
            value = str(value or "").upper()
            value = re.sub(r"[\s\-_]", "", value)
            return value

        doc_set = {canon(d) for d in docs}
        art_set = {canon(a) for a in articles}
        for ev in primary_evidence:
            meta = ev.get("metadata") or {}
            ev_doc = canon(meta.get("so_hieu"))
            ev_art = canon(meta.get("dieu"))
            if not (ev_doc or ev_art):
                continue
            doc_ok = any(
                ev_doc.startswith(d) or d.startswith(ev_doc) for d in doc_set if d
            ) if ev_doc else True
            art_ok = (not ev_art) or ev_art in art_set
            if doc_ok and art_ok:
                return True
        return False

    @staticmethod
    def _unsupported_provision_citations(
        answer: str, primary_evidence: list[dict[str, Any]]
    ) -> list[str]:
        """Check only explicit document/article/clause citation pairs."""
        doc_re = re.compile(r"\b\d{1,4}\s*/\s*\d{4}\s*/\s*[A-ZĐ0-9-]+\b", re.I)
        article_re = re.compile(r"(?:điều|dieu)\s*(\d+[a-z]?)\b", re.I)
        clause_re = re.compile(r"(?:khoản|khoan)\s*(\d+[a-z]?)\b", re.I)

        def norm(value: str) -> str:
            return re.sub(r"\s+", "", value).upper()

        provision_index: dict[str, set[tuple[str, str]]] = {}
        for item in primary_evidence:
            metadata = item.get("metadata") or {}
            doc_ids = [str(metadata.get("so_hieu") or "")]
            citation = str(item.get("citation") or "")
            doc_ids.extend(m.group(0) for m in doc_re.finditer(citation))
            articles = {str(metadata.get("dieu") or "").strip()}
            articles.update(m.group(1) for m in article_re.finditer(citation))
            clauses = {str(metadata.get("khoan") or "").strip()}
            clauses = {c for c in clauses if c}
            for doc_id in doc_ids:
                if not doc_id:
                    continue
                for article in articles - {""}:
                    provision_index.setdefault(norm(doc_id), set()).add(
                        (article, "*")
                    )
                    for clause in clauses:
                        provision_index[norm(doc_id)].add((article, clause))

        unsupported: list[str] = []
        for match in doc_re.finditer(answer or ""):
            doc_id = norm(match.group(0))
            left = max(
                answer.rfind("\n", 0, match.start()),
                answer.rfind(";", 0, match.start()),
                answer.rfind(".", 0, match.start()),
                answer.rfind("]", 0, match.start()),
            )
            right_candidates = [
                pos for pos in (
                    answer.find("\n", match.end()),
                    answer.find(";", match.end()),
                    answer.find(".", match.end()),
                    answer.find("[", match.end()),
                ) if pos >= 0
            ]
            right = min(right_candidates) if right_candidates else len(answer)
            window = answer[max(0, left + 1):right]
            articles = [m.group(1) for m in article_re.finditer(window)]
            clauses = [m.group(1) for m in clause_re.finditer(window)]
            for article in articles:
                allowed = provision_index.get(doc_id, set())
                if not any(a == article for a, _c in allowed):
                    unsupported.append(f"{match.group(0)} Điều {article}")
                elif clauses and not any(
                    a == article and (c == "*" or c in clauses)
                    for a, c in allowed
                ):
                    unsupported.append(
                        f"{match.group(0)} Điều {article} Khoản {clauses[0]}"
                    )
        return sorted(set(unsupported))

    @staticmethod
    def _normalize_per_intent_citations(
        section: str, ranked: list[Any]
    ) -> str:
        """Chỉ chuẩn hóa document/article/clause có đúng evidence local."""
        normalized = section or ""
        for evidence in ranked:
            metadata = (
                evidence.metadata if hasattr(evidence, "metadata")
                else (evidence.get("metadata") or {}) if isinstance(evidence, dict)
                else {}
            )
            doc = str(metadata.get("so_hieu") or "")
            article = str(metadata.get("dieu") or "")
            clause = str(metadata.get("khoan") or "")
            if not doc or not article:
                continue
            pattern_doc = re.escape(doc.replace(" ", ""))
            pattern_doc = pattern_doc.replace(r"/", r"\s*/\s*")
            article_patterns = (
                rf"Điều\s+{re.escape(article)}\s*\(\s*{pattern_doc}\s*\)",
                rf"Điều\s+{re.escape(article)}\s*{pattern_doc}",
            )
            exact = (
                f"Điều {article} Khoản {clause} ({doc})"
                if clause else f"Điều {article} ({doc})"
            )
            for pattern in article_patterns:
                if clause:
                    normalized = re.sub(
                        pattern,
                        lambda _m: exact,
                        normalized,
                        flags=re.I,
                    )
        return normalized

    @staticmethod
    def _claim_evidence_review(
        answer: str, primary_evidence: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Build a review ledger; citation matches are not proof of entailment."""
        doc_re = re.compile(r"\b\d{1,4}\s*/\s*\d{4}\s*/\s*[A-ZĐ0-9-]+\b", re.I)
        article_re = re.compile(r"(?:điều|dieu)\s*(\d+)\b", re.I)
        explicit_clause_re = re.compile(
            r"(?:\[\s*)?(?:Điều|dieu)\s*(\d+)\s*"
            r"(?:Khoản|khoan)\s*(\d+)\s*(?:\(?[^)\n]*?\)?)?",
            re.I,
        )
        sentences = [
            s.strip(" -\t") for s in re.split(r"(?<=[.!?])\s+|\n+", answer or "")
            if s.strip(" -\t")
        ]
        ledger = []
        for sentence in sentences:
            docs = [m.group(0) for m in doc_re.finditer(sentence)]
            articles = [m.group(1) for m in article_re.finditer(sentence)]
            clauses: list[str] = []
            for dm in doc_re.finditer(sentence):
                doc_start = max(0, dm.start() - 80)
                doc_end = min(len(sentence), dm.end() + 80)
                window = sentence[doc_start:doc_end]
                clauses.extend(
                    cm.group(2)
                    for cm in explicit_clause_re.finditer(window)
                )
            clauses = list(dict.fromkeys(clauses))
            matched = []
            for item in primary_evidence:
                metadata = item.get("metadata") or {}
                citation = str(item.get("citation") or "")
                so = str(metadata.get("so_hieu") or "")
                article = str(metadata.get("dieu") or "")
                clause = str(metadata.get("khoan") or "")
                doc_matches = bool(docs) and any(
                    d.replace(" ", "").upper()
                    in (so + " " + citation).replace(" ", "").upper()
                    for d in docs
                )
                article_only_claim = bool(articles) and not docs
                article_matches = bool(articles) and article in articles
                clause_matches = (not clauses) or (clause in clauses)
                if (
                    (doc_matches or (article_only_claim and article_matches))
                    and (not articles or article_matches)
                    and clause_matches
                ):
                    matched.append({
                        "node_id": item.get("node_id"),
                        "citation": citation,
                        "intent_indices": (metadata.get("intent_indices")
                                           or ([metadata["intent_index"]]
                                               if metadata.get("intent_index") is not None else [])),
                    })
            ledger.append({
                "claim_text": sentence,
                "cited_documents": docs,
                "cited_articles": articles,
                "cited_clauses": clauses,
                "matched_primary_evidence": matched,
                "link_status": "linked" if matched else "unlinked",
                "status": ("human_review_required" if matched else "unlinked")
                if docs or articles else "no_explicit_citation",
            })
        return ledger

    # -- F5b: rerank + tổng hợp theo TỪNG Ý CON (mỗi ý = 1 câu đơn) ------

    def _rerank_intent(
        self,
        sub_query: str,
        pool: list[Any],
        anchor_ids: list[str] | None = None,
    ) -> tuple[list[Any], float]:
        """F5b: xếp hạng pool evidence RIÊNG bằng câu con (sub_query) của ý."""
        anchor_ids = set(anchor_ids or [])
        tracer = getattr(self, "tracer", None)
        intent_id = str(getattr(self, "_active_intent_id", "") or "")

        def emit_rank(node_ids: list[str], stage: str, state: str = OK) -> None:
            if tracer is None:
                return
            tracer.set_intent(intent_id or None)
            tracer.emit("retrieval_rank", state,
                        reason="ranked node IDs captured for retrieval metrics",
                        data={"node_ids_ranked": node_ids, "ranking_stage": stage,
                              "top_k": self.top_k, "intent_id": intent_id})

        if not pool:
            emit_rank([], "empty_pool", EMPTY)
            return [], 0.0
        rerank_fn = self.rerank_fn or self._default_rerank_fn()
        if rerank_fn is None:
            emit_rank([str(getattr(e, "node_id", "") or "") for e in pool if getattr(e, "node_id", None)],
                      "fallback_pool_order")
            return list(pool[: self.top_k]), 0.0
        items = [
            {"text": getattr(e, "text", "") or "", "_ev": e} for e in pool
        ]
        try:
            ranked = rerank_fn(sub_query, items)
        except Exception:
            emit_rank([str(getattr(e, "node_id", "") or "") for e in pool if getattr(e, "node_id", None)],
                      "reranker_error_pool_order", FAILED)
            return list(pool[: self.top_k]), 0.0
        if not ranked:
            emit_rank([str(getattr(e, "node_id", "") or "") for e in pool if getattr(e, "node_id", None)],
                      "empty_reranker_pool_order")
            return list(pool[: self.top_k]), 0.0
        emit_rank([str(getattr(item.get("_ev"), "node_id", "") or "")
                   for item in ranked if item.get("_ev") is not None
                   and getattr(item.get("_ev"), "node_id", None)],
                  "post_rerank_pre_topk")
        best = max(float(r.get("score") or 0.0) for r in ranked)
        ranked_top = ranked[: self.top_k]
        pinned: list[Any] = []
        pinned_ids: set[str] = set()
        if anchor_ids:
            for it in ranked_top:
                ev = it.get("_ev")
                if ev is None:
                    continue
                nid = getattr(ev, "node_id", None) or ""
                if nid in anchor_ids and nid not in pinned_ids:
                    pinned.append(ev)
                    pinned_ids.add(nid)
            for e in pool:
                nid = getattr(e, "node_id", None) or ""
                if nid in anchor_ids and nid not in pinned_ids:
                    pinned.append(e)
                    pinned_ids.add(nid)
        out: list[Any] = []
        seen: set[str] = set()
        for ev in pinned + [it.get("_ev") for it in ranked_top]:
            if ev is None:
                continue
            nid = getattr(ev, "node_id", None) or ""
            if nid in seen:
                continue
            seen.add(nid)
            out.append(ev)
        return out[: self.top_k], best

    @staticmethod
    def _intent_verdict(
        it: dict[str, Any], intent_anchors: list[str], intent_ood: bool
    ) -> str:
        """P-B (B1 + điều chỉnh #3): intent_verdict (KẾT LUẬN CUỐI) của 1 ý."""
        status = str(it.get("status") or "")
        execution = str(it.get("execution") or "")
        pending = it.get("pending")
        if status == "covered" and execution not in ("FAILED", "ERROR"):
            return VERDICT_COVERED
        if execution in ("FAILED", "ERROR") or pending in ("failed", "error"):
            return VERDICT_FAILED
        if status == "stopped":
            if pending == "ood_gate":
                return VERDICT_OOD if intent_ood else VERDICT_INSUFFICIENT
            if pending == "insufficient":
                if intent_ood and not intent_anchors:
                    return VERDICT_OOD
                return VERDICT_INSUFFICIENT
            return VERDICT_INSUFFICIENT
        return VERDICT_INSUFFICIENT

    def _synthesis_budget(
        self,
        ranked: list[Any],
        pin_ids: list[str],
        graph_node_ids: list[str],
        evidences: list[Any],
    ) -> list[Any]:
        """Build the bounded prompt evidence: pins + graph + 3 semantic nodes."""
        by_id = {
            str(getattr(e, "node_id", "") or ""): e
            for e in list(evidences or []) + list(ranked or [])
            if getattr(e, "node_id", None)
        }
        pinned: list[Any] = []
        seen: set[str] = set()
        for nid in pin_ids:
            e = by_id.get(str(nid))
            if e is not None and str(nid) not in seen:
                seen.add(str(nid))
                pinned.append(e)
        graph: list[Any] = []
        for nid in graph_node_ids:
            e = by_id.get(str(nid))
            if e is not None and str(nid) not in seen:
                seen.add(str(nid))
                graph.append(e)
        semantic: list[Any] = []
        for e in ranked:
            nid = str(getattr(e, "node_id", "") or "")
            if nid and nid not in seen:
                seen.add(nid)
                semantic.append(e)
                if len(semantic) >= 3:
                    break
        return pinned + graph + semantic

    @staticmethod
    def _grounded_fallback_text(
        position: int,
        sub_q: str,
        evidence: list[Any],
    ) -> str:
        lines = [f"[[INTENT:{position}]]", f"{sub_q}", "Căn cứ đã truy xuất:"]
        for e in evidence:
            if isinstance(e, dict):
                citation = str(e.get("citation", "") or "").strip()
                text = str(e.get("text", "") or "").strip()
            else:
                citation = str(getattr(e, "citation", "") or "").strip()
                text = str(getattr(e, "text", "") or "").strip()
            if citation:
                lines.append(f"- {citation}")
            if text:
                lines.append(text[:900])
        lines.append("Kết luận pháp lý chưa được xác minh; cần đối chiếu nguồn chính thức.")
        return "\n".join(lines)

    def _synthesize_per_intent(
        self,
        question: str,
        u: QueryUnderstanding,
        decision: RouteDecision,
        evidences: list[Any],
        per_intent: list[dict[str, Any]],
    ) -> LegalAnswer:
        """F5b: mỗi ý con rerank RIÊNG bằng câu con của nó, tổng hợp thống nhất."""
        from retrieval.AnchorVerifier import ROUTE_ANCHOR_UNRESOLVED

        per_intent_result: list[tuple[str, list[Any], float, bool, bool]] = []
        merged: list[Any] = []
        merged_ids: set[str] = set()
        context_by_intent: dict[str, tuple[str, list[dict[str, Any]]]] = {}
        verdict_by_intent: dict[str, str] = {}
        pin_ids_by_intent: dict[str, list[str]] = {}
        tracer = getattr(self, "tracer", None)

        for it in per_intent:
            sub_q = str(it.get("sub_query") or question).strip() or question
            if it.get("is_out_of_domain") is True or it.get("pending") == "ood_gate":
                verdict_by_intent[sub_q] = "OOD"
                per_intent_result.append((sub_q, [], 0.0, True, False))
                if tracer is not None:
                    intent_id = str(it.get("intent_id") or sub_q)
                    tracer.set_intent(intent_id)
                    tracer.emit(
                        "intent_verdict", OK,
                        reason="planner marked this intent out of domain",
                        data={"intent_id": intent_id,
                              "intent_index": int(it.get("intent_index", 0)),
                              "intent_verdict": "OOD"},
                    )
                    tracer.set_intent(None)
                continue
            ids = {str(x) for x in (it.get("node_ids") or [])}
            pool = [
                e for e in evidences
                if (getattr(e, "node_id", None) or "") in ids
            ]
            sub_u = understand(sub_q)
            intent_anchors = list(anchor_node_ids(sub_u))
            i_five, i_pins = self._five_route_for_intent(sub_q)
            intent_unresolved = i_five == ROUTE_ANCHOR_UNRESOLVED
            pin_ids: list[str] = []
            if not intent_unresolved:
                pin_ids = list(intent_anchors)
                for p in i_pins:
                    if p not in pin_ids:
                        pin_ids.append(p)
            pin_ids_by_intent[str(it.get("intent_id") or sub_q)] = list(pin_ids)
            ranked, best = self._rerank_intent(sub_q, pool, pin_ids)
            intent_ood = (
                not intent_anchors
                and best > 0.0
                and best < OOD_REJECT_THRESHOLD
            )
            verdict = self._intent_verdict(it, intent_anchors, intent_ood)
            verdict_by_intent[sub_q] = verdict
            # OOD verdict phải được xác định trước Graphiti: relation keyword
            # không được bypass planner/semantic gate hoặc biến OOD thành in-domain.
            if verdict != "OOD" and ranked and self._needs_relation(ranked, sub_u):
                context_by_intent[sub_q] = self.graphiti_block(sub_q)
            else:
                context_by_intent[sub_q] = ("", [])
            if tracer is not None:
                intent_id = str(it.get("intent_id") or "")
                tracer.set_intent(intent_id or sub_q)
                tracer.emit(
                    "rerank_per_intent",
                    OK if pool else EMPTY,
                    reason=(
                        "rerank riêng intent"
                        + (" (provenance rỗng -> dùng cả pool)" if not ids else "")
                    ),
                    data={
                        "intent_id": intent_id,
                        "intent_index": int(it.get("intent_index", 0)),
                        "pool": len(pool),
                        "ranked": len(ranked),
                        "best": round(best, 4),
                        "ood": intent_ood,
                        "five_route": i_five,
                        "unresolved": intent_unresolved,
                        "verdict": verdict,
                        "execution": str(it.get("execution") or ""),
                        "status": str(it.get("status") or ""),
                        "signals": {
                            "rerank_best_score": round(best, 4),
                            "ood_decision": intent_ood,
                            "coverage_state": str(it.get("status") or ""),
                            "retrieval_state": str(it.get("execution") or ""),
                            "clarify_state": bool(
                                getattr(self, "last_gap_meta", {}).get("clarify")
                            ),
                            "evidence_count": len(ranked),
                        },
                    },
                )
            for e in ranked:
                nid = getattr(e, "node_id", None) or ""
                if nid in merged_ids:
                    continue
                merged_ids.add(nid)
                merged.append(e)
            per_intent_result.append(
                (sub_q, ranked, best, intent_ood, intent_unresolved)
            )
        if tracer is not None:
            tracer.set_intent(None)

        if not merged:
            verdicts = [
                ("OOD" if it.get("is_out_of_domain") is True
                 or it.get("pending") == "ood_gate"
                 else self._intent_verdict(it, [], False))
                for it in per_intent
            ]
            if any(v == "FAILED" for v in verdicts):
                return LegalAnswer(
                    answer="Không thể hoàn tất truy xuất cho một hoặc nhiều ý do lỗi kỹ thuật. Chưa có kết luận cho các ý đó.",
                    route=decision.route,
                    metadata={"intent_verdicts": verdicts,
                          "intent_verdicts_by_id": {
                              str(item.get("intent_id") or f"intent-{index + 1}"): verdicts[index]
                              for index, item in enumerate(per_intent)
                          },
                          "per_intent_answers": {},
                              "retrieval_status": "ERROR",
                              "five_route": decision.five_route},
                )
            if any(v == "INSUFFICIENT" for v in verdicts):
                return LegalAnswer(
                    answer=NO_EVIDENCE_MESSAGE,
                    route=decision.route,
                    primary_evidence=[],
                    legal_context=[],
                    follow_up=(
                        "Chưa đủ căn cứ cho một hoặc nhiều ý con. "
                        "Hãy bổ sung văn bản, điều khoản hoặc dữ kiện cần tra."
                    ),
                    metadata={"abstain": True, "retrieval_status": "INSUFFICIENT",
                              "intent_verdicts": verdicts,
                              "intent_verdicts_by_id": {
                                  str(item.get("intent_id") or f"intent-{index + 1}"): verdicts[index]
                                  for index, item in enumerate(per_intent)
                              },
                              "per_intent_answers": {},
                              "five_route": decision.five_route},
                )
            if tracer is not None:
                tracer.emit(
                    "ood_gate", FAILED,
                    reason="mọi intent đều OOD / pool rỗng -> không bịa",
                    data={},
                )
            answer = self._ood_answer(
                u, decision, 0.0, original_question=question
            )
            answer.metadata.update({
                "intent_verdicts": verdicts,
                "intent_verdicts_by_id": {
                    str(item.get("intent_id") or f"intent-{index + 1}"): verdicts[index]
                    for index, item in enumerate(per_intent)
                },
                "per_intent_answers": {},
            })
            return answer

        version_resolution: dict[str, Any] = {"by_intent": {}}
        for idx, (sub_q, ranked, _best, _ood, _unres) in enumerate(per_intent_result):
            sub_u = understand(sub_q)
            intent_item = per_intent[idx] if idx < len(per_intent) else {}
            temporal_constraint = (
                intent_item.get("temporal_constraint")
                or parse_temporal_constraint(sub_q)
            )
            local_status = self._status_block(
                [getattr(e, "node_id", None) for e in ranked], sub_u
            )
            local_version = None
            if temporal_constraint or sub_u.intent == "hieu_luc":
                local_status, local_version = self._resolve_versions(
                    ranked, sub_u, as_of_date=getattr(self, "_query_time", None),
                    temporal_constraint=temporal_constraint,
                )
                version_resolution["by_intent"][str(idx)] = {
                    "sub_query": sub_q, **local_version,
                }
                intent_id = str(intent_item.get("intent_id") or f"intent-{idx + 1}")
                if tracer is not None:
                    tracer.set_intent(intent_id)
                    tracer.emit(
                        "legal_version",
                        OK if local_version.get("items") else EMPTY,
                        reason=str(local_version.get("status") or "version result recorded"),
                        data={"actual_version": {
                            "as_of_date": local_version.get("as_of_date"),
                            "status": local_version.get("status"),
                            "items": local_version.get("items", []),
                            "verified": bool(local_version.get("verified")),
                        }, "intent_id": intent_id, "intent_index": idx},
                    )
                    tracer.set_intent(None)
            prior_context, prior_facts = context_by_intent.get(sub_q, ("", []))
            if local_status:
                prior_context = (prior_context + "\n[Legal status for this intent]\n" + local_status).strip()
            if local_version and not local_version.get("verified"):
                prior_context = (prior_context + f"\n[Ý {idx + 1}: TRẠNG THÁI CHƯA ĐƯỢC XÁC MINH BẰNG NGUỒN PHÁP LÝ CHÍNH THỨC; KHÔNG KẾT LUẬN]").strip()
            context_by_intent[sub_q] = (prior_context, prior_facts)

        prov: dict[str, list[int]] = {}
        for idx, (_sq, ranked, _b, _o, _u) in enumerate(per_intent_result):
            for e in ranked:
                nid = getattr(e, "node_id", None) or ""
                if nid:
                    prov.setdefault(nid, []).append(idx)

        primary_evidence = self._tag_evidence_group(
            merged, "primary", "processed_kb"
        )
        for item in primary_evidence:
            nid = str(item.get("node_id") or "")
            item.setdefault("metadata", {})["intent_indices"] = prov.get(nid, [])

        raw_context_items: list[dict[str, Any]] = []
        for idx, (_sub_q, (_context_text, facts)) in enumerate(context_by_intent.items()):
            for fact in self._tag_evidence_group(
                facts, "legal_context", "graphiti"
            ):
                fact["metadata"] = {
                    **(fact.get("metadata") or {}), "intent_index": idx,
                }
                raw_context_items.append(fact)

        legal_context = self._filter_relevant_graphiti_facts(
            raw_context_items, primary_evidence, u
        )
        all_evidence: list[dict[str, Any]] = []
        for e in merged:
            d = e.to_dict()
            d["metadata"] = {
                **(d.get("metadata") or {}),
                "intent_indices": prov.get(getattr(e, "node_id", None) or "", []),
            }
            all_evidence.append(d)
        all_evidence.extend(legal_context)

        status_block = ""
        intent_sections_map: dict[int, str] = {}
        budget_by_intent: dict[int, list[Any]] = {}
        llm_jobs: list[tuple[int, str, list[Any], str]] = []

        for position, (sub_q, ranked, _best, intent_ood, intent_unresolved) in enumerate(
            per_intent_result, start=1
        ):
            verdict = verdict_by_intent.get(sub_q, "")
            has_local_evidence = bool(ranked)
            if intent_ood or intent_unresolved or (
                not has_local_evidence
                and verdict in {VERDICT_INSUFFICIENT, VERDICT_FAILED}
            ):
                if intent_ood:
                    section = (
                        f"[[INTENT:{position}]]\n"
                        f"Nội dung này ({sub_q}) nằm ngoài phạm vi hỗ trợ tra cứu pháp luật "
                        "doanh nghiệp và thuế của hệ thống."
                    )
                elif intent_unresolved:
                    section = (
                        f"[[INTENT:{position}]]\nKhông tìm thấy provision đã nêu trong dữ liệu. "
                        "Vui lòng nêu rõ văn bản, điều, khoản hoặc điểm cần tra."
                    )
                else:
                    section = (
                        f"[[INTENT:{position}]]\n{NO_EVIDENCE_MESSAGE}"
                        if verdict == VERDICT_INSUFFICIENT
                        else f"[[INTENT:{position}]]\nKhông thể truy xuất ý này do lỗi kỹ thuật."
                    )
                intent_sections_map[position] = section
                continue

            intent_index = position - 1
            intent_record = per_intent[intent_index] if intent_index < len(per_intent) else {}
            pin_ids = list(pin_ids_by_intent.get(str(intent_record.get("intent_id") or ""), []))
            graph_node_ids = list(intent_record.get("graph_node_ids") or [])
            budget = self._synthesis_budget(
                ranked, pin_ids, graph_node_ids, evidences
            )
            budget_by_intent[position] = list(budget)
            intent_context = context_by_intent.get(sub_q, ("", []))[0]
            block = (
                f"[[INTENT:{position}]]\n=== Ý CON ===\n{sub_q}\n\n"
                f"=== CĂN CỨ RIÊNG CỦA Ý ===\n"
                f"{format_evidence_block(budget) if budget else '(không có căn cứ)'}"
            )
            if intent_context:
                block += (
                    "\n\n=== NGỮ CẢNH QUAN HỆ / HIỆU LỰC ===\n"
                    + intent_context
                    + "\nChỉ dùng làm context; không thay thế primary evidence."
                )
            prompt = build_legal_prompt_text(
                sub_q, block, "", ""
            )
            llm_jobs.append((position, sub_q, budget, prompt))

        def _synth_one(job: tuple[int, str, list[Any], str]) -> tuple[int, str]:
            pos, sq, bdg, prm = job
            try:
                _sp = getattr(self.llm, "set_purpose", None)
                if _sp:
                    _sp("synthesis_per_intent")
                ans = str(self.llm.complete(prm) or "").strip()
                if not ans:
                    raise RuntimeError("empty synthesis output")
            except Exception:
                try:
                    compact_block = (
                        f"[[INTENT:{pos}]]\n=== Ý CON ===\n{sq}\n\n"
                        f"=== CĂN CỨ RIÊNG CỦA Ý ===\n"
                        f"{format_evidence_block(bdg[:3]) if bdg else '(không có căn cứ)'}"
                    )
                    _sp = getattr(self.llm, "set_purpose", None)
                    if _sp:
                        _sp("synthesis_per_intent")
                    ans = str(self.llm.complete(build_legal_prompt_text(sq, compact_block, "", "")) or "").strip()
                    if not ans:
                        raise RuntimeError("empty retry synthesis output")
                except Exception:
                    ans = self._grounded_fallback_text(pos, sq, bdg)
            generic_answer = re.search(
                r"(?i)chưa thể xác nhận riêng ý này|không thể xác nhận riêng ý này|"
                r"citation không khớp evidence",
                ans,
            )
            if generic_answer and bdg:
                ans = self._grounded_fallback_text(pos, sq, bdg)
            if not ans.lstrip().startswith(f"[[INTENT:{pos}]]"):
                ans = f"[[INTENT:{pos}]]\n{ans}"
            return pos, ans

        if len(llm_jobs) >= 2:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(4, len(llm_jobs))) as pool:
                for pos, ans in pool.map(_synth_one, llm_jobs):
                    intent_sections_map[pos] = ans
        else:
            for job in llm_jobs:
                pos, ans = _synth_one(job)
                intent_sections_map[pos] = ans

        intent_sections = [
            intent_sections_map[pos]
            for pos in range(1, len(per_intent_result) + 1)
            if pos in intent_sections_map
        ]

        text = "\n\n".join(intent_sections)

        marker = re.compile(r"(?m)^\s*\[\[INTENT:(\d+)\]\]\s*$")
        marker_matches = list(marker.finditer(text or ""))
        sections: dict[int, str] = {}
        if marker_matches:
            for idx, found in enumerate(marker_matches):
                end = marker_matches[idx + 1].start() if idx + 1 < len(marker_matches) else len(text)
                sections[int(found.group(1))] = text[found.end():end].strip()
        else:
            numbered = list(re.finditer(r"(?im)^\s*\u00dd\s*(\d+)[.)]\s*", text or ""))
            for idx, found in enumerate(numbered):
                end = numbered[idx + 1].start() if idx + 1 < len(numbered) else len(text)
                sections[int(found.group(1))] = text[found.start():end].strip()
            if len(sections) != len(per_intent_result):
                paragraphs = [
                    part.strip() for part in re.split(r"\n\s*\n+", text or "")
                    if part.strip()
                ]
                if len(paragraphs) == len(per_intent_result):
                    sections = {}
                    for position, paragraph in enumerate(paragraphs, start=1):
                        paragraph = re.sub(
                            r"(?im)^\s*[\u00dd\u00fd]\s*\d+[.)]\s*", "", paragraph
                        ).strip()
                        sections[position] = f"\u00dd {position}: {paragraph}"

        unsupported_by_intent: dict[str, list[str]] = {}
        validated_sections: list[str] = []
        sections_parsed = bool(sections)
        if sections_parsed:
            for position, (sub_q, ranked, _best, _ood, _unres) in enumerate(per_intent_result, start=1):
                section = sections.get(position)
                if not section:
                    section = f"Ý {position}: Chưa tạo được câu trả lời riêng cho ý này."
                    unsupported_by_intent[str(position)] = ["missing_intent_section"]
                else:
                    intent_budget = budget_by_intent.get(position, ranked)
                    section = self._normalize_per_intent_citations(
                        section, intent_budget
                    )
                    local_primary = self._tag_evidence_group(intent_budget, "primary", "processed_kb")
                    raw_ctx = context_by_intent.get(sub_q)
                    ctx_facts = raw_ctx[1] if isinstance(raw_ctx, tuple) and len(raw_ctx) > 1 else []
                    local_graphiti = self._filter_relevant_graphiti_facts(
                        self._tag_evidence_group(list(ctx_facts or []), "legal_context", "graphiti"),
                        local_primary,
                        understand(sub_q),
                    )
                    local_all = local_primary + local_graphiti
                    unsupported = (
                        self._unsupported_document_citations(section, local_all)
                        + self._unsupported_provision_citations(section, local_primary)
                    )
                    if unsupported:
                        unsupported_by_intent[str(position)] = unsupported
                validated_sections.append(section)
                if position <= len(per_intent):
                    per_intent[position - 1]["answer"] = section
            if len(validated_sections) >= 2:
                formatted_parts: list[str] = []
                for idx, (sec, (sub_q, _, _, _, _)) in enumerate(
                    zip(validated_sections, per_intent_result), start=1
                ):
                    cleaned_sec = re.sub(r"^\s*\[\[INTENT:\d+\]\]\s*", "", sec).strip()
                    if re.match(r"^(?:Ý\s*\d+\s*[:.])", cleaned_sec, re.I):
                        formatted_parts.append(cleaned_sec)
                    else:
                        formatted_parts.append(f"Ý {idx}. {sub_q}\n{cleaned_sec}")
                text = "\n\n".join(formatted_parts)
            else:
                text = "\n\n".join(validated_sections)
        else:
            unsupported = (
                self._unsupported_document_citations(text, all_evidence)
                + self._unsupported_provision_citations(text, primary_evidence)
            )
            if unsupported:
                text = "Chưa thể kiểm tra citation riêng từng intent vì câu trả lời thiếu marker phân tách ý."
                unsupported_by_intent["unparsed"] = unsupported

        unres = [sq for (sq, _r, _b, _o, un) in per_intent_result if un]
        insufficient = [
            sq for sq, verdict in verdict_by_intent.items()
            if verdict == "INSUFFICIENT"
        ]
        failed_intents = [
            sq for sq, verdict in verdict_by_intent.items()
            if verdict == "FAILED"
        ]
        unres_follow = (
            "Một số ý con chưa xác định được điều/khoản/văn bản nêu trong "
            "dữ liệu. Bạn có thể nêu rõ lại số hiệu văn bản hoặc điều/khoản "
            "cho từng ý đó không?"
            if unres
            else ""
        )
        if insufficient:
            insufficient_follow = (
                "Chưa đủ căn cứ cho các ý sau: " + "; ".join(insufficient)
                + ". Vui lòng bổ sung văn bản, điều khoản hoặc dữ kiện cần tra."
            )
            unres_follow = "\n".join(
                x for x in (unres_follow, insufficient_follow) if x
            )
        if failed_intents:
            failed_follow = (
                "Chưa thể xử lý do lỗi kỹ thuật khi truy xuất các ý: "
                + "; ".join(failed_intents) + ". Vui lòng thử lại sau."
            )
            unres_follow = "\n".join(
                x for x in (unres_follow, failed_follow) if x
            )
        return LegalAnswer(
            answer=text,
            evidence=all_evidence,
            primary_evidence=primary_evidence,
            legal_context=legal_context,
            route=decision.route,
            confidence=decision.confidence,
            follow_up=unres_follow,
            status_block=status_block,
            dataset=u.legal_group,
            metadata={
                "five_route": decision.five_route,
                "unresolved_intents": unres,
                "intent_verdicts": verdict_by_intent,
                "intent_verdicts_by_id": {
                    str(item.get("intent_id") or f"intent-{index + 1}"):
                    verdict_by_intent.get(str(item.get("sub_query") or ""), "")
                    for index, item in enumerate(per_intent)
                },
                "per_intent_answers": {
                    str(item.get("intent_id") or f"intent-{index + 1}"):
                    str(item.get("answer") or "")
                    for index, item in enumerate(per_intent)
                },
                "synthesis_validation": {
                    "passed": not unsupported_by_intent,
                    "per_intent_unsupported": unsupported_by_intent,
                },
                "claim_evidence_review": {
                    "status": "automatic_provision_linkage",
                    "claims": self._claim_evidence_review(text, primary_evidence),
                },
                "version_resolution": version_resolution,
            },
        )


__all__ = [
    "DEFAULT_RERANK_TOP_N",
    "DEFAULT_TOP_K",
    "LegalAnswer",
    "LegalRetrievalAgent",
    "MAX_FOLLOW_UP",
]