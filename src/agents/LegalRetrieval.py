"""Canonical Retrieval execution for Planner/Luna intent payloads.

Retrieval is deliberately downstream-only: it consumes Orchestrator decisions,
never parses semantics, verifies anchors, or selects a lane.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
import hashlib
import json
import threading
import os
import contextvars
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any

from .KgAccess import KgAccess
from .tracing import RuntimeStage, current_runtime_trace
from retrieval.vector_store import VectorStore
from retrieval.Reranker import rerank_for_search, ABSTAIN_THRESHOLD

NO_EVIDENCE_MESSAGE = "Chưa tìm thấy đủ căn cứ trong dữ liệu nội bộ."
REQUIRED_PAYLOAD_FIELDS = (
    "intent_id", "original_query", "resolved_query", "domain", "intent_type",
    "subject", "object", "scope", "query_status", "anchor_candidates",
    "safety_verdict", "execution_eligibility", "anchor_verification",
    "lane_decision", "query_time",
)


@dataclass
class LegalAnswer:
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
            "answer": self.answer, "evidence": self.evidence, "route": self.route,
            "confidence": round(self.confidence, 4), "follow_up": self.follow_up,
            "status_block": self.status_block, "dataset": self.dataset,
            "metadata": self.metadata, "primary_evidence": self.primary_evidence,
            "legal_context": self.legal_context,
        }


class LegalRetrievalAgent:
    """Execute canonical per-intent retrieval payloads only."""

    def __init__(self, store: VectorStore | None = None, kg: KgAccess | None = None,
                 llm: Any = None, tracer: Any = None, rerank_fn: Any = None,
                 graphiti: Any = None, use_graphiti: bool = True, **_: Any) -> None:
        self.store = store
        self.kg = kg or KgAccess()
        self.llm = llm
        self.tracer = tracer
        self.rerank_fn = rerank_fn or rerank_for_search
        self.graphiti = graphiti
        self.use_graphiti = use_graphiti
        self._graphiti_lock = threading.Lock()
        self._vector_lock = threading.Lock()
        # Opt-in until the CPU/GPU overlap is benchmarked on the target laptop.
        self.intent_workers = int(os.getenv("LEXASK_INTENT_WORKERS", "1"))
        if not 1 <= self.intent_workers <= 4:
            raise ValueError("LEXASK_INTENT_WORKERS must be between 1 and 4")

    @staticmethod
    def _validate_payload(payload: dict[str, Any]) -> list[str]:
        missing = [key for key in REQUIRED_PAYLOAD_FIELDS if key not in payload]
        if not str(payload.get("intent_id") or "").strip():
            missing.append("intent_id")
        return sorted(set(missing))

    @staticmethod
    def _metadata(item: Any) -> dict[str, Any]:
        if hasattr(item, "to_dict"):
            data = item.to_dict()
        elif isinstance(item, dict):
            data = dict(item)
        else:
            data = {key: getattr(item, key, None) for key in (
                "node_id", "citation", "text", "kind", "node_type", "metadata")}
        data["metadata"] = dict(data.get("metadata") or {})
        return data

    @staticmethod
    def _evidence_id(intent_id: str, evidence_class: str, identity: str) -> str:
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
        return f"{intent_id}:{evidence_class}:{digest}"

    @classmethod
    def _tag_evidence(cls, items: list[Any], payload: dict[str, Any],
                      evidence_class: str, source: str) -> list[dict[str, Any]]:
        tagged = []
        intent_id = str(payload["intent_id"])
        for item in items:
            data = cls._metadata(item)
            meta = data["metadata"]
            node_id = data.get("node_id") or (f"vector:{data['storage_id']}" if data.get("storage_id") else None)
            if not node_id:
                continue
            data.update({
                "node_id": node_id, "intent_id": intent_id, "evidence_class": evidence_class,
                "source": source, "citation": data.get("citation") or meta.get("citation") or node_id,
                "so_hieu": data.get("so_hieu") or meta.get("so_hieu") or meta.get("document_number"),
                "dieu": data.get("dieu") or meta.get("dieu") or meta.get("article_number"),
                "khoan": data.get("khoan") or meta.get("khoan") or meta.get("clause_number"),
                "point": data.get("point") or meta.get("diem") or meta.get("point_number"),
                "effective_date": data.get("effective_date") or meta.get("effective_date"),
                "effective_status": data.get("effective_status") or meta.get("effective_status"),
                "query_time": payload.get("query_time"),
            })
            meta.update({"intent_id": intent_id, "so_hieu": data["so_hieu"], "dieu": data["dieu"],
                         "khoan": data["khoan"], "diem": data["point"]})
            data["evidence_id"] = cls._evidence_id(intent_id, evidence_class, str(node_id))
            data["provenance"] = {"source": source, "origin": source, "node_id": node_id,
                                  "storage_id": data.get("storage_id"), "citation": data["citation"],
                                  "document": data["so_hieu"], "provision": data["dieu"]}
            tagged.append(data)
        return tagged

    @staticmethod
    def _iso_date(value: Any) -> str | None:
        if not value:
            return None
        try:
            return date.fromisoformat(str(value)[:10]).isoformat()
        except ValueError:
            try:
                return datetime.strptime(str(value), "%d/%m/%Y").date().isoformat()
            except ValueError:
                return None

    def _materialize_hit(self, hit: dict[str, Any]) -> dict[str, Any]:
        metadata = dict(hit.get("metadata") or {})
        node_id = self.kg.vector_node_id(metadata)
        if not node_id:
            return dict(hit)
        evidence = self.kg.evidence_for(node_id)
        if evidence is None:
            return dict(hit)
        data = self._metadata(evidence)
        # Keep both the original retrieval identity and canonical provision ID.
        return {**hit, **data, "metadata": {**metadata, **data["metadata"]}}

    def _graphiti_rows(self, document: str, article: str, clause: str = "", point: str = "") -> list[dict[str, Any]]:
        if not self.use_graphiti:
            return []
        import time
        started = time.perf_counter()
        trace = current_runtime_trace()
        status = "error"
        rows = []
        try:
            with self._graphiti_lock:
                if self.graphiti is None:
                    from .GraphitiBridge import GraphitiBridge
                    self.graphiti = GraphitiBridge(use_llm=False)
                rows = self.graphiti.search_exact([document], [article] if article else [], num_results=None, strict=True, clause=clause, point=point)
            status = "ok"
            return rows
        finally:
            if trace is not None:
                trace.debug_event("graphiti_search", status=status, result_count=len(rows),
                            document=document, article=article, clause=clause, point=point, rows=rows,
                            duration_ms=int((time.perf_counter() - started) * 1000))

    @staticmethod
    def _graphiti_relation(row: dict[str, Any]) -> dict[str, Any]:
        source, target = row.get("source_node") or {}, row.get("target_node") or {}
        attrs = row.get("attributes") or {}
        def get(key):
            return row[key] if row.get(key) is not None else attrs.get(key)
        return {"from_id": source.get("kg_id"), "to_id": target.get("kg_id"),
                "from_document": source.get("so_hieu"), "to_document": target.get("so_hieu"),
                "relation_type": row.get("name"), "graphiti_valid_at": row.get("valid_at"),
                "graphiti_edge_uuid": row.get("uuid"), "fact": row.get("fact"),
                "effective_date": get("relation_effective_date"),
                **{k: get(k) for k in ("relation_id", "clauses", "source_reference",
                                      "detail_level", "detail_source_clause", "detail_operation_id", "effective_date_source")}}

    @classmethod
    def _same_canonical_relation(cls, canonical: dict, mirror: dict) -> bool:
        if any(str(canonical.get(k) or "") != str(mirror.get(k) or "")
               for k in ("from_id", "to_id", "relation_type")):
            return False
        if not canonical.get("from_id") or not canonical.get("to_id"):
            return False
        # Match only exact endpoints and compatible metadata. A stale parent
        # endpoint must be repaired in storage rather than silently collapsed.
        if cls._iso_date(canonical.get("effective_date")) != cls._iso_date(mirror.get("effective_date")):
            return False
        for key in ("relation_id", "clauses", "source_reference", "detail_level",
                    "detail_source_clause", "detail_operation_id", "effective_date_source"):
            a, b = canonical.get(key), mirror.get(key)
            if a not in (None, "") and b not in (None, "") and str(a) != str(b):
                return False
        return True

    def _related(self, primary: list[dict[str, Any]], payload: dict[str, Any], warnings: list[str],
                 *, read_relations=None, read_graphiti=None) -> list[dict[str, Any]]:
        read_relations = read_relations or self.kg.related_provisions
        read_graphiti = read_graphiti or self._graphiti_rows
        related: dict[str, dict[str, Any]] = {}
        graphiti_cache: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
        for item in primary:
            nid = str(item["node_id"])
            document, article = str(item.get("so_hieu") or ""), str(item.get("dieu") or "")
            if nid.startswith("vector:") or not document:
                continue
            try:
                rows = read_relations(nid)
                item["relation_lookup_status"] = "completed"
            except Exception as exc:
                rows = []
                item["relation_lookup_status"] = "unavailable"
                warnings.append(f"neo4j_relation_lookup:{type(exc).__name__}")
            try:
                primary_node = self.kg.node(nid)
                registry = self.kg.doc_meta(document)
                effective = (getattr(primary_node, "provision_effective_date", "") or registry.get("effective_date") or item.get("effective_date"))
                item["effective_date"] = effective
                item["metadata"]["effective_date"] = effective
            except Exception as exc:
                warnings.append(f"provision_metadata:{type(exc).__name__}")
            def matches(anchor_id: str) -> bool:
                if anchor_id == nid:
                    return True
                try:
                    other = self.kg.node(anchor_id) if anchor_id else None
                except Exception:
                    return False
                if not article and anchor_id == f"DOC_{document}":
                    return True
                return bool(other and other.so_hieu == document and (not article or str(other.dieu) == article)
                            and (not item.get("khoan") or not other.khoan or str(other.khoan) == str(item["khoan"]))
                            and (not item.get("point") or not other.diem or str(other.diem) == str(item["point"])))
            candidates = [(dict(row), "Neo4j") for row in rows if isinstance(row, dict)]
            if self.use_graphiti:
                key = (document, article, str(item.get("khoan") or ""), str(item.get("point") or ""))
                if key not in graphiti_cache:
                    try:
                        graphiti_cache[key] = read_graphiti(*key)
                    except Exception as exc:
                        graphiti_cache[key] = []
                        warnings.append(f"graphiti_relation_lookup:{type(exc).__name__}")
                for row in graphiti_cache[key]:
                    mirror = self._graphiti_relation(row)
                    matched = [r for r, origin in candidates if origin == "Neo4j"
                               and self._same_canonical_relation(r, mirror)]
                    if len(matched) == 1:
                        canonical = matched[0]
                        mirrors = canonical.setdefault("graphiti_mirrors", [])
                        if mirror not in mirrors:
                            mirrors.append(mirror)
                        continue
                    # Unmatched Graphiti is still visible as context, not legal
                    # proof. Keep the reported date for diagnostics only.
                    mirror["graphiti_reported_effective_date"] = mirror["effective_date"]
                    mirror["effective_date"] = None
                    mirror["canonical_status"] = "unverified"
                    warnings.append("graphiti_relation_not_canonical")
                    candidates.append((mirror, "Graphiti"))
            trace = current_runtime_trace()
            if trace is not None:
                trace.debug_event("kg_relation_candidates", intent_id=payload["intent_id"], node_id=nid, rows=candidates)
            primary_relations = []
            for relation, origin in candidates:
                rel_type = str(relation.get("relation_type") or "").upper()
                from_id, to_id = str(relation.get("from_id") or ""), str(relation.get("to_id") or "")
                if rel_type not in {"AMENDS", "REPEALS", "GUIDES", "REPLACES"} or not from_id or not to_id:
                    continue
                if matches(to_id):
                    counterpart = from_id
                    direction = "incoming"
                elif matches(from_id):
                    counterpart = to_id
                    direction = "outgoing"
                else:
                    continue
                edge_identity = json.dumps([origin, rel_type, from_id, to_id, counterpart,
                    *(relation.get(k) for k in ("relation_id", "effective_date", "clauses", "source_reference",
                       "detail_level", "detail_source_clause", "detail_operation_id", "graphiti_edge_uuid"))],
                    ensure_ascii=False, default=str)
                evidence_key = self._evidence_id(str(payload["intent_id"]), "related", edge_identity)
                relation.update({"relation_type": rel_type, "direction": direction, "source": origin,
                                 "affected_provision": to_id})
                primary_relations.append(relation)
                if evidence_key in related:
                    record = related[evidence_key]
                    if nid not in record["primary_node_ids"]:
                        record["primary_node_ids"].append(nid)
                    if relation.get("graphiti_mirrors"):
                        sources = record["provenance"]["relation_sources"]
                        if "Graphiti" not in sources:
                            sources.append("Graphiti")
                        mirrors = record["relation"].setdefault("graphiti_mirrors", [])
                        for mirror in relation["graphiti_mirrors"]:
                            if mirror not in mirrors:
                                mirrors.append(mirror)
                    continue
                try:
                    evidence = self.kg.evidence_for(counterpart)
                except Exception as exc:
                    evidence = None
                    warnings.append(f"related_materialization:{type(exc).__name__}")
                raw = self._metadata(evidence) if evidence is not None else {"node_id": counterpart, "citation": counterpart, "text": "", "metadata": {}}
                record = self._tag_evidence([raw], payload, "legal_context", origin)[0]
                record.update({"evidence_id": evidence_key, "relation_type": rel_type, "relation": relation,
                               "primary_node_ids": [nid], "affected_provision": to_id,
                               "related_document": record.get("so_hieu") or (relation.get("from_document") if direction == "incoming" else relation.get("to_document")),
                               "relation_effective_date": relation.get("effective_date"), "related_text_available": bool(record.get("text")) and record.get("metadata", {}).get("has_provision_text") is not False})
                record["metadata"]["relations"] = [relation]
                record["provenance"].update({"relation_sources": [origin, "Graphiti"] if relation.get("graphiti_mirrors") else [origin],
                                             "from_id": from_id, "to_id": to_id})
                related[evidence_key] = record
            item["metadata"]["relations"] = primary_relations
        return list(related.values())

    def _retrieve_one(self, payload: dict[str, Any], *, read_relations=None, read_graphiti=None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str, list[str], str]:
        lane = payload["lane_decision"]["route"]
        verification = payload["anchor_verification"] or {}
        node_ids = list(verification.get("node_ids") or [])
        warnings: list[str] = []
        pinned = list(payload.get("primary_evidence") or [])
        if not pinned and node_ids:
            pinned = self.kg.evidence_for_many(node_ids)
        primary = self._tag_evidence(pinned, payload, "primary", "KG")
        quality = "exact_anchor" if lane == "fast_track" and primary else "unverified"
        if lane == "retrieval":
            if self.store is None:
                raise RuntimeError("vector_store_unavailable")
            query = str(payload.get("retrieval_query") or payload.get("resolved_query") or payload.get("original_query") or "")
            with RuntimeStage("vector_search", intent_id=payload.get("intent_id")):
                with self._vector_lock:
                    hits = self.store.search(query, top_k=20, rerank_top_n=0) or []
            candidates = [dict(hit) for hit in hits if isinstance(hit, dict) and hit.get("storage_id") and str(hit.get("text") or "").strip()]
            trace = current_runtime_trace()
            if trace is not None:
                trace.debug_event("vector_candidates", intent_id=payload["intent_id"], query=query, top_k=20, candidates=candidates)
            if candidates:
                try:
                    with RuntimeStage("primary_rerank", intent_id=payload.get("intent_id")):
                        ranked = self.rerank_fn(query, candidates)
                    if not ranked or len(ranked) != len(candidates) or {r.get("storage_id") for r in ranked} != {r.get("storage_id") for r in candidates}:
                        raise ValueError("invalid_reranker_output")
                    quality = "ranked" if ranked[0].get("score", 0) >= ABSTAIN_THRESHOLD else "low_relevance"
                    if trace is not None:
                        trace.debug_event("ranked_candidates", intent_id=payload["intent_id"], candidates=ranked)
                except Exception as exc:
                    ranked = candidates
                    quality = "unverified"
                    warnings.append(f"reranker:{type(exc).__name__}")
                # Materialize only after rerank. Preserve rank and search provenance.
                seen = {row["node_id"] for row in primary}
                count = 0
                for hit in ranked:
                    try:
                        with RuntimeStage("materialize_hit", intent_id=payload.get("intent_id")):
                            data = self._materialize_hit(hit)
                    except Exception as exc:
                        data = hit
                        warnings.append(f"vector_materialization:{type(exc).__name__}")
                    tagged = self._tag_evidence([data], payload, "primary", "vector")
                    if tagged and tagged[0]["node_id"] not in seen:
                        row = tagged[0]
                        seen.add(row["node_id"])
                        primary.append(row)
                        count += 1
                    if count >= 5:
                        break
        elif lane != "fast_track":
            raise ValueError(f"unsupported_canonical_lane:{lane}")
        primary = [row for row in primary if str(row.get("text") or "").strip() and row.get("metadata", {}).get("has_provision_text") is not False]
        # The Related Evidence branch never participates in primary reranking.
        try:
            with RuntimeStage("related_expansion", intent_id=payload.get("intent_id")):
                related = self._related(primary, payload, warnings, read_relations=read_relations, read_graphiti=read_graphiti)
        except Exception as exc:
            # Primary text remains available, but missing relation validation is explicit.
            warnings.append(f"relation_expansion:{type(exc).__name__}")
            related = []
        return primary, related, lane, list(dict.fromkeys(warnings)), quality

    def answer(self, question: str = "", *, canonical_payloads: list[dict[str, Any]] | None = None,
               **_: Any) -> LegalAnswer:
        """Execute only canonical payloads supplied by Orchestrator."""
        payloads = [dict(item) for item in (canonical_payloads or []) if isinstance(item, dict)]
        if not payloads:
            return LegalAnswer(NO_EVIDENCE_MESSAGE, route="error",
                               metadata={"execution": "ERROR", "reason": "canonical_payload_required"})
        all_evidence: list[dict[str, Any]] = []
        all_related: list[dict[str, Any]] = []
        per_intent: list[dict[str, Any]] = []
        routes: set[str] = set()
        # Cached values are raw read-only lookup results, not evidence or legal
        # decisions. Lifetime = this request; no cross-turn stale legal data.
        read_relations = lru_cache(maxsize=None)(self.kg.related_provisions)
        read_graphiti = lru_cache(maxsize=None)(self._graphiti_rows)
        def execute_one(payload):
            missing = self._validate_payload(payload)
            intent_id = str(payload.get("intent_id") or "")
            context = {
                "intent_id": intent_id,
                "query": str(payload.get("resolved_query") or payload.get("original_query") or ""),
                "original_query": payload.get("original_query") or "",
                "resolved_query": payload.get("resolved_query") or "",
                "sub_query": payload.get("sub_query") or payload.get("resolved_query") or payload.get("original_query") or "",
            }
            if missing:
                return {**context, "status": "ERROR", "missing": missing, "evidence": [], "evidence_count": 0, "node_ids": []}
            if payload.get("execution_eligibility") is not True:
                return {**context, "status": "SKIPPED", "route": "", "evidence": [], "evidence_count": 0, "node_ids": []}
            try:
                evidence, related, route, warnings, quality = self._retrieve_one(payload, read_relations=read_relations, read_graphiti=read_graphiti)
                return {**context, "status": "SUCCESS" if evidence else "EMPTY",
                        "route": route, "primary_evidence": evidence, "legal_context": related,
                        "evidence": evidence + related, "evidence_count": len(evidence),
                        "retrieval_quality": quality, "warnings": warnings,
                        "node_ids": [str(item["node_id"]) for item in evidence]}
            except Exception as exc:
                return {**context, "status": "ERROR", "route": payload.get("lane_decision", {}).get("route", ""),
                        "error": type(exc).__name__, "evidence": [], "evidence_count": 0, "node_ids": []}

        # Preserve Planner order regardless of completion order. GPU inference is
        # serialized by Reranker; vector reads are serialized per agent.
        if self.intent_workers > 1 and len(payloads) > 1:
            with ThreadPoolExecutor(max_workers=min(self.intent_workers, len(payloads))) as pool:
                futures = [pool.submit(contextvars.copy_context().run, execute_one, p) for p in payloads]
                per_intent = [f.result() for f in futures]
        else:
            per_intent = [execute_one(p) for p in payloads]
        for item in per_intent:
            if item.get("route") and item["status"] in {"SUCCESS", "EMPTY"}:
                routes.add(item["route"])
            all_evidence.extend(item.get("primary_evidence") or [])
            all_related.extend(item.get("legal_context") or [])
        trace = current_runtime_trace()
        if trace is not None:
            trace.event("request_kg_cache", neo4j_hits=read_relations.cache_info().hits,
                        neo4j_misses=read_relations.cache_info().misses,
                        graphiti_hits=read_graphiti.cache_info().hits,
                        graphiti_misses=read_graphiti.cache_info().misses,
                        intent_workers=min(self.intent_workers, len(payloads)))
        primary = all_evidence
        route = next(iter(routes), "retrieval") if len(routes) <= 1 else "retrieval"
        status = "SUCCESS" if primary else ("ERROR" if any(x["status"] == "ERROR" for x in per_intent) else "EMPTY")
        retrieval_status = "RETRIEVAL_FOUND" if primary else ("RETRIEVAL_ERROR" if status == "ERROR" else "RETRIEVAL_EMPTY")
        # No generated legal answer at this layer. Synthesis owns that task.
        return LegalAnswer("", evidence=primary + all_related, route=route,
                           primary_evidence=primary, legal_context=all_related,
                           metadata={"execution": status, "retrieval_status": retrieval_status,
                                     "per_intent": per_intent, "evidence_count": len(primary),
                                     "related_evidence_count": len(all_related),
                                     "query_time": payloads[0].get("query_time")})


__all__ = ["LegalAnswer", "LegalRetrievalAgent"]
