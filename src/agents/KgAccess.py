"""KgAccess — lớp truy cập KG dùng chung cho các Agent (P7).

Cung cấp:
  - `lookup(node_ids)` -> node + cây con 1 tầng (để materialize evidence)
  - `neighbors(node_id)` -> quan hệ sửa/bãi/hướng dẫn + anh-em
  - `provision_status()` -> tình trạng hiệu lực tại thời điểm

Nguồn dữ liệu:
  - Cây 4 tầng (Article/Clause/Point/Annex): đọc từ `data/processed/`
    qua `graph.kg.build.assemble()` (cache 1 lần trong process).
  - Quan hệ + thời gian: Neo4j qua `Neo4jClient` (schema 4-tầng P5).

Không ghi gì vào DB — chỉ đọc.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from graph.kg.build import assemble
from graph.kg.loader import KgNode, load_registry
from graph.kg.materialize import Evidence, materialize


class KgAccess:
    """Truy cập KG (cây trong bộ nhớ + quan hệ/time trên Neo4j)."""

    def __init__(self, use_neo4j: bool = True) -> None:
        self._lock = threading.Lock()
        self._graph: Any = None
        self._children: dict[str, list[KgNode]] | None = None
        self._registry: dict[str, dict] | None = None
        self._document_index: dict[str, str] | None = None
        self._client: Any = None
        self._client_failed = False
        self._client_lock = threading.Lock()
        self._use_neo4j = use_neo4j

    # -- Cây 4 tầng (bộ nhớ) ---------------------------------------------

    def _ensure_graph(self) -> None:
        if self._graph is not None:
            return
        with self._lock:
            if self._graph is not None:
                return
            g = assemble()
            children: dict[str, list[KgNode]] = {}
            for n in g.nodes.values():
                if n.parent_id:
                    children.setdefault(n.parent_id, []).append(n)
            for kids in children.values():
                kids.sort(key=lambda x: (x.khoan, x.diem_index))
            self._children = children
            self._registry = load_registry()
            self._graph = g  # Publish only after the full snapshot is ready.

    def node(self, node_id: str) -> KgNode | None:
        self._ensure_graph()
        return self._graph.nodes.get(node_id)

    def children(self, node_id: str) -> list[KgNode]:
        self._ensure_graph()
        return list((self._children or {}).get(node_id, []))

    def doc_meta(self, so_hieu: str) -> dict[str, Any]:
        self._ensure_graph()
        return dict((self._registry or {}).get(so_hieu, {}))

    def registry(self) -> dict[str, dict[str, Any]]:
        """Toàn bộ DocumentRegistry {so_hieu: row} (PC-1 verify-by-level).

        Nguồn: `load_registry()` (DocumentRegistry.csv — T1 cấu trúc,
        đã verify). Trả {} nếu chưa load (không bịa)."""
        self._ensure_graph()
        return dict(self._registry or {})

    def all_nodes(self) -> dict[str, KgNode]:
        self._ensure_graph()
        return dict(self._graph.nodes)

    def resolve_anchor(self, candidates: dict[str, Any]) -> dict[str, Any]:
        """Resolve Planner anchor candidates against KG nodes, not Registry.

        Returns verified node ids and the primary evidence used for lane
        selection. Registry metadata remains enrichment only.
        """
        candidates = candidates if isinstance(candidates, dict) else {}
        raw_docs = candidates.get("documents") or []
        documents = [str(item.get("number") or "").strip() for item in raw_docs if isinstance(item, dict)]
        provisions = [item for item in candidates.get("provisions", []) if isinstance(item, dict)]
        def failure(reason, unresolved=None):
            return {"verified": False, "node_ids": [], "primary_evidence": [], "reason": reason,
                    "unresolved_provisions": unresolved or []}
        if not documents or not all(documents) or any(not p.get("article") or (p.get("point") and not p.get("clause")) for p in provisions):
            return failure("anchor_missing_or_incomplete")
        from graph.kg.loader import _vb_key
        self._ensure_graph()
        # Exact canonical identity, with case-only normalization of the supplied number.
        if self._document_index is None:
            self._document_index = {str(number).casefold(): str(number) for number in self._graph.docs}
        doc_index = self._document_index
        canonical = {d.casefold(): doc_index.get(d.casefold()) for d in documents}
        if not all(canonical.values()):
            return failure("document_not_found")
        # Number and title are independent identity facts.
        from .LegalIdentity import document_title_matches, is_number_only
        for raw in raw_docs:
            if not isinstance(raw, dict) or not str(raw.get("name") or "").strip():
                continue
            number = canonical.get(str(raw.get("number") or "").casefold())
            doc = self._graph.docs.get(number)
            name = str(raw["name"]).strip()
            if is_number_only(name, number):
                continue
            title = str(getattr(doc, "document_title", "") or "")
            if not title:
                if not raw.get("number_explicit"):
                    return failure("document_name_unverified")
                continue
            if not document_title_matches(name, title, number, getattr(doc, "document_type", "")):
                return failure("document_name_mismatch")
        if len(canonical) > 1 and any(not p.get("document_number") for p in provisions):
            return failure("ambiguous_document_provision_binding")
        node_ids = []
        unresolved = []
        for provision in provisions:
            document = canonical.get(str(provision.get("document_number") or documents[0]).casefold())
            article = str(provision["article"]).strip()
            clause = str(provision.get("clause") or "").strip()
            point = str(provision.get("point") or "").strip().lower()
            if not document:
                unresolved.append(provision); continue
            nid = f"{_vb_key(document)}_D{article}" + (f"_K{clause}" if clause else "") + (f"_P{point}" if point else "")
            node = self.node(nid)
            expected_kind = "point" if point else "clause" if clause else "article"
            if node is None or node.so_hieu != document or node.kind != expected_kind or str(node.dieu) != article or str(node.khoan or "") != clause or str(node.diem or "").lower() != point:
                unresolved.append(provision)
            else:
                node_ids.append(nid)
        if not provisions:
            node_ids = [f"DOC_{d}" for d in canonical.values()]
        node_ids = list(dict.fromkeys(node_ids))
        evidence = self.evidence_for_many(node_ids)
        if unresolved or not node_ids or len(evidence) != len(node_ids):
            return failure("anchor_node_not_found_or_incomplete", unresolved)
        return {"verified": True, "node_ids": node_ids, "primary_evidence": evidence,
                "unresolved_provisions": [], "reason": "resolved"}

    def document_for_id(self, node_id: str):
        if not str(node_id).startswith("DOC_"):
            return None
        self._ensure_graph()
        return self._graph.docs.get(str(node_id)[4:])

    def vector_node_id(self, metadata: dict[str, Any]) -> str | None:
        """Map a vector record to its canonical KG provision, not its chunk ID."""
        from agents.planner_skills import vb_key
        doc = str(metadata.get("document_number") or metadata.get("so_hieu") or "")
        article = str(metadata.get("article_number") or metadata.get("dieu") or "")
        clause = str(metadata.get("clause_number") or metadata.get("khoan") or "")
        kind = metadata.get("record_type")
        if not doc or not article or kind not in ("article", "clause"):
            return None
        node_id = f"{vb_key(doc)}_D{article}"
        if kind == "clause":
            if not clause:
                return None
            node_id += f"_K{clause}"
        return node_id if self.node(node_id) is not None else None

    def related_provisions(self, node_id: str) -> list[dict[str, Any]]:
        """Read verified legal edges touching the provision or its hierarchy.

        A failed graph query is distinct from a successful query with no edges.
        """
        node = self.node(node_id)
        document = self.document_for_id(node_id) if node is None else None
        if node is None and document is None:
            return []
        client = self._neo4j()
        if client is None:
            raise RuntimeError("neo4j_unavailable")
        if document is not None:
            return client.related_provisions(document.so_hieu, "")
        return client.related_provisions(node.so_hieu, node.dieu, node.khoan, node.diem)

    # -- Evidence ----------------------------------------------------------

    def evidence_for(self, node_id: str) -> Evidence | None:
        """Materialize 1 node (+ cây con 1 tầng) thành evidence cho LLM."""
        node = self.node(node_id)
        if node is None:
            doc = self.document_for_id(node_id)
            if doc is None:
                return None
            meta = {"so_hieu": doc.so_hieu, "effective_date": doc.effective_date,
                    "effective_status": doc.effective_status, "superseded_by": doc.superseded_by,
                    "has_provision_text": True, "document_metadata_only": True}
            text = f"Thông tin danh mục nội bộ (chưa xác minh hiện hành): {doc.so_hieu}."
            for label, value in (("Ngày ban hành", doc.ngay_ban_hanh), ("Ngày hiệu lực ghi nhận", doc.effective_date), ("Trạng thái ghi nhận", doc.effective_status), ("Văn bản thay thế ghi nhận", doc.superseded_by)):
                if value: text += f" {label}: {value}."
            return Evidence(node_id, doc.so_hieu, text, "document", "document", meta)
        return materialize(
            node,
            children=self._children,
            doc_meta=self.doc_meta(node.so_hieu),
        )

    def evidence_for_many(
        self, node_ids: list[str]
    ) -> list[Evidence]:
        out: list[Evidence] = []
        seen: set[str] = set()
        for nid in node_ids:
            if nid in seen:
                continue
            seen.add(nid)
            ev = self.evidence_for(nid)
            if ev is not None:
                out.append(ev)
        return out

    def lookup(self, node_ids: list[str]) -> list[dict[str, Any]]:
        """Adapter cho `QueryRouter.graph_lookup`: trả node + text + metadata."""
        out: list[dict[str, Any]] = []
        for nid in node_ids:
            node = self.node(nid)
            if node is None:
                evidence = self.evidence_for(nid)
                if evidence is not None:
                    out.append(evidence.to_dict())
                continue
            out.append({
                "node_id": nid,
                "text": node.text,
                "kind": node.kind,
                "metadata": {
                    "so_hieu": node.so_hieu,
                    "dieu": node.dieu,
                    "khoan": node.khoan,
                    "diem": node.diem,
                },
            })
        return out

    # -- Neo4j: quan hệ + thời gian --------------------------------------

    def _neo4j(self) -> Any | None:
        if not self._use_neo4j or self._client_failed:
            return None
        with self._client_lock:
            if self._client_failed:
                return None
            if self._client is None:
                try:
                    from graph.Neo4jClient import Neo4jClient
                    self._client = Neo4jClient()
                except Exception:
                    self._client_failed = True
                    return None
        return self._client

    def _mark_if_down(self, exc: Exception) -> None:
        name = type(exc).__name__
        if name in {"GraphNotReady", "ServiceUnavailable", "SessionExpired"} or isinstance(exc, OSError):
            self._client_failed = True

    def relations_of(
        self,
        so_hieu: str,
        article: str | None = None,
        as_of_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """Quan hệ AMENDS/REPEALS/GUIDES có hướng tới (so_hieu, article)."""
        client = self._neo4j()
        if client is None:
            return []
        try:
            return client.amendments_of(
                so_hieu, article=article, as_of_date=as_of_date
            )
        except Exception as exc:
            self._mark_if_down(exc)
            return []

    def status_of(
        self,
        so_hieu: str,
        article: str,
        as_of_date: str | None = None,
    ) -> dict[str, Any]:
        """Trạng thái hiệu lực của 1 điều tại thời điểm (time-travel)."""
        client = self._neo4j()
        if client is None:
            return {
                "so_hieu": so_hieu,
                "article": article,
                "status": "unknown",
                "is_repealed": False,
                "is_amended": False,
                "relations": [],
            }
        try:
            return client.provision_status(
                so_hieu, article=article, as_of_date=as_of_date
            )
        except Exception as exc:
            self._mark_if_down(exc)
            return {
                "so_hieu": so_hieu,
                "article": article,
                "status": "unknown",
                "is_repealed": False,
                "is_amended": False,
                "relations": [],
            }

    def governing(
        self,
        so_hieu: str,
        article: str,
        as_of_date: str | None = None,
        clause: str | None = None,
    ) -> dict[str, Any]:
        """Nội dung nào đang hiệu lực cho (vb, điều) tại thời điểm T."""
        client = self._neo4j()
        if client is None:
            return {
                "so_hieu": so_hieu,
                "article": article,
                "status": "unknown",
                "provision_in_effect_at_T": None,
                "governing_amendments": [],
                "effective_date_used": None,
                "effective_date_source": "unknown",
            }
        try:
            return client.governing_provision(
                so_hieu, article, as_of_date=as_of_date, clause=clause
            )
        except Exception as exc:
            self._mark_if_down(exc)
            return {
                "so_hieu": so_hieu,
                "article": article,
                "status": "unknown",
                "provision_in_effect_at_T": None,
                "governing_amendments": [],
                "effective_date_used": None,
                "effective_date_source": "unknown",
            }

    def has_amendment_relations(
        self,
        so_hieu: str,
        article: str | None = None,
    ) -> bool:
        """Node này có bị VĂN BẢN KHÁC sửa/bãi bỏ/hướng dẫn không?

        Dùng cho OOD gate (P7): nếu đồ thị khẳng định "văn bản X sửa
        điều Y" thì câu hỏi về điều Y CHẮC CHẮN có trong DB, dù
        reranker (đo mức giống văn bản) chấm thấp vì không hiểu quan
        hệ sửa ("Điều 1 của NĐ sửa" trông không giống "điều 213").
        """
        return bool(self.relations_of(so_hieu, article=article))

    def related_documents(
        self, so_hieu: str, depth: int = 1
    ) -> list[str]:
        client = self._neo4j()
        if client is None:
            return []
        try:
            return client.related_documents(so_hieu, depth=depth)
        except Exception:
            return []


__all__ = ["KgAccess"]
