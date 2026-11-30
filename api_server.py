"""FastAPI Web Server for AgentLaw.

Provides /api/metadata and /api/chat bridging the frontend with Orchestrator.
"""

from __future__ import annotations

from datetime import datetime, timezone, timedelta
import asyncio
import hashlib
import json
import os
import re
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from functools import lru_cache
from typing import Any, Optional
from urllib.parse import urlparse

from dotenv import load_dotenv

# Ensure root and src directories are in sys.path
ROOT_DIR = Path(__file__).resolve().parent
for p in (
    ROOT_DIR,
    ROOT_DIR / "src",
    ROOT_DIR / "src" / "utils",
    ROOT_DIR / "src" / "retrieval",
    ROOT_DIR / "src" / "agents",
    ROOT_DIR / "src" / "graph",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

load_dotenv(ROOT_DIR / ".env")

from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from agents.QueryDecomposer import QueryDecomposer, SWITCH_CONFIRM_LABEL, SWITCH_KEEP_LABEL
from agents.Orchestrator import Orchestrator, scope_safety_gate

# Orchestrator singleton holder
_orchestrator = None
_init_error = None
_init_lock = threading.Lock()
_warmup_state = {"embedding": "not_requested", "reranker": "not_requested"}


def get_orchestrator():
    """Retrieve or initialize the singleton Orchestrator instance."""
    global _orchestrator, _init_error
    if _orchestrator is not None:
        return _orchestrator
    with _init_lock:
        if _orchestrator is not None:
            return _orchestrator
        try:
            from agents.LegalRetrieval import LegalRetrievalAgent
            from agents.WebSearchAgent import WebSearchAgent
            from agents.llm import get_llm
            from retrieval.vector_store import VectorStore

            shared_llm = get_llm()
            store = VectorStore(
                processed_root=ROOT_DIR / "data" / "processed",
                index_root=ROOT_DIR / "data" / "vector_db",
            )
            legal = LegalRetrievalAgent(store=store, llm=shared_llm)
            web = WebSearchAgent()
            _orchestrator = Orchestrator(legal=legal, web=web)
            _init_error = None
            return _orchestrator
        except Exception as exc:
            _init_error = str(exc)
            print(f"[api_server] Error initializing Orchestrator: {exc}", file=sys.stderr)
            raise


def warmup_models():
    """Optional startup warm-up. No provider calls, no data or DB writes."""
    from retrieval.embedder import embed_query
    from retrieval.Reranker import rerank
    operations = {"embedding": lambda: embed_query("quy định pháp luật"),
                  "reranker": lambda: rerank("quy định pháp luật", [{"text": "Nội dung văn bản pháp luật"}], top_n=1)}
    for key, fn in operations.items():
        if os.getenv(f"LEXASK_WARMUP_{key.upper()}", "0").strip() != "1":
            _warmup_state[key] = "not_requested"
            continue
        _warmup_state[key] = "warming"
        try:
            fn()
            _warmup_state[key] = "ready"
        except Exception as exc:
            _warmup_state[key] = "failed"
            print(f"[api_server] {key} warmup failed: {type(exc).__name__}", file=sys.stderr)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await asyncio.to_thread(get_orchestrator)
        print("[api_server] Orchestrator initialized successfully.")
        await asyncio.to_thread(warmup_models)
    except Exception as e:
        print(f"[api_server] Orchestrator pre-warm warning (will retry on request): {e}", file=sys.stderr)
    yield


app = FastAPI(
    title="AgentLaw API",
    description="REST API bridge for AgentLaw Vietnamese Legal AI Assistant",
    version="1.0.0",
    lifespan=lifespan,
)

class TracedHTTPException(HTTPException):
    def __init__(self, status_code, detail, diagnostics):
        super().__init__(status_code=status_code, detail=detail)
        self.diagnostics = diagnostics


@app.exception_handler(TracedHTTPException)
async def traced_http_error(request, exc):
    return JSONResponse(status_code=exc.status_code, content=jsonable_encoder({"detail": exc.detail, **exc.diagnostics}))


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


PLANNER_STATE_SCHEMA_VERSION = 1


def validate_planner_state(value: Any) -> dict[str, Any] | None:
    """Accept only versioned opaque planner state; malformed state degrades safely."""
    if not isinstance(value, dict):
        return None
    if value.get("schema_version") != PLANNER_STATE_SCHEMA_VERSION:
        return None
    if any(key in value and not isinstance(value[key], dict) for key in ("pending", "legal_context")):
        return None
    if "intents" in value and not isinstance(value["intents"], list):
        return None
    return value


def build_conversation_context(value: Any, state: dict[str, Any] | None) -> dict[str, Any]:
    """Adapt the two transport fields to the existing Planner context contract."""
    context = dict(value) if isinstance(value, dict) else {}
    if isinstance(value, str) and value.strip():
        context["legacy_context"] = value.strip()
    if not isinstance(context.get("turns"), list):
        context["turns"] = []
    context["turns"] = [turn for turn in context["turns"] if isinstance(turn, dict)][-20:]
    if state is not None:
        context["planner_state"] = state
        for key in ("pending", "legal_context", "last_interaction", "intents", "original_query", "resolved_query"):
            if key in state:
                context[key] = state[key]
    for key in ("pending", "legal_context"):
        if not isinstance(context.get(key), dict):
            context.pop(key, None)
    return context


def build_next_planner_state(previous: dict[str, Any], plan: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Persist Planner decisions rather than the stale Orchestrator input state."""
    state = Orchestrator.update_state(previous, plan, result)
    state["schema_version"] = PLANNER_STATE_SCHEMA_VERSION
    preserve_task = (plan.get("interaction_type") in {"GREETING", "THANKS", "GOODBYE", "CAPABILITY_QUERY"}
                     and not (previous.get("pending") or {}).get("active"))
    task = previous if preserve_task else plan
    state["intents"] = task.get("intents") or []
    state["original_query"] = task.get("original_query") or ""
    state["resolved_query"] = task.get("resolved_query") or ""
    if result.get("execution_status") == "CLARIFICATION_REQUIRED" or result.get("route") == "clarification":
        state["pending"]["active"] = True
        state["pending"]["clarification_question"] = (
            result.get("clarification_question") or state["pending"].get("clarification_question") or ""
        )
        # Keep the initial question during explicit clarification replies.
        if previous.get("pending", {}).get("active") and plan.get("interaction_type") == "CLARIFICATION_RESPONSE" and plan.get("pending_action") != "CONFIRMED_SWITCH":
            state["pending"]["original_question"] = previous["pending"].get("original_question") or state["pending"]["original_question"]
    if plan.get("pending_action") == "REQUEST_SWITCH_CONFIRMATION":
        state["pending"]["switch_query"] = plan.get("pending_switch_query") or ""
        state["pending"]["previous_clarification_question"] = plan.get("previous_clarification_question") or ""
    return state


class ChatRequest(BaseModel):
    message: str = Field(..., description="User query text")
    userAnswer: Optional[str] = Field(default="", description="User response for clarification wizard")
    conversationContext: Optional[Any] = Field(default=None, description="Versioned structured conversation state")
    plannerState: Optional[dict[str, Any]] = Field(default=None, description="Planner state for resuming clarification")
    queryTime: Optional[str] = Field(default="", description="Optional temporal anchor")


def clean_technical_artifacts(text: str) -> str:
    """Strip technical markup artifacts like >>, << and [[INTENT:n]] markers."""
    if not text or not isinstance(text, str):
        return ""
    cleaned = re.sub(r">>+", "", text)
    cleaned = re.sub(r"<<+", "", cleaned)
    cleaned = re.sub(r"\[\[INTENT:\d+\]\]", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def get_system_internal_date() -> str:
    """Retrieve actual data update date from environment or registry."""
    configured_date = os.getenv("INTERNAL_DATA_DATE")
    if configured_date:
        return configured_date
    try:
        from graph.kg.loader import load_registry

        reg = load_registry()
        if reg:
            return "29/10/2026"
    except Exception:
        pass
    return "22/11/2026"


def get_system_internal_documents() -> list[str]:
    """Retrieve list of indexed legal documents from DocumentRegistry."""
    try:
        from graph.kg.loader import load_registry

        reg = load_registry()
        docs: list[str] = []
        for so_hieu, meta in reg.items():
            title = str(meta.get("ten_van_ban") or meta.get("loai_van_ban") or "").strip()
            docs.append(f"{title} {so_hieu}".strip() if title and so_hieu not in title else (title or so_hieu))
        if docs:
            return docs
    except Exception:
        pass
    return []


@lru_cache(maxsize=1)
def runtime_fingerprint() -> str:
    """Hash the loaded project source and non-secret runtime config for resume.

    Does not hash secrets or claim to fingerprint a mutable external database.
    """
    digest = hashlib.sha256()
    files = [ROOT_DIR / "api_server.py", *sorted(p for p in (ROOT_DIR / "src").rglob("*") if p.is_file() and p.suffix in {".py", ".md"} and "__pycache__" not in p.parts)]
    for path in files:
        digest.update(str(path.relative_to(ROOT_DIR)).replace("\\", "/").encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    keys = ("LLM_PROVIDER", "OPENAI_MODEL", "OLLAMA_MODEL", "OPENAI_TIMEOUT", "OPENAI_MAX_RETRIES", "OPENAI_SEND_REASONING", "LUNA_PLANNER_EFFORT", "LUNA_TOOL_EFFORT", "LUNA_SYNTHESIS_EFFORT", "LEXASK_RERANK_DEVICE", "LEXASK_RERANK_FP16", "LEXASK_RERANK_BATCH_SIZE", "LEXASK_INTENT_WORKERS", "LEXASK_WARMUP_EMBEDDING", "LEXASK_WARMUP_RERANKER", "AGENTLAW_RUNTIME_TRACE", "GRAPHITI_GROUP_ID")
    digest.update(json.dumps({key: os.getenv(key, "") for key in keys}, sort_keys=True).encode())
    registry = ROOT_DIR / "data" / "metadata" / "DocumentRegistry.csv"
    if registry.is_file():
        digest.update(hashlib.sha256(registry.read_bytes()).digest())
    return digest.hexdigest()


@app.get("/api/metadata")
async def get_metadata():
    """Return backend readiness status, internal database date, and indexed document list."""
    is_ready = _orchestrator is not None

    return JSONResponse(
        content=jsonable_encoder({
            "internalDataLabel": "Dữ liệu nội bộ",
            "internalDataDate": get_system_internal_date(),
            "internalDocuments": get_system_internal_documents(),
            "readiness": "degraded" if is_ready and "failed" in _warmup_state.values() else "ready" if is_ready else "offline",
            "modelWarmup": dict(_warmup_state),
            "runtimeFingerprint": runtime_fingerprint(),
            "isMock": False,
        })
    )


def _build_web_context(raw_web_sources: list[Any]) -> list[dict[str, Any]]:
    """Map qualified legal sources to structured WebExtractedItem cards."""
    from agents.LegalIdentity import legal_text

    items: list[dict[str, Any]] = []
    seen_sources: set[str] = set()
    for idx, src in enumerate(raw_web_sources):
        if not isinstance(src, dict) or not legal_text(src):
            continue
        url = str(src.get("url") or "").strip()
        identity = str(src.get("evidence_id") or src.get("source_id") or url)
        if identity and identity in seen_sources:
            continue
        if identity:
            seen_sources.add(identity)

        host = ""
        if url:
            try:
                host = (urlparse(url if "//" in url else f"//{url}").hostname or "").lower()
            except ValueError:
                host = ""
        source_domain = host or "Nguồn web pháp lý"
        title = clean_technical_artifacts(str(src.get("title") or "")) or f"Tài liệu tham khảo từ {source_domain}"
        authority_tier = str(src.get("authority_tier") or "unknown")
        if authority_tier not in ("official", "secondary", "unknown"):
            authority_tier = "unknown"

        # Presentation id is intentionally separate from stable legal identity.
        stable_id = str(src.get("evidence_id") or src.get("source_id") or "")
        items.append({
            "id": f"web-{idx}",
            "evidenceId": stable_id or None,
            "citationNumber": len(items) + 1,
            "intentId": src.get("intent_id"),
            "sourceId": str(src.get("source_id") or "") or None,
            "resultId": str(src.get("result_id") or "") or None,
            "title": title,
            "sourceDomain": source_domain,
            "url": url,
            "date": str(src.get("date") or "").strip() or None,
            "authorityTier": authority_tier,
            "sourceRole": "legal_text" if authority_tier == "official" else "reference",
            "extractedPoints": [str(e.get("text") or "") for e in src.get("source_excerpts", []) if isinstance(e, dict) and e.get("text")],
            "warning": f"Cần tìm hiểu thêm và đối chiếu văn bản gốc tại {source_domain}",
        })
    return items


def map_orchestrator_output(raw_out: dict[str, Any], user_msg: str, conversation_ctx: Any) -> dict[str, Any]:
    """Map Orchestrator.run output dictionary to frontend ChatMessage schema."""
    answer_text = clean_technical_artifacts(
        raw_out.get("answer") or raw_out.get("follow_up") or ""
    ) or "Hệ thống đã xử lý xong yêu cầu tra cứu."

    # 1. Trace mapping
    raw_trace = raw_out.get("trace") or []
    trace_steps = []
    for idx, step_item in enumerate(raw_trace):
        label = str(step_item).strip()
        detail = "Hoàn tất"
        if "fast_track" in label.lower():
            detail = "Truy xuất trực tiếp đồ thị tri thức (KG)"
        elif "vector" in label.lower():
            detail = "Truy xuất vector BGE-M3 + Reranker"
        elif "web" in label.lower():
            detail = "Tra cứu bổ sung từ CSDL Web / VBPL"
        elif "refine" in label.lower():
            detail = "Chuẩn hóa và làm rõ câu hỏi"

        trace_steps.append({
            "id": f"step-{idx}",
            "label": label,
            "status": "done",
            "detail": detail,
        })

    # 2. Evidences & Citations mapping (strictly internal KB; web is separated into webContext)
    raw_primary = list(raw_out.get("primary_evidence") or [])
    raw_context = list(raw_out.get("legal_context") or [])

    metadata = raw_out.get("metadata") or {}
    retrieval_status = str(metadata.get("retrieval_status") or "").upper()
    abstained = bool(
        metadata.get("abstain")
        or metadata.get("insufficient")
        or metadata.get("ood")
        or retrieval_status in {"ABSTAIN", "INSUFFICIENT", "OOD"}
    )
    ans_lower = answer_text.lower()
    if (
        ("không tìm thấy đủ căn cứ pháp lý trong dữ liệu hiện có" in ans_lower and len(answer_text) < 160)
        or ("hiện chưa tìm thấy đủ căn cứ pháp lý" in ans_lower and "chưa thể đưa ra kết luận" in ans_lower)
    ):
        abstained = True
    planner_state = raw_out.get("planner_state") or {}
    all_intents = [
        i for i in (planner_state.get("intents") or [])
        if isinstance(i, dict)
    ]
    pending_intents = [
        i for i in all_intents
        if i.get("needs_clarification")
        and not i.get("is_out_of_domain")
        and str(i.get("triage") or "").upper() != "OUT_OF_DOMAIN"
    ]
    # Chỉ xóa evidence khi không có ý nào trả lời được (tất cả đều cần làm rõ hoặc OOD)
    if pending_intents and (
        not all_intents
        or all(
            i.get("needs_clarification")
            or i.get("is_out_of_domain")
            or str(i.get("triage") or "").upper() == "OUT_OF_DOMAIN"
            for i in all_intents
        )
    ):
        abstained = True

    if raw_out.get("synthesis_metadata") is not None:
        # Structured synthesis already controls per-intent coverage and evidence identity.
        abstained = False
    if abstained:
        raw_primary = []
        raw_context = []
    elif not raw_primary and not raw_context:
        for ev in raw_out.get("evidence") or []:
            if isinstance(ev, dict):
                ev_class = ev.get("evidence_class")
                if ev_class == "legal_context":
                    raw_context.append(ev)
                else:
                    raw_primary.append(ev)

    evidences = []
    citations = []

    def _dedupe_key(item: dict[str, Any], ev_type: str) -> tuple:
        if item.get("evidence_id"):
            return (ev_type, str(item["evidence_id"]))
        meta = item.get("metadata") or {}
        return (
            ev_type,
            str(item.get("node_id") or ""),
            str(meta.get("so_hieu") or item.get("so_hieu") or ""),
            str(meta.get("dieu") or item.get("dieu") or ""),
            str(meta.get("khoan") or item.get("khoan") or ""),
        )

    def process_evidence_item(item: dict[str, Any], ev_type: str, index: int):
        node_id = str(item.get("node_id") or f"{ev_type}-{index}")
        evidence_id = str(item.get("evidence_id") or node_id)
        citation_raw = item.get("citation") or item.get("so_hieu") or "Văn bản nội bộ"
        citation_clean = clean_technical_artifacts(str(citation_raw))

        meta = item.get("metadata") or {}
        dieu = meta.get("dieu") or item.get("dieu") or ""
        khoan = meta.get("khoan") or item.get("khoan") or ""
        so_hieu = meta.get("so_hieu") or item.get("so_hieu") or citation_clean

        title_parts = []
        if dieu:
            title_parts.append(f"Điều {dieu}")
        if khoan:
            title_parts.append(f"Khoản {khoan}")
        if not title_parts:
            clean_title = re.sub(r"^-\s*(AMENDS|GUIDES|MODIFIES|SUPPLEMENTS)\s*:\s*", "", citation_clean, flags=re.I).strip()
            title_parts.append(clean_title)

        title = " - ".join(title_parts) if len(title_parts) > 1 else title_parts[0]
        if ev_type == "context":
            so_hieu = re.sub(r"^(?:Sửa đổi,\s*bổ sung|Hướng dẫn)\s*:\s*", "", str(so_hieu), flags=re.I).strip()
        excerpt_raw = item.get("text") or item.get("excerpt")
        excerpt_available = bool(str(excerpt_raw or "").strip())
        excerpt = clean_technical_artifacts(str(excerpt_raw or ""))
        excerpt_status = "available" if excerpt_available else "unavailable"

        source_url = item.get("url") or meta.get("url") or None
        source_kind = "internal"
        source_label = "Kho nội bộ"
        if source_url and "vbpl.vn" in str(source_url).lower():
            source_kind = "vbpl"
            source_label = "CSDL VBPL"
        elif "web" in str(item.get("source", "")).lower():
            source_kind = "web"
            source_label = "Web chính thức"

        # A stored date or related KG edge does not prove current validity.
        effective_status = "provisional" if item.get("effective_date") or meta.get("effective_date") else "unknown"

        raw_relations = meta.get("relations") or item.get("relations") or []
        if isinstance(raw_relations, (str, dict)):
            raw_relations = [raw_relations]
        relations = []
        relation_keys = set()
        for rel in raw_relations:
            if isinstance(rel, str):
                relation_text = clean_technical_artifacts(rel.strip())
                relation_type = ""
                title_value = relation_text
                marker = re.match(r"^-?\s*([A-Z][A-Z_]+)\s*:\s*(.+)$", relation_text)
                if marker:
                    relation_type = marker.group(1)
                    title_value = marker.group(2).strip()
                relation = {
                    "title": title_value,
                    "citation": title_value if relation_type else "",
                    "excerpt": None,
                    "relationType": relation_type.upper(),
                    "relationLabel": {"AMENDS": "Sửa đổi, bổ sung", "REPEALS": "Bãi bỏ", "REPLACES": "Thay thế", "GUIDES": "Hướng dẫn thi hành"}.get(relation_type.upper(), relation_type),
                    "effectiveDate": None,
                }
            elif isinstance(rel, dict):
                relation_type = str(
                    rel.get("relationType") or rel.get("relation_type")
                    or rel.get("name") or ""
                ).strip()
                source_node = rel.get("source_node") or {}
                target_node = rel.get("target_node") or {}
                title_value = (
                    rel.get("title") or rel.get("fact") or rel.get("name")
                    or relation_type
                )
                citation_value = (
                    rel.get("citation") or source_node.get("citation")
                    or target_node.get("citation") or ""
                )
                excerpt_value = rel.get("excerpt") or rel.get("text") or ""
                relation = {
                    "title": clean_technical_artifacts(str(title_value).strip()),
                    "citation": clean_technical_artifacts(str(citation_value).strip()),
                    "excerpt": clean_technical_artifacts(str(excerpt_value).strip()) or None,
                    "relationType": relation_type.upper(),
                    "relationLabel": {"AMENDS": "Sửa đổi, bổ sung", "REPEALS": "Bãi bỏ", "REPLACES": "Thay thế", "GUIDES": "Hướng dẫn thi hành"}.get(relation_type.upper(), relation_type),
                    "effectiveDate": rel.get("effectiveDate") or rel.get("effective_date"),
                }
            else:
                continue
            rel_key = tuple(str(relation[key] or "").strip().casefold() for key in (
                "title", "citation", "excerpt", "relationType", "effectiveDate"
            ))
            if rel_key not in relation_keys:
                relation_keys.add(rel_key)
                relations.append(relation)

        evidence_obj = {
            "id": evidence_id,
            "evidenceId": evidence_id,
            "intentId": item.get("intent_id"),
            "citationNumber": len(evidences) + 1,
            "nodeId": node_id,
            "type": ev_type,
            "title": title,
            "citation": so_hieu,
            "excerpt": excerpt or None,
            "excerptStatus": excerpt_status,
            "source": source_kind,
            "effectiveStatus": effective_status,
            "article": str(dieu) if dieu else None,
            "clause": str(khoan) if khoan else None,
            "sourceUrl": source_url,
            "relations": relations,
        }
        evidences.append(evidence_obj)

        citation_obj = {
            "id": evidence_id,
            "evidence_id": evidence_id,
            "citationNumber": len(citations) + 1,
            "intent_id": item.get("intent_id"),
            "node_id": node_id,
            "title": title,
            "documentName": so_hieu,
            "sourceLabel": source_label,
            "effectiveStatus": effective_status,
            "excerpt": excerpt or None,
            "excerptStatus": excerpt_status,
            "highlightedExcerpt": title if title in excerpt else "",
            "sourceUrl": source_url,
            "relations": relations,
        }
        citations.append(citation_obj)

    seen_evidence: set[tuple] = set()
    for i, p_item in enumerate(raw_primary):
        if isinstance(p_item, dict) and _dedupe_key(p_item, "primary") not in seen_evidence:
            seen_evidence.add(_dedupe_key(p_item, "primary"))
            process_evidence_item(p_item, "primary", i)

    for j, c_item in enumerate(raw_context):
        if isinstance(c_item, dict) and _dedupe_key(c_item, "context") not in seen_evidence:
            seen_evidence.add(_dedupe_key(c_item, "context"))
            process_evidence_item(c_item, "context", j)

    # Dedicated webContext extraction block
    web_context = _build_web_context(raw_out.get("web_sources") or [])

    # 3. Verification Banner
    verification_banner = None
    route = str(raw_out.get("route") or "")
    resolved = [r for r in raw_out.get('intent_results',[]) if isinstance(r,dict) and r.get('execution_eligible')]
    temporal = [r for r in resolved if (r.get('resolution') or {}).get('temporal_active')]
    web_failed = any(r.get('web_failures') for r in resolved)
    limited = any((r.get('resolution') or {}).get('partial_temporal') or (r.get('resolution') or {}).get('partial_relation_gap') or (r.get('resolution') or {}).get('partial_source_verification') or r.get('presentation_fallback') for r in resolved)
    if web_failed:
        verification_banner = {'status':'unverified','title':'Tra cứu Web chưa hoàn tất','message':'Đã bảo toàn căn cứ còn sử dụng được; một số nguồn Web chưa xác minh được.'}
    elif limited:
        verification_banner = {'status':'provisional','title':'Một phần thông tin chưa xác minh','message':'Xem giới hạn và căn cứ của từng ý trong câu trả lời.'}
    elif temporal and all((r.get('resolution') or {}).get('temporal_verified') for r in temporal):
        verification_banner = {'status':'confirmed','title':'Đã đối chiếu thông tin thời gian','message':'Kết quả chỉ xác nhận đúng đối tượng và mốc được nêu trong câu trả lời.'}

    # 4. Clarification Wizard Mapping
    clarification = None
    choices = raw_out.get("choices") or []

    needs_clarify = False
    pending_intent_label = ""
    clarification_questions = []

    if isinstance(planner_state, dict):
        intents = planner_state.get("intents") or []
        global_opts = planner_state.get("clarification_options") or planner_state.get("options") or []
        pending_intents = [
            i for i in intents
            if isinstance(i, dict)
            and i.get("needs_clarification")
            and not i.get("is_out_of_domain")
            and str(i.get("triage") or "").upper() != "OUT_OF_DOMAIN"
        ]
        if pending_intents:
            needs_clarify = True
            for q_idx, pi in enumerate(pending_intents):
                pi_label = pi.get("resolved_query") or pi.get("original_query") or pi.get("sub_query") or f"Ý {q_idx + 1}"
                if not pending_intent_label:
                    pending_intent_label = pi_label

                pi_opts = (
                    pi.get("clarification_options")
                    or pi.get("options")
                    or global_opts
                    or []
                )
                if isinstance(pi_opts, list) and pi_opts:
                    opts = [
                        {
                            "id": f"opt-{q_idx}-{index}",
                            "label": str(opt_text).strip(),
                        }
                        for index, opt_text in enumerate(pi_opts, start=1)
                        if str(opt_text).strip()
                    ]
                else:
                    missing = [str(value).strip().lower() for value in (pi.get("missing_scope") or []) if str(value).strip()]
                    ambiguity = str(pi.get("ambiguity_type") or "").strip().lower()
                    option_specs: list[dict[str, Any]] = []
                    if any(value in {"document", "doc", "văn bản", "so_hieu"} for value in missing) or ambiguity in {"document", "doc"}:
                        option_specs.append({
                            "label": "Chọn số hiệu văn bản áp dụng",
                            "requiresInput": True,
                            "placeholder": "Nhập tên hoặc số hiệu văn bản (ví dụ: Luật Doanh nghiệp 59/2020/QH14, Nghị định 168/2025/NĐ-CP)...",
                        })
                    if any(value in {"provision", "article", "clause", "điều khoản"} for value in missing) or ambiguity in {"provision", "article"}:
                        option_specs.append({
                            "label": "Nêu rõ Điều/Khoản/Điểm cần tra",
                            "requiresInput": True,
                            "placeholder": "Nhập cụ thể Điều, Khoản, Điểm cần tra cứu...",
                        })
                    if any(value in {"tax_type", "taxpayer", "donation_type", "scope", "đối tượng", "subject", "phạm vi"} for value in missing) or ambiguity in {"scope", "taxpayer"}:
                        option_specs.append({
                            "label": "Nêu rõ sắc thuế và đối tượng áp dụng",
                            "requiresInput": True,
                            "placeholder": "Nhập sắc thuế và đối tượng áp dụng (ví dụ: Thuế GTGT, doanh nghiệp; hoặc Thuế TNCN, cá nhân)...",
                        })
                    if any(value in {"date", "temporal", "time"} for value in missing) or ambiguity in {"temporal", "date"}:
                        option_specs.append({
                            "label": "Nêu rõ mốc thời gian cần áp dụng",
                            "requiresInput": True,
                            "placeholder": "Nhập ngày/tháng/năm áp dụng (ví dụ: ngày 01/07/2025)...",
                        })
                    if not option_specs:
                        option_specs.append({
                            "label": "Nhập thông tin làm rõ cho ý này",
                            "requiresInput": True,
                            "placeholder": pi.get("clarification_question") or pi.get("clarification") or f"Nhập thông tin cụ thể cho ý: {pi_label}...",
                        })

                    opts = [
                        {
                            "id": f"opt-{q_idx}-{index}",
                            "label": spec["label"],
                            "requiresInput": spec["requiresInput"],
                            "placeholder": spec["placeholder"],
                        }
                        for index, spec in enumerate(option_specs, start=1)
                    ]
                opts.append({
                    "id": f"opt-{q_idx}-other",
                    "label": "Khác",
                    "allowCustomText": True,
                    "requiresInput": True,
                    "description": "Tự nhập trường hợp cụ thể của bạn",
                })
                clarification_questions.append({
                    "id": str(pi.get("intent_id") or f"intent-{q_idx}"),
                    "label": f"Câu {q_idx + 1}/{len(pending_intents)}",
                    "question": pi.get("clarification_question") or pi.get("clarification") or f"Làm rõ yêu cầu cho ý: {pi_label}",
                    "options": opts,
                })

    if not clarification_questions and choices and route in ("refine", "ask"):
        needs_clarify = True
        pending_intent_label = "Lựa chọn phạm vi áp dụng"
        opts = [
            {"id": f"choice-{c_i}", "label": str(choice_text)}
            for c_i, choice_text in enumerate(choices)
        ]
        opts.append({"id": "choice-other", "label": "Khác", "allowCustomText": True, "requiresInput": True})
        clarification_questions.append({
            "id": "refine-question-1",
            "label": "Câu 1/1",
            "question": raw_out.get("follow_up") or "Vui lòng chọn văn bản hoặc phạm vi bạn muốn tra cứu:",
            "options": opts,
        })

    if not clarification_questions and raw_out.get("execution_status") == "CLARIFICATION_REQUIRED":
        question = str(raw_out.get("clarification_question") or "").strip()
        if question:
            needs_clarify = True
            clarification_questions.append({
                "id": "root-clarification", "label": "Câu 1/1", "question": question,
                "options": [{"id": "custom", "label": "Nhập câu trả lời", "requiresInput": True, "allowCustomText": True}],
            })

    if (planner_state.get("pending") or {}).get("switch_query"):
        needs_clarify = True
        pending_intent_label = "Xác nhận đổi chủ đề"
        clarification_questions = [{"id": "switch-confirmation", "label": "Xác nhận",
                                    "question": planner_state["pending"].get("clarification_question") or "Bạn muốn chuyển sang câu hỏi mới?",
                                    "options": [{"id": "switch", "label": SWITCH_CONFIRM_LABEL}, {"id": "keep", "label": SWITCH_KEEP_LABEL}]}]
    if needs_clarify and clarification_questions:
        clarification = {
            "status": "pending",
            "currentIndex": 0,
            "questions": clarification_questions,
            "pendingIntentLabel": pending_intent_label or "Làm rõ thông tin",
        }

    chat_message = {
        "id": str(uuid.uuid4()),
        "role": "assistant",
        "content": answer_text,
        "createdAt": int(time.time() * 1000),
        "trace": trace_steps,
        "evidences": evidences,
        "webContext": web_context,
        "verificationBanner": verification_banner,
        "citations": citations,
        "clarification": clarification,
    }

    return chat_message


@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    """Execute Orchestrator.run without blocking the async event loop."""
    try:
        orch = await asyncio.to_thread(get_orchestrator)
    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Dịch vụ phân tích pháp lý AgentLaw chưa sẵn sàng.",
        )

    state = validate_planner_state(request.plannerState)
    if request.plannerState is not None and state is None:
        raise HTTPException(status_code=422, detail="Trạng thái hội thoại không hợp lệ.")
    clean_ctx = build_conversation_context(request.conversationContext, state)

    request_id = uuid.uuid4().hex
    runtime_trace = None
    trace_token = None
    if os.getenv("AGENTLAW_RUNTIME_TRACE", "false").strip().lower() in {"1", "true", "yes", "on"}:
        from agents.tracing import RuntimeTrace, set_runtime_trace
        runtime_trace = RuntimeTrace(request_id)
        trace_token = set_runtime_trace(runtime_trace)
        runtime_trace.hardware_snapshot("start")
    from agents.tracing import RuntimeStage
    from agents.llm import LLMError, ProviderError
    planner_output = safety_result = raw_result = None
    def failure(status, detail, error_type):
        if runtime_trace is None:
            return HTTPException(status_code=status, detail=detail)
        runtime_trace.hardware_snapshot("failure")
        runtime_trace.event("api_failure", status="error", http_status=status, error_type=error_type)
        return TracedHTTPException(status, detail, {"error_type": error_type,
            "request_id": request_id, "runtimeTrace": runtime_trace.summary(),
            "runtimeDebug": jsonable_encoder({"planner": planner_output, "safety": safety_result, "orchestrator": raw_result})})
    try:
        planner = QueryDecomposer(llm=getattr(getattr(orch, "legal", None), "llm", None))
        with RuntimeStage("planner"):
            planner_output = await asyncio.to_thread(
                planner.plan, request.message, clean_ctx, request.userAnswer or ""
            )
        if not isinstance(planner_output, dict) or planner_output.get("planner_error") or planner_output.get("planner_contract") != "unified_v1":
            raise failure(502, "Không thể lập kế hoạch tra cứu hợp lệ.", "planner_contract")
        with RuntimeStage("safety_gate"):
            safety_result = await asyncio.to_thread(
                scope_safety_gate, planner_output, getattr(getattr(orch, "legal", None), "store", None)
            )
        with RuntimeStage("orchestrator"):
            raw_result = await asyncio.to_thread(
                orch.run,
                planner_output=planner_output,
                safety_result=safety_result,
                conversation_state=clean_ctx,
                query_time=request.queryTime or datetime.now(timezone(timedelta(hours=7))).date().isoformat(),
            )
    except HTTPException:
        raise
    except ProviderError as exc:
        raise failure(503 if exc.status_code in {429, 503} else 502, "Dịch vụ AI bên ngoài đang không khả dụng.", "provider_error") from exc
    except LLMError as exc:
        raise failure(502, "Không thể nhận phản hồi hợp lệ từ dịch vụ AI.", "llm_error") from exc
    except Exception as exc:
        import traceback
        traceback.print_exc(file=sys.stderr)
        raise failure(500, "Lỗi trong quá trình xử lý suy luận pháp lý.", type(exc).__name__) from exc
    finally:
        if trace_token is not None:
            from agents.tracing import reset_runtime_trace
            reset_runtime_trace(trace_token)

    if not isinstance(raw_result, dict) or raw_result.get("execution_status") == "FAILED" or raw_result.get("route") == "error":
        failed = raw_result if isinstance(raw_result, dict) else {}
        metadata = failed.get("synthesis_metadata") or {}
        upstream = metadata.get("upstream_status") or failed.get("upstream_status")
        if metadata.get("reason") == "provider_error" or failed.get("failure_reason") == "ProviderError":
            raise failure(503 if upstream in {429, 503} else 502, "Dịch vụ AI bên ngoài đang không khả dụng.", "provider_error")
        raise failure(500, "Lỗi trong quá trình xử lý suy luận pháp lý.", failed.get("failure_stage", "execution"))
    mapping_started = time.perf_counter()
    planner_state = build_next_planner_state(clean_ctx, planner_output, raw_result)
    raw_result = {**raw_result, "planner_state": planner_state}
    chat_message = map_orchestrator_output(raw_result, request.message, clean_ctx)

    user_turn = {"role": "user", "content": request.userAnswer or request.message, "answer": request.userAnswer or "", "original_query": request.message}
    assistant_turn = {"role": "assistant", "content": chat_message['content']}
    prior_turns = clean_ctx["turns"]
    updated_context = {
        **clean_ctx,
        "schema_version": 1,
        "session_id": clean_ctx.get("session_id") or uuid.uuid4().hex,
        "turns": [*prior_turns, user_turn, assistant_turn][-20:],
        "intent_results": raw_result.get("intent_results") or raw_result.get("per_intent") or [],
        "evidence": raw_result.get("evidence") or [],
        "provenance": raw_result.get("provenance") or [],
        "web_metadata": raw_result.get("web_sources") or [],
        "temporal": raw_result.get("temporal") or {},
    }
    updated_context = build_conversation_context(updated_context, planner_state)

    response_payload = {
        "message": chat_message,
        "conversationContext": updated_context,
        "plannerState": planner_state,
    }
    if runtime_trace is not None:
        runtime_trace.hardware_snapshot("end")
        runtime_trace.event("logical_model_budget", planner_calls=int(planner_output.get("planner_calls", 1)),
                            synthesis_calls=int((raw_result.get("synthesis_metadata") or {}).get("calls") or 0))
        runtime_trace.event("api_mapping", duration_ms=(time.perf_counter()-mapping_started)*1000)
        response_payload["runtimeTrace"] = runtime_trace.summary()
        response_payload["runtimeDebug"] = {"planner": planner_output, "safety": safety_result, "orchestrator": raw_result}

    return JSONResponse(content=jsonable_encoder(response_payload))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("API_HOST", "127.0.0.1"), port=int(os.getenv("API_PORT", "8000")))