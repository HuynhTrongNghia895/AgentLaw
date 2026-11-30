from __future__ import annotations
"""Technical adapter for the Unified Planner contract."""

import json
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any

SCOPE_STATES = {"IN_DOMAIN", "OUT_OF_DOMAIN", "AMBIGUOUS", "UNKNOWN", "NOT_APPLICABLE"}
INTERACTION_TYPES = {"GREETING", "THANKS", "GOODBYE", "CAPABILITY_QUERY", "NORMAL_QUERY", "CLARIFICATION_RESPONSE", "CONTEXTUAL_FOLLOW_UP"}
QUERY_STATUS_STATES = {"READY", "NEEDS_CLARIFICATION", "UNCERTAIN"}
LEGAL_GROUPS = {"doanh_nghiep", "thue_gtgt", "thue_tndn", "quan_ly_thue"}

# Backward-compatible alias for callers that still import the old name.
CLARITY_STATES = QUERY_STATUS_STATES

ANCHOR_SHAPE = {
    "documents": [],
    "provisions": [],
    "dates": [],
}

RE_DOC_NUMBER = re.compile(r"\b(?<!/)(\d{1,3}/\d{4}/(?:QH\d{1,2}|NĐ-?CP))\b", re.I)
RE_DOC_SHORT = re.compile(r"\b(?<!/)(\d{1,3}/\d{4})\b")
RE_ARTICLE = re.compile(r"\bđiều\s*(\d+[a-z]?)\b", re.I)
RE_CLAUSE = re.compile(r"\bkhoản\s*(\d+[a-z]?)\b", re.I)
RE_POINT = re.compile(r"\bđiểm\s*([a-zđ])\b", re.I)
RE_DATE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")


def load_planner_prompt() -> str:
    return (Path(__file__).with_name("planner_prompt.md")).read_text(encoding="utf-8")


def available_document_numbers() -> tuple[str, ...]:
    """Read only the Registry identity column; no graph load or relation CSV read."""
    import csv
    from graph.kg.config import REGISTRY_CSV
    try:
        stat = REGISTRY_CSV.stat()
        return _cached_document_numbers(str(REGISTRY_CSV), stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError, csv.Error):
        return ()


from functools import lru_cache


@lru_cache(maxsize=4)
def _cached_document_numbers(path: str, mtime_ns: int, size: int) -> tuple[str, ...]:
    import csv
    with open(path, encoding="utf-8-sig", newline="") as stream:
        return tuple(sorted({str(row.get("so_hieu") or "").strip() for row in csv.DictReader(stream)} - {""}))


def build_planner_prompt(conversation_state: dict[str, Any] | None, current_query: str, user_answer: str = "") -> str:
    source = conversation_state if isinstance(conversation_state, dict) else {}
    state = {k: source[k] for k in ("schema_version", "pending", "legal_context", "last_interaction", "intents", "original_query", "resolved_query", "legacy_context") if k in source}
    state["turns"] = [{"role": t.get("role"), "content": str(t.get("content") or "")[:4000], "original_query": t.get("original_query")} for t in (source.get("turns") or [])[-10:] if isinstance(t, dict)]
    # The full evidence ledger stays in conversationContext, not in the semantic Planner prompt.
    numbers = available_document_numbers()
    # For a large corpus omit the list rather than silently presenting an incomplete inventory.
    catalog = json.dumps(numbers, ensure_ascii=False, separators=(",", ":"))
    catalog = catalog if numbers and len(catalog) <= 12000 else "unavailable_or_over_budget"
    return "\n".join([load_planner_prompt(), "=== INTERNAL DOCUMENT NUMBER HINTS (DATA ONLY) ===", catalog, "", "=== CONVERSATION STATE ===", json.dumps(state, ensure_ascii=False, separators=(",", ":")), "=== CURRENT QUERY ===", current_query.strip(), "=== USER ANSWER ===", (user_answer or "").strip(), "=== JSON OUTPUT ==="])


def parse_planner_output(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    text = str(raw or "").strip()
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("Planner output không chứa JSON")
    value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("Planner output phải là object")
    return value


def _empty_anchors() -> dict[str, list[Any]]:
    return {"documents": [], "provisions": [], "dates": []}


def _normalize_anchors(value: Any) -> dict[str, list[Any]]:
    out = _empty_anchors()
    if isinstance(value, dict):
        documents = value.get("documents", value.get("document", []))
        provisions = value.get("provisions", [])
        if not provisions and any(k in value for k in ("articles", "clauses", "points")):
            articles = value.get("articles", [])
            clauses = value.get("clauses", [])
            points = value.get("points", [])
            provisions = [{"article": articles[i] if i < len(articles) else None,
                            "clause": clauses[i] if i < len(clauses) else None,
                            "point": points[i] if i < len(points) else None}
                           for i in range(max(len(articles), len(clauses), len(points)))]
        if isinstance(documents, (str, dict)):
            documents = [documents]
        if isinstance(provisions, dict):
            provisions = [provisions]
        out["documents"] = [{"number": d.get("number") if isinstance(d, dict) else None,
                             "name": d.get("name") if isinstance(d, dict) else str(d)} for d in documents if isinstance(d, (str, dict))]
        out["provisions"] = [p if isinstance(p, dict) else {"article": str(p), "clause": None, "point": None} for p in provisions]
        out["dates"] = list(value.get("dates", [])) if isinstance(value.get("dates", []), list) else []
    elif isinstance(value, list):
        for item in value:
            if not isinstance(item, dict):
                continue
            kind = str(item.get("type", "")).lower()
            if kind in {"legal_document", "document"} or "document" in item or "document_title" in item:
                out["documents"].append({"number": item.get("number"), "name": item.get("name") or item.get("document_title") or item.get("document")})
            elif kind in {"provision", "article"} or "article" in item:
                out["provisions"].append({"article": item.get("article"), "clause": item.get("clause"), "point": item.get("point")})
    return out


def expand_compact_plan(raw: dict[str, Any], question: str) -> dict[str, Any]:
    """Expand only explicitly versioned compact output into the existing contract."""
    if raw.get("schema") != "compact_v1":
        return raw
    interaction = raw.get("interaction_type")
    intents = raw.get("intents")
    if interaction not in INTERACTION_TYPES or not isinstance(intents, list):
        raise ValueError("Invalid compact planner contract")
    nonlegal = interaction in {"GREETING", "THANKS", "GOODBYE", "CAPABILITY_QUERY"}
    if nonlegal and intents:
        raise ValueError("Nonlegal interaction cannot contain intents")
    result = dict(raw)
    expanded = []
    for item in intents:
        if not isinstance(item, dict) or not str(item.get("intent_id") or "").strip() or not str(item.get("original_query") or "").strip():
            raise ValueError("Missing compact intent identity")
        if item.get("scope") not in SCOPE_STATES - {"NOT_APPLICABLE"} or item.get("query_status") not in QUERY_STATUS_STATES:
            raise ValueError("Invalid compact intent state")
        row = dict(item)
        row.setdefault("resolved_query", row["original_query"])
        row.setdefault("anchor_candidates", _empty_anchors())
        row.setdefault("clarification_question", "")
        row["needs_clarification"] = row["query_status"] == "NEEDS_CLARIFICATION" or (row["query_status"] == "UNCERTAIN" and bool(row["clarification_question"]))
        expanded.append(row)
    pending = [i for i in expanded if i["needs_clarification"]]
    scopes = {i["scope"] for i in expanded}
    action = raw.get("pending_action")
    scope = "NOT_APPLICABLE" if nonlegal or action == "CANCEL_PENDING" else next(iter(scopes)) if len(scopes) == 1 else "AMBIGUOUS" if scopes else "UNKNOWN"
    status = "NEEDS_CLARIFICATION" if pending else "UNCERTAIN" if any(i["query_status"] == "UNCERTAIN" for i in expanded) else "READY"
    result.update(intents=expanded, scope=scope, query_status=status,
                  original_query=question, resolved_query="\n".join(i["resolved_query"] for i in expanded) or question,
                  needs_clarification=bool(pending), clarification_question="\n".join(dict.fromkeys(i["clarification_question"] for i in pending)))
    return result


def normalize_planner_output(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize known Luna field names without inventing execution facts."""
    raw = dict(data) if isinstance(data, dict) else {}
    out = dict(raw)
    warnings: list[str] = []
    out["query_status"] = raw.get("query_status", raw.get("clarification_status"))
    if out["query_status"] is None and raw.get("scope") == "NOT_APPLICABLE":
        out["query_status"] = "READY"
    if out["query_status"] is None:
        out["query_status"] = "UNCERTAIN"
    out["needs_clarification"] = bool(raw.get("needs_clarification", raw.get("clarification_required", False)))
    out.setdefault("clarification_question", "")
    if out.get("interaction_type") in {"GREETING", "THANKS", "GOODBYE", "CAPABILITY_QUERY"}:
        out["scope"] = "NOT_APPLICABLE"
        out["query_status"] = "READY"
        out["needs_clarification"] = False
        out["clarification_question"] = ""
        out["intents"] = []
    intents = [] if raw.get("interaction_type") in {"GREETING", "THANKS", "GOODBYE", "CAPABILITY_QUERY"} else (raw.get("intents") if isinstance(raw.get("intents"), list) else [])
    root_anchors = raw.get("anchor_candidates")
    normalized = []
    for index, item in enumerate(intents, 1):
        if not isinstance(item, dict):
            normalized.append(item)
            continue
        intent = dict(item)
        intent["intent_id"] = str(intent.get("intent_id") or "").strip()
        intent["original_query"] = str(intent.get("original_query") or intent.get("original_sub_query") or intent.get("sub_query") or "")
        intent["resolved_query"] = str(intent.get("resolved_query") or intent["original_query"])
        intent["domain"] = intent.get("domain")
        intent["scope"] = intent.get("scope")
        intent["query_status"] = intent.get("query_status", intent.get("clarification_status"))
        if intent["query_status"] is None:
            intent["query_status"] = "NEEDS_CLARIFICATION" if intent.get("needs_clarification") else "UNCERTAIN"
        intent["needs_clarification"] = bool(intent.get("needs_clarification", intent.get("clarification_required", False)))
        intent["clarification_question"] = str(intent.get("clarification_question") or intent.get("clarification") or "")
        anchor_value = intent.get("anchor_candidates")
        if len(intents) == 1 and (anchor_value is None or not any(anchor_value.values()) if isinstance(anchor_value, dict) else anchor_value is None):
            anchor_value = root_anchors
        intent["anchor_candidates"] = _normalize_anchors(anchor_value)
        normalized.append(intent)
    out["intents"] = normalized
    out["normalization_warnings"] = warnings
    return out


def validate_planner_output(data: dict[str, Any]) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if data.get("interaction_type") not in INTERACTION_TYPES:
        errors.append("interaction_type không hợp lệ")
    if data.get("scope") not in SCOPE_STATES:
        errors.append("scope không hợp lệ")
    if data.get("query_status") not in QUERY_STATUS_STATES:
        errors.append("query_status không hợp lệ")
    if not isinstance(data.get("intents"), list):
        errors.append("intents phải là list")
    if data.get("query_status") == "READY" and data.get("needs_clarification") is True:
        errors.append("READY không được needs_clarification=true")
    if data.get("query_status") == "NEEDS_CLARIFICATION" and data.get("needs_clarification") is not True:
        errors.append("NEEDS_CLARIFICATION phải needs_clarification=true")
    if data.get("needs_clarification") and not str(data.get("clarification_question") or "").strip():
        errors.append("needs_clarification cần clarification_question")
    seen_ids: set[str] = set()
    intents = data.get("intents") if isinstance(data.get("intents"), list) else []
    if data.get("interaction_type") not in {"GREETING", "THANKS", "GOODBYE", "CAPABILITY_QUERY"} and not intents and not data.get("needs_clarification") and data.get("pending_action") != "CANCEL_PENDING":
        errors.append("missing_intents")
    for index, intent in enumerate(intents):
        if not isinstance(intent, dict):
            errors.append(f"intent[{index}] phải là object")
            continue
        if not intent.get("intent_id"):
            errors.append(f"intent[{index}] thiếu intent_id")
        intent_id = str(intent.get("intent_id") or "")
        if intent_id in seen_ids:
            errors.append("duplicate_intent_id")
        seen_ids.add(intent_id)
        if intent.get("query_status") == "READY" and intent.get("needs_clarification"):
            errors.append("intent_ready_requires_clarification")
        missing = intent.get("missing_scope")
        if missing is not None and (not isinstance(missing, list) or any(not isinstance(v, str) for v in missing)):
            errors.append("intent_invalid_missing_scope")
        elif intent.get("query_status") == "READY" and any(v.strip() for v in missing or []):
            errors.append("intent_ready_with_missing_scope")
        if intent.get("query_status") == "NEEDS_CLARIFICATION" and not intent.get("needs_clarification"):
            errors.append("intent_clarification_flag_missing")
        if intent.get("needs_clarification") and not str(intent.get("clarification_question") or "").strip():
            errors.append("intent_clarification_question_missing")
        if intent.get("needs_clarification") and not data.get("needs_clarification"):
            errors.append("root_clarification_flag_missing")
        if "scope" not in intent or intent.get("scope") is None:
            errors.append("intent_missing_scope")
        elif intent.get("scope") not in SCOPE_STATES:
            errors.append(f"intent[{index}] scope không hợp lệ")

        if intent.get("query_status") not in QUERY_STATUS_STATES:
            errors.append(f"intent[{index}] query_status không hợp lệ")
        if not isinstance(intent.get("anchor_candidates"), dict):
            errors.append(f"intent[{index}] anchor_candidates phải là object")
        for flag in ("requires_freshness", "requires_relationship_verification", "temporal_constraint_revised"):
            if flag in intent and not isinstance(intent[flag], bool):
                errors.append(f"intent[{index}] {flag} phải là boolean")
        if "retrieval_query" in intent and (not isinstance(intent["retrieval_query"], str) or not intent["retrieval_query"].strip()):
            errors.append(f"intent[{index}] retrieval_query không hợp lệ")
        if intent.get("anchor_scope") not in (None, "context", "document", "provision"):
            errors.append(f"intent[{index}] anchor_scope không hợp lệ")
        if intent.get("temporal_mode") not in (None, "effective_date", "current_status", "as_of_status", "compare_versions", "latest_publication"):
            errors.append(f"intent[{index}] temporal_mode không hợp lệ")
    if data.get("interaction_type") in {"GREETING", "THANKS", "GOODBYE", "CAPABILITY_QUERY"} and (data.get("scope") != "NOT_APPLICABLE" or data.get("intents")):
        errors.append("interaction non-legal phải NOT_APPLICABLE và không có intents")
    return not errors, errors


# Legacy callers can opt into the new normalization explicitly.
normalize_luna_output = normalize_planner_output




def extract_anchors(query: str) -> dict[str, list[str]]:
    q = query or ""
    return {
        "document_numbers": list(dict.fromkeys([m.group(1).upper() for m in RE_DOC_NUMBER.finditer(q)] + [m.group(1) for m in RE_DOC_SHORT.finditer(q)])),
        "document_names": [],
        "articles": list(dict.fromkeys(m.group(1) for m in RE_ARTICLE.finditer(q))),
        "clauses": list(dict.fromkeys(m.group(1) for m in RE_CLAUSE.finditer(q))),
        "points": list(dict.fromkeys(m.group(1).lower() for m in RE_POINT.finditer(q))),
        "dates": [f"{int(d)}/{int(m)}/{y}" for d, m, y in RE_DATE.findall(q)],
    }


def parse_temporal_constraint(query: str) -> dict[str, Any] | None:
    q = query or ""
    for operator, prefix, inclusive, offset in (("BEFORE", r"trước\s+(?:ngày\s+)?", False, -1), ("AFTER", r"sau\s+(?:ngày\s+)?", False, 1), ("FROM", r"(?:từ|kể từ)\s+(?:ngày\s+)?", True, 0), ("AT", r"(?:tại|vào)\s+(?:ngày\s+)?", True, 0)):
        match = re.search(prefix + r"(\d{1,2})/(\d{1,2})/(\d{4})", q, re.I)
        if match:
            try:
                target = date(*map(int, (match.group(3), match.group(2), match.group(1)))) + timedelta(days=offset)
            except ValueError:
                return None
            return {"operator": operator, "raw_date": match.group(0), "normalized_target_date": target.isoformat(), "inclusive": inclusive}
    if re.search(r"(?i)hiện nay|hiện tại|đang áp dụng|hiện hành", q):
        return {"operator": "CURRENT", "raw_date": None, "normalized_target_date": None, "inclusive": True}
    return None


def vb_key(so_hieu: str) -> str:
    return str(so_hieu).replace("/", "_").replace("NĐ-CP", "NĐ_CP")


# Migrated structured understanding utilities (legacy module consolidation).
"""Query Understanding — phân loại ý định + nhóm pháp lý của câu hỏi.

P3 (04/11). **Rule-based (keyword), KHÔNG dùng LLM** — tức thời, miễn phí,
và đủ cho 4 nhóm pháp lý + 5 ý định. (Nếu sau này rule không đủ thì mới
thêm lớp LLM phía trên, chứ không thay thế.)

2 lớp thông tin:

1. **Nhóm pháp lý** → quyết định search dataset nào (giảm nhiễu).
   - `doanh_nghiep` / `thue_gtgt` / `thue_tndn` / `quan_ly_thue`
   - Không khớp gì → `None` = search tất cả (câu OOD).

2. **Ý định** → quyết định nhánh xử lý:
   - `tra_cuu`     : hỏi nội dung quy định
   - `hieu_luc`    : hỏi còn hiệu lực / bãi bỏ chưa  → **luôn** đi đồ thị
   - `so_sanh`     : so sánh 2 văn bản / 2 quy định
   - `time_travel` : hỏi trạng thái tại một mốc thời gian → **luôn** đi đồ thị
   - `chinh_xac`   : có số điều/khoản/điểm rõ → có thể fast-track (KG tất định)

Anchor: các định danh bắt được trong câu hỏi (số hiệu vb, điều, khoản,
điểm) — dùng để tra KG tất định, không cần vector.
"""


import csv
import re
from datetime import date, timedelta
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Anchor: số hiệu văn bản / điều / khoản / điểm
# ---------------------------------------------------------------------------

# "59/2020/QH14", "168/2025/NĐ-CP", "09/2026/QH16"
# (?<!/) : từ chối khi phần "số/năm" nằm trong ngày dd/mm/yyyy
# (vd "23/07/2026" KHÔNG sinh "07/2026").
RE_DOC_NUMBER = re.compile(
    r"\b(?<!/)(\d{1,3}/\d{4}/(?:QH\d{1,2}|NĐ-?CP))\b",
    re.IGNORECASE,
)

# Dạng rút gọn hay gặp: "NĐ 168/2025", "168/2025", "Luật 59/2020".
# Chỉ giữ phần "số/năm" — sẽ khớp registry bằng tiền tố.
# (?<!/) : không nhận "mm/yyyy" của ngày dd/mm/yyyy làm số hiệu vb.
RE_DOC_SHORT = re.compile(
    r"\b(?<!/)(\d{1,3})/(\d{4})\b",
)

# Dạng "Nghị định 168", "Nghị định số 168", "Luật 59" (không kèm /năm)
RE_DOC_TYPE_NUMBER = re.compile(
    r"\b(nghị\s+định|luật|thông\s+tư|nghị\s+quyết|quyết\s+định)\s+(?:số\s+)?(\d{1,4})\b(?!\s*/)",
    re.IGNORECASE,
)

_DOC_TYPE_SUFFIXES: dict[str, tuple[str, ...]] = {
    "nghị định": ("NĐ-CP", "ND-CP", "NĐ", "ND"),
    "luật": ("QH",),
    "thông tư": ("TT",),
    "nghị quyết": ("NQ", "QH", "UBTVQH"),
    "quyết định": ("QĐ", "QD"),
}

# "Điều 100", "điều 5 khoản 3 điểm c" (nhiều biến thể)
RE_ARTICLE = re.compile(r"\bđiều\s*(\d+[a-z]?)\b", re.IGNORECASE)
RE_CLAUSE = re.compile(r"\bkhoản\s*(\d+[a-z]?)\b", re.IGNORECASE)
RE_POINT = re.compile(r"\bđiểm\s*([a-zđ])\b", re.IGNORECASE)

# Ngày trong câu hỏi (dd/mm/yyyy) -> gợi ý time-travel
RE_DATE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")


@dataclass
class Anchors:
    """Định danh bắt được từ câu hỏi."""

    doc_numbers: list[str] = field(default_factory=list)
    articles: list[str] = field(default_factory=list)
    clauses: list[str] = field(default_factory=list)
    points: list[str] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)

    @property
    def has_provision(self) -> bool:
        """Có trỏ được tới điều/khoản/điểm không."""
        return bool(self.articles or self.clauses or self.points)

    @property
    def has_doc(self) -> bool:
        return bool(self.doc_numbers)

    def __bool__(self) -> bool:
        return bool(
            self.doc_numbers
            or self.articles
            or self.clauses
            or self.points
            or self.dates
        )


def extract_structured_anchors(query: str) -> Anchors:
    """Bắt định danh (số hiệu vb / điều / khoản / điểm / ngày) trong câu hỏi."""
    q = query or ""
    a = Anchors()

    a.doc_numbers = [m.group(1).upper() for m in RE_DOC_NUMBER.finditer(q)]
    a.articles = [m.group(1) for m in RE_ARTICLE.finditer(q)]
    a.clauses = [m.group(1) for m in RE_CLAUSE.finditer(q)]
    a.points = [m.group(1).lower() for m in RE_POINT.finditer(q)]
    a.dates = [
        f"{int(d)}/{int(m)}/{y}"
        for d, m, y in RE_DATE.findall(q)
    ]
    return a


def parse_structured_temporal_constraint(query: str) -> dict[str, object] | None:
    """Parse explicit legal-time language into an inclusive ISO target date."""
    q = query or ""
    has_legal_scope = bool(
        extract_structured_anchors(q).has_doc
        or extract_structured_anchors(q).has_provision
        or re.search(
            r"(?i)quy định|văn bản|pháp luật|luật|nghị định|điều khoản|"
            r"hiệu lực|áp dụng|sửa đổi|bổ sung|bãi bỏ|thay thế|đăng ký doanh nghiệp|thuế",
            q,
        )
    )
    if not has_legal_scope:
        return None
    patterns = (
        ("UNTIL", r"\bđến\s+trước\s+(?:ngày\s+)?", False, -1),
        ("BEFORE", r"\btrước\s+(?:ngày\s+)?", False, -1),
        ("AFTER", r"\bsau\s+(?:ngày\s+)?", False, 1),
        ("FROM", r"\b(?:từ|kể\s+từ)\s+(?:ngày\s+)?", True, 0),
        ("UNTIL", r"\bđến\s+(?:hết\s+)?(?:ngày\s+)?", True, 0),
        ("AT", r"\b(?:tại|vào)\s+(?:thời\s+điểm\s+|ngày\s+)?", True, 0),
        ("UNTIL", r"\btính\s+đến\s+(?:ngày\s+)?", True, 0),
    )
    for operator, prefix, inclusive, offset in patterns:
        match = re.search(prefix + r"(\d{1,2})/(\d{1,2})/(\d{4})", q, re.I)
        if not match:
            continue
        day, month, year = map(int, match.groups())
        try:
            raw = date(year, month, day)
            target = raw + timedelta(days=offset)
        except ValueError:
            return None
        return {
            "operator": operator,
            "raw_date": match.group(0),
            "temporal_expression": match.group(0),
            "normalized_target_date": target.isoformat(),
            "inclusive": inclusive,
            "temporal_constraint_source": "query_understanding",
        }
    current = re.search(
        r"(?i)hi\u1ec7n\s+nay|hi\u1ec7n\s+t\u1ea1i|\u0111ang\s+\u00e1p\s+d\u1ee5ng|hi\u1ec7n\s+h\u00e0nh",
        q,
    )
    if current:
        return {
            "operator": "CURRENT",
            "raw_date": None,
            "temporal_expression": current.group(0),
            "normalized_target_date": None,
            "inclusive": True,
            "temporal_constraint_source": "query_understanding",
        }
    return None


def resolve_doc_candidates_from_registry(
    query: str, registry_keys: list[str] | tuple[str, ...] | set[str] | None = None
) -> tuple[list[str], list[str]]:
    """Tra cặp (loại văn bản, số) như 'Nghị định (số) 168' trên registry.

    Trả về `(unique_resolved, ambiguous_candidates)`.
    Chỉ khi khớp DUY NHẤT 1 văn bản trong registry mới gán vào `unique_resolved`;
    nếu có nhiều văn bản cùng số khác năm thì trả về trong `ambiguous_candidates`.
    """
    keys = (
        list(registry_keys)
        if registry_keys is not None
        else list(_load_registry_prefixes().values())
    )
    if not keys or not query:
        return [], []

    unique_resolved: list[str] = []
    ambiguous: list[str] = []
    for doc_type, num in RE_DOC_TYPE_NUMBER.findall(query):
        dtype = re.sub(r"\s+", " ", doc_type.lower()).strip()
        suffixes = _DOC_TYPE_SUFFIXES.get(dtype, ())
        num_norm = num.lstrip("0") or num
        matches: list[str] = []
        for so_hieu in keys:
            parts = str(so_hieu).split("/")
            if len(parts) < 2:
                continue
            lead_norm = parts[0].strip().lstrip("0") or parts[0].strip()
            if lead_norm != num_norm:
                continue
            tail = parts[2].upper() if len(parts) >= 3 else ""
            if suffixes and tail and not any(tail.startswith(s) for s in suffixes):
                continue
            if so_hieu not in matches:
                matches.append(str(so_hieu))
        if len(matches) == 1:
            if matches[0] not in unique_resolved:
                unique_resolved.append(matches[0])
        elif len(matches) > 1:
            for m in matches:
                if m not in ambiguous:
                    ambiguous.append(m)
    return unique_resolved, ambiguous


def resolve_explicit_doc_numbers(query: str) -> tuple[list[str], list[str]]:
    """Trả `(resolved_docs, ambiguous_docs)` chỉ từ định danh văn bản tường minh.

    Không suy đoán từ alias chủ đề ('thuế GTGT' -> 48/2024). Dùng cho planner
    fast-path để phân biệt văn bản nêu rõ với câu chỉ nhắc lĩnh vực.
    """
    found = [m.group(1).upper() for m in RE_DOC_NUMBER.finditer(query or "")]
    registry = _load_registry_prefixes()
    short_out: list[str] = []
    for num, year in RE_DOC_SHORT.findall(query or ""):
        match = registry.get(f"{num}/{year}")
        if match and match not in short_out:
            short_out.append(match)
    type_num_out, ambiguous = resolve_doc_candidates_from_registry(
        query or "", list(registry.values())
    )
    resolved = list(dict.fromkeys(found + short_out + type_num_out))
    return resolved, ambiguous


def resolve_doc_numbers(query: str) -> list[str]:
    """Số hiệu vb trong câu hỏi, đã chuẩn hoá về dạng registry.

    "168/2025/NĐ-CP" -> ["168/2025/NĐ-CP"]
    "NĐ 168/2025"    -> ["168/2025/NĐ-CP"]   (tra registry)
    "Nghị định 168"  -> ["168/2025/NĐ-CP"]   (tra registry theo loại+số)
    "Luật 59/2020"   -> ["59/2020/QH14"]      (tra registry)
    "Luật Doanh nghiệp 2020" -> ["59/2020/QH14"] (bản alias tên->số hiệu)

    Alias: khớp theo dạng KHÔNG DẤU + lowercase (không cần liệt kê từng
    biến thể có dấu/không dấu). Nếu 2 alias khác nhau trỏ 2 văn bản
    khác -> MÂU THUẪN -> trả [] (không đoán, để skill hỏi lại).
    """
    found = [m.group(1).upper() for m in RE_DOC_NUMBER.finditer(query)]

    # Dạng rút gọn: tra registry theo tiền tố "số/năm"
    registry = _load_registry_prefixes()
    short_out: list[str] = []
    for num, year in RE_DOC_SHORT.findall(query or ""):
        key = f"{num}/{year}"
        match = registry.get(key)
        if match and match not in short_out:
            short_out.append(match)

    # Dạng "(loại văn bản) (số) <N>" không kèm /năm: khớp duy nhất trên registry
    type_num_out, _ = resolve_doc_candidates_from_registry(query, list(registry.values()))

    # Tên thông thường ("Luật Doanh nghiệp", "thuế GTGT"...) -> alias
    alias_out = _resolve_doc_aliases(query)

    # Gộp các nguồn; ưu tiên số hiệu tường minh trước alias.
    out = list(dict.fromkeys(found + short_out + type_num_out + alias_out))
    return out


# ---------------------------------------------------------------------------
# Alias tên văn bản -> số hiệu (bảng JSON, khớp dạng không dấu)
# ---------------------------------------------------------------------------

_DOC_ALIASES: dict[str, str] | None = None


def _load_doc_aliases() -> dict[str, str]:
    """{ 'luat doanh nghiep': '59/2020/QH14', ... } từ JSON.

    Chỉ đọc 1 lần. File thiếu/hoại -> {} (không chết — degrade an toàn).
    """
    global _DOC_ALIASES
    if _DOC_ALIASES is not None:
        return _DOC_ALIASES
    out: dict[str, str] = {}
    path = Path(__file__).resolve().parents[2] / "data" / "doc_name_aliases.json"
    if path.exists():
        import json as _json

        try:
            raw = _json.loads(path.read_text(encoding="utf-8"))
            for k, v in raw.items():
                out[str(k).strip().lower()] = str(v).strip()
        except Exception:
            out = {}
    _DOC_ALIASES = out
    return out


def _strip_accents_local(text: str) -> str:
    """Bỏ dấu tiếng Việt (stdlib-only, không cần underthesea)."""
    import unicodedata

    decomposed = unicodedata.normalize("NFD", text or "")
    return "".join(
        ch for ch in decomposed if unicodedata.category(ch) != "Mn"
    ).replace("đ", "d").replace("Đ", "D")


def _resolve_doc_aliases(query: str) -> list[str]:
    """Khớp alias tên văn bản (không dấu) trong câu hỏi -> số hiệu.

    2 alias khác nhau trỏ 2 văn bản khác nhau trong cùng câu ->
    trả [] (mâu thuẫn, để skill hỏi lại) — không đoán bừa.
    """
    aliases = _load_doc_aliases()
    if not aliases:
        return []
    haystack = _strip_accents_local(query).lower()
    hits: set[str] = set()
    for alias, target in aliases.items():
        if alias and alias in haystack:
            hits.add(target)
    return [] if len(hits) > 1 else sorted(hits)


_REGISTRY_PREFIXES: dict[str, str] | None = None


def _load_registry_prefixes() -> dict[str, str]:
    """{ '168/2025': '168/2025/NĐ-CP', ... } từ DocumentRegistry.csv."""
    global _REGISTRY_PREFIXES
    if _REGISTRY_PREFIXES is not None:
        return _REGISTRY_PREFIXES

    out: dict[str, str] = {}
    csv_path = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "metadata"
        / "DocumentRegistry.csv"
    )
    if csv_path.exists():
        with csv_path.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                so_hieu = (row.get("so_hieu") or "").strip()
                if not so_hieu:
                    continue
                num_year = "/".join(so_hieu.split("/")[:2])
                out.setdefault(num_year, so_hieu)
    _REGISTRY_PREFIXES = out
    return out


# ---------------------------------------------------------------------------
# Nhóm pháp lý (dataset)
# ---------------------------------------------------------------------------

# Thứ tự quan trọng: dataset cụ thể hơn phải được check trước. Ví dụ
# "thuế TNDN" chứa từ khóa "thuế" chung -> phải match TNDN trước GTGT.
LEGAL_GROUP_KEYWORDS: dict[str, tuple[str, ...]] = {
    "thue_tndn": (
        "tndn", "thu nhập doanh nghiệp", "thu nhập doanh nghiệp",
        "lợi nhuận trước thuế", "an sinh kinh tế", "chi phí được trừ",
        "giải trừ", "lập báo cáo thuế", "nộp thuế tndn",
    ),
    "thue_gtgt": (
        "gtgt", "giá trị gia tăng", "hàng hóa dịch vụ", "mua bán",
        "xuất khẩu", "nhập khẩu", "hóa đơn", "hàng hóa tự sản xuất",
    ),
    "quan_ly_thue": (
        "quản lý thuế", "chuyển giá", "truy thu", "miễn giảm thuế",
        "miễn thuế", "giảm thuế", "kê khai thuế", "cơ quan thuế",
        "chế tộ thuế", "tiền chậm nộp",
    ),
    "doanh_nghiep": (
        "doanh nghiệp", "hộ kinh doanh", "công ty", "vốn điều lệ",
        "đăng ký doanh nghiệp", "người đại diện", "chủ tịch hội đồng",
        "thành viên công ty", "giấy chứng nhận đăng ký doanh nghiệp",
        "thủ tục đăng ký", "điều lệ",
    ),
}


def detect_legal_group(query: str) -> str | None:
    """Đoán nhóm pháp lý của câu hỏi (dataset để search).

    2 nguồn, nguồn mạnh hơn thắng:
    1. **Văn bản được nhắc tới** -> lấy `dataset` trong registry
       (vd "NĐ 168/2025" -> doanh_nghiep). Chính xác nhất.
    2. **Keyword trong câu** -> điểm theo nhóm (fallback).

    Trả `None` nếu không khớp gì -> search toàn bộ (câu OOD).
    """
    # 1. Văn bản được nhắc tới
    for so_hieu in resolve_doc_numbers(query):
        group = _registry_dataset(so_hieu)
        if group:
            return group

    # 2. Keyword
    q = (query or "").lower()
    hits: list[tuple[int, str]] = []
    for group, keys in LEGAL_GROUP_KEYWORDS.items():
        score = sum(1 for k in keys if k in q)
        if score:
            hits.append((score, group))
    if not hits:
        return None
    return max(hits)[1]


_REGISTRY_DATASETS: dict[str, str] | None = None


def _registry_dataset(so_hieu: str) -> str | None:
    """Dataset của 1 văn bản (từ registry)."""
    global _REGISTRY_DATASETS
    if _REGISTRY_DATASETS is None:
        _REGISTRY_DATASETS = {}
        csv_path = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "metadata"
            / "DocumentRegistry.csv"
        )
        if csv_path.exists():
            with csv_path.open(encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    sh = (row.get("so_hieu") or "").strip()
                    ds = (row.get("dataset") or "").strip()
                    if sh and ds:
                        _REGISTRY_DATASETS[sh] = ds.split(";")[0].strip()
    return _REGISTRY_DATASETS.get(so_hieu)


# ---------------------------------------------------------------------------
# Ý định
# ---------------------------------------------------------------------------

INTENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "hieu_luc": (
        "hiệu lực", "còn hiệu lực", "mất hiệu lực", "hết hiệu lực",
        "bãi bỏ", "bãi bỏ chưa", "ngừng hiệu lực", "còn áp dụng",
        "còn dùng được không", "áp dụng từ",
    ),
    "time_travel": (
        "tại thời điểm", "vào thời điểm", "tính đến", "tính đến ngày",
        "thời điểm nào", "khi nào thì", "trước ngày", "sau ngày",
        "tại ngày", "vào ngày",
    ),
    "so_sanh": (
        "so sánh", "khác nhau", "khác gì", "giống nhau", "đối chiếu",
        "với ... của", "so với",
    ),
    "chinh_xac": (
        "quy định tại", "theo điều", "căn cứ", "xem điều", "mở điều",
        "trích điều", "nội dung điều", "điều ... khoản",
    ),
}

INTENT_TRA_CUU = "tra_cuu"
INTENT_HIEU_LUC = "hieu_luc"
INTENT_TIME_TRAVEL = "time_travel"
INTENT_SO_SANH = "so_sanh"
INTENT_CHINH_XAC = "chinh_xac"

# Từ khóa cho biết câu hỏi đang hỏi về **QUAN HỆ** giữa văn bản
# (ai sửa ai, còn hiệu lực không, văn bản nào hướng dẫn) chứ không
# phải hỏi **NỘI DUNG** quy định.
#
# Vì sao cần (P7 X1): câu quan hệ có cosine FAISS RẤT THẤP (~0.0) vì
# text nội dung provision không khớp ngữ nghĩa với câu hỏi quan hệ.
# Nếu áp ngưỡng cosine 0.70 cho fast-track thì câu quan hệ KHÔNG BAO
# GIỜ fast-track -> rơi vào vector -> kéo nhầm văn bản khác vào
# evidence. Câu quan hệ phải đi thẳng đồ thị (0 embedding).
#
# Đồng bộ với `GraphitiBridge.RELATION_KEYWORDS` (loại quan hệ pháp lý).
RELATION_QUERY_KEYWORDS: tuple[str, ...] = (
    "sửa đổi", "sửa", "bổ sung", "bãi bỏ", "thay thế",
    "hiệu lực", "hướng dẫn", "được hướng dẫn",
    "còn áp dụng", "mất hiệu lực",
)


def is_relation_query(query: str) -> bool:
    """Câu hỏi này hỏi về QUAN HỆ giữa văn bản không?

    True -> nên tra đồ thị (Cypher/Graphiti), không cần vector.
    """
    q = (query or "").lower()
    return any(k in q for k in RELATION_QUERY_KEYWORDS)


# "Điều 100" -> `chinh_xac` kèm anchor đầy đủ
# Thứ tự ưu tiên. `time_travel` đứng trước `hieu_luc` vì câu có MỐC THỜI
# GIAN cụ thể ("tại thời điểm 01/09/2025 ... còn hiệu lực không?") là
# time-travel query (cần truy vấn theo as_of_date) — đó là ý định chính
# xác hơn "hỏi hiệu lực" chung chung.
INTENT_PRIORITY = (
    "time_travel",
    "hieu_luc",
    "so_sanh",
    "chinh_xac",
)


def detect_intent(query: str, anchors: Anchors | None = None) -> str:
    """Đoán ý định của câu hỏi.

    Thứ tự ưu tiên: `hieu_luc` > `time_travel` > `so_sanh` > `chinh_xac`
    > `tra_cuu`. Vì hỏi "còn hiệu lực không" cũng có thể chứa "điều 5",
    nhưng ý định thật là hỏi hiệu lực.
    """
    a = anchors if anchors is not None else extract_structured_anchors(query)
    q = (query or "").lower()

    if parse_structured_temporal_constraint(query):
        return "time_travel"

    for intent in INTENT_PRIORITY:
        keys = INTENT_KEYWORDS.get(intent)
        if keys and any(k in q for k in keys):
            # `chinh_xac` chỉ hợp lệ khi có anchor điều/khoản/điểm thật.
            if intent == "chinh_xac" and not a.has_provision:
                continue
            return intent

    # Không có từ khóa nào nhưng có anchor đầy đủ (vd "Điều 100 NĐ 168")
    # -> vẫn là tra cứu chính xác, có thể fast-track.
    if a.has_provision:
        return "chinh_xac"
    return INTENT_TRA_CUU


# ---------------------------------------------------------------------------
# Kết quả tổng hợp
# ---------------------------------------------------------------------------
@dataclass
class QueryUnderstanding:
    """Kết quả phân tích câu hỏi đầu vào."""

    query: str
    legal_group: str | None = None   # dataset để search (None = tất cả)
    intent: str = INTENT_TRA_CUU
    anchors: Anchors = field(default_factory=Anchors)

    @property
    def needs_graph(self) -> bool:
        """Ý định nào BẮT BUỘC phải đi đồ thị (vector không biết thời gian)."""
        return self.intent in ("hieu_luc", "time_travel", "so_sanh")

    @property
    def can_fast_track(self) -> bool:
        """Có thể tra KG tất định (không cần vector) không."""
        return self.intent == "chinh_xac" and self.anchors.has_provision

    @property
    def is_relation(self) -> bool:
        """Câu hỏi đang hỏi về QUAN HỆ giữa văn bản (sửa/bãi bỏ/hiệu lực).

        Loại câu này phải đi đồ thị, KHÔNG được dùng ngưỡng cosine FAISS
        để quyết định fast-track (cosine luôn thấp ~0.0 -> nếu áp ngưỡng
        thì fast-track không bao giờ bật -> rơi vào vector -> nhiễu).
        """
        return self.needs_graph or is_relation_query(self.query)

    @property
    def should_ask_web(self) -> bool:
        """Có cần hỏi user làm rõ không (thiếu nhóm PL + thiếu anchor)."""
        return not self.anchors.has_provision

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "legal_group": self.legal_group,
            "intent": self.intent,
            "anchors": {
                "doc_numbers": self.anchors.doc_numbers,
                "articles": self.anchors.articles,
                "clauses": self.anchors.clauses,
                "points": self.anchors.points,
                "dates": self.anchors.dates,
            },
            "needs_graph": self.needs_graph,
            "can_fast_track": self.can_fast_track,
            "is_relation": self.is_relation,
            "should_ask_web": self.should_ask_web,
        }


def understand(query: str) -> QueryUnderstanding:
    """Phân tích 1 câu hỏi: nhóm pháp lý + ý định + anchor."""
    anchors = extract_structured_anchors(query)
    # Số hiệu vb dạng rút gọn ("NĐ 168/2025") -> chuẩn hoá bằng registry.
    full_docs = resolve_doc_numbers(query)
    anchors.doc_numbers = (
        full_docs
        if full_docs
        else anchors.doc_numbers
    )
    return QueryUnderstanding(
        query=query,
        legal_group=detect_legal_group(query),
        intent=detect_intent(query, anchors),
        anchors=anchors,
    )


__all__ = [
    "SCOPE_STATES",
    "INTERACTION_TYPES",
    "CLARITY_STATES",
    "LEGAL_GROUPS",
    "load_planner_prompt",
    "build_planner_prompt",
    "parse_planner_output",
    "validate_planner_output",
    "extract_anchors",
    "parse_temporal_constraint",
    "vb_key",
    "Anchors",
    "extract_structured_anchors",
    "parse_structured_temporal_constraint",
    "resolve_doc_candidates_from_registry",
    "resolve_explicit_doc_numbers",
    "resolve_doc_numbers",
    "_registry_dataset",
]
