"""QueryDecomposer (P7) — xử lý câu hỏi NHIỀU Ý bằng gap-filling & Triage 3 trạng thái.

Triết lý (không "cắt N ý" cố định — con số trần chỉ là NGÂN SÁCH CHI
PHÍ, không phải số ý):

    Câu hỏi (đơn hoặc nhiều ý bất kỳ: 2, 3, 4, 5...)
       │
       ├─ [1] TRIAGE & PLAN (QueryDecomposer.plan):
       │      Phân tách và gán 1 trong 3 trạng thái cho từng ý:
       │      - IN_DOMAIN_CLEAR
       │      - IN_DOMAIN_NEEDS_CLARIFICATION (+ tự tra KgAccess nếu thiếu số hiệu cho Điều/Khoản)
       │      - OUT_OF_DOMAIN (ép needs_clarification = False, options = [])
       │
       ├─ [2] Qwen kiểm tra ĐỘ PHỦ: câu gồm các ý A,B,C... — ý nào
       │      CHƯA có căn cứ trong evidence hiện có?
       │
       └─ [3] LẤP: với MỖI ý thiếu -> chạy pipeline lại -> gộp evidence.
              Lặp [2]-[3] trong NGÂN SÁCH (max vòng / trần evidence /
              thời gian). Hết ý thiếu hoặc hết ngân sách -> dừng.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from retrieval.QueryUnderstanding import (
    detect_legal_group,
    extract_anchors,
    parse_temporal_constraint,
    resolve_explicit_doc_numbers,
)

try:
    from retrieval.QueryRefiner import parse_refiner_json
except ImportError:
    from QueryRefiner import parse_refiner_json  # type: ignore

try:
    from .prompts import build_clarification_prompt, build_triage_plan_prompt
except ImportError:
    from prompts import build_clarification_prompt, build_triage_plan_prompt  # type: ignore


# ---------------------------------------------------------------------------
# Ngưỡng / trần NGÂN SÁCH (chi phí, KHÔNG phải "số ý tối đa")
# ---------------------------------------------------------------------------
MAX_ROUNDS = 3          # số vòng lấp-trong tối đa
MAX_EVIDENCE = 30       # trần evidence gộp (trần token cho prompt)
MIN_MULTI_SIGNALS = 2

# Trạng thái kết luận cuối của từng intent
VERDICT_COVERED = "COVERED"
VERDICT_OOD = "OOD"
VERDICT_INSUFFICIENT = "INSUFFICIENT"
VERDICT_FAILED = "FAILED"

# Trạng thái Triage hợp nhất trước khi truy xuất
TRIAGE_IN_DOMAIN_CLEAR = "IN_DOMAIN_CLEAR"
TRIAGE_IN_DOMAIN_NEEDS_CLARIFICATION = "IN_DOMAIN_NEEDS_CLARIFICATION"
TRIAGE_OUT_OF_DOMAIN = "OUT_OF_DOMAIN"


def _normalize_doc_prefixes(so_hieu: str) -> list[str]:
    raw = str(so_hieu or "").strip()
    if not raw:
        return []
    base = re.sub(r"[^0-9A-Za-zÀ-ỹĐđ]+", "_", raw).strip("_")
    ascii_d = base.replace("Đ", "D").replace("đ", "d")
    return list(dict.fromkeys([base, ascii_d]))


# Tín hiệu "nhiều ý" — dùng để LỌC RẺ (không quyết N).
_MULTI_INTENT_PATTERNS = [
    r"(và|cũng|cùng|thêm|ngoài ra|đồng thời|cùng với|cũng như)\s",
    r"(\bA\b|\bB\b|\bC\b)\s*(và|/|,)",
    r"điều\s+\d+",
    r"(quy định|bao nhiêu|thế nào|khi nào|ai|đăng ký|nộp|phạt|mức|thời hạn|hiệu lực)",
    r"\d\)\s*.{0,40}\d\)",
]

# Prompt kiểm tra độ phủ (cho Qwen local).
_COVERAGE_SYSTEM = """\
Bạn là trợ lý pháp lý Việt Nam. Đọc CÂU HỎI của người dùng và DANH SÁCH
CĂN CỨ đã tìm được. Nhiệm vụ: tách câu hỏi thành các "ý con" (mỗi ý là
một thứ cần trả lời riêng), rồi chỉ ra ý nào CHƯA có căn cứ khớp.

Trả về DUY NHẤT 1 JSON hợp lệ:
{
  "intents": ["ý con 1 (ngắn)", "ý con 2", ...],
  "uncovered": ["ý nào còn thiếu căn cứ", ...],
  "clarify": null,
  "confidence": 0.0
}

NGUYÊN TẮC:
- "uncovered" RỖNG nếu mọi ý con đều đã có căn cứ.
- Chỉ liệt kê ý CON RIÊNG BIỆT; ý trùng/ăn nhau thì hợp nhất, không
  lặp lại. Không bịa ý không có trong câu hỏi.
- "clarify": nếu có ý con KHÔNG tra đúng được vì thiếu thông tin (vd
  "điều 4 của văn bản nào?"), cho MỘT câu hỏi gộp duy nhất để hỏi lại
  người dùng (liệt kê các ý thiếu trong 1 câu). Nếu mọi ý đủ thông tin
  để tra, để "clarify" = null.
"""

# Prompt "vẽ lại ý con" (rewriter)
_REWRITER_SYSTEM = """\
Bạn là trợ lý pháp lý Việt Nam. Bạn nhận MỘT "ý con" trong câu hỏi pháp
lý và BỐI CẢNH (câu hỏi gốc + các căn cứ đã tìm được). Nhiệm vụ: viết lại
"ý con" thành một CÂU TRA CỨU PHÁP LÝ rõ ràng hơn, đủ ngữ cảnh để tìm
đúng điều/khoản.

NGUYÊN TẮC (bắt buộc):
- CHỈ làm RÕ HƠN. TUYỆT ĐỐI KHÔNG bịa: không thêm quy định, không thêm
  số hiệu văn bản, không đoán loại văn bản.
- Số hiệu / loại văn bản chỉ được dùng nếu NÓ CÓ ĐÚNG trong bối cảnh,
  và phải viết ĐÚNG NGUYÊN VĂN như trong bối cảnh (vd bối cảnh ghi
  "108/2025/QH15" thì viết "108/2025/QH15", không tự đổi thành
  "Thông tư 15/2025/TT-BTC" hay bỏ "QH15").
- Nếu bối cảnh KHÔNG nêu rõ văn bản -> viết câu cho rõ hơn theo cách
  diễn đạt tự nhiên, KHÔNG chèn số hiệu.
- Giữ nguyên ý nghĩa của ý con, chỉ bổ sung từ khoá giúp tìm đúng.
- Trả DUY NHẤT 1 câu tra (câu văn, không giải thích, không JSON).
"""


def build_rewriter_prompt(sub_query: str, context: str) -> str:
    """Dựng prompt "vẽ lại ý con" -> câu tra đủ ngữ cảnh."""
    return "\n".join(
        [
            _REWRITER_SYSTEM,
            "",
            "=== BỐI CẢNH ===",
            (context or "").strip() or "(không có)",
            "",
            "=== Ý CON CẦN VIẾT LẠI ===",
            (sub_query or "").strip(),
            "",
            "=== Câu tra mới ===",
        ]
    )


def default_sub_query_rewriter(llm: Any) -> Callable[[str, str], str]:
    """Trả rewriter `(ý con, bối cảnh) -> câu tra` dùng LLM."""

    def _rewrite(sub: str, context: str) -> str:
        if llm is None or getattr(llm, "name", None) == "none":
            return sub
        try:
            _sp = getattr(llm, "set_purpose", None)
            if _sp:
                _sp("sub_query_rewrite")
            out = llm.complete(build_rewriter_prompt(sub, context))
        except Exception:
            return sub
        out = (out or "").strip().strip('"')
        out = out.splitlines()[0].strip() if out else ""
        return out or sub

    return _rewrite


def is_multi_intent(question: str) -> bool:
    """[1] Lọc RẺ: câu này có "tín hiệu đa ý" đáng kiểm tra không."""
    q = (question or "").strip()
    hits = 0
    n_joins = len(re.findall(r"(?:\bvà\b|\bcũng\b|\bcùng\b|\bthêm\b|ngoài ra|đồng thời)", q, re.I))
    if n_joins >= 2:
        hits += 1
    n_articles = len(re.findall(r"điều\s+\d+", q, re.I))
    if n_articles >= 2:
        hits += 2
    if re.search(r";\s*(?:nếu|đồng thời|và|sau đó|trong trường hợp)\b", q, re.I):
        hits += 2
    if re.search(
        r"trước\s+(?:ngày\s+)?\d{1,2}/\d{1,2}/\d{4}.*?\b(?:và|;).*?"
        r"\b(?:từ|kể từ|sau)\s+(?:ngày\s+)?\d{1,2}/\d{1,2}/\d{4}",
        q, re.I | re.S,
    ):
        hits += 2
    n_docs = len({
        m.group(1).upper()
        for m in re.finditer(
            r"\b(?<!/)(\d{1,3}/\d{4})(?:/(?:QH\d{1,2}|NĐ-?CP))?", q, re.I
        )
    })
    if n_docs >= 2:
        hits += 2
    verbs = re.findall(
        r"(quy định|bao nhiêu|thế nào|khi nào|đăng ký|nộp|phạt|hiệu lực|mức thuế|mức|điều kiện|giảm|thuế|đối tượng|trách nhiệm)",
        q, re.I,
    )
    if len(set(v.lower() for v in verbs)) >= 2:
        hits += 1
    if n_joins >= 1 and len(set(v.lower() for v in verbs)) >= 2:
        hits += 1
    last_join = q.rfind("và")
    if last_join != -1:
        tail = q[last_join + 2:]
        if re.search(r"\b(không|ai|se|bao nhiêu|thế nào|khi nào)\b", tail, re.I):
            hits += 1
    if re.search(r"\d\)\s*.{0,40}\d\)", q, re.S):
        hits += 1
    if hits >= MIN_MULTI_SIGNALS:
        return True
    return False


def format_intent_clarifications(intents: list[dict[str, Any]]) -> str:
    """Present independent per-intent questions together in one user turn."""
    pending = [
        item for item in intents
        if item.get("needs_clarification") and str(item.get("clarification") or "").strip()
    ]
    if len(pending) == 1:
        return str(pending[0]["clarification"]).strip()
    return "\n".join(
        f"{index}) {str(item['clarification']).strip()}"
        for index, item in enumerate(pending, start=1)
    )


def parse_intent_clarification_answers(
    pending_intent_ids: list[str], user_answer: str
) -> dict[str, str]:
    """Map numbered one-turn answers to pending intents without guessing."""
    ids = [str(item) for item in pending_intent_ids if str(item)]
    answer = str(user_answer or "").strip()
    if not ids or not answer:
        return {}
    if len(ids) == 1:
        return {ids[0]: answer}

    parsed: dict[int, list[str]] = {}
    current: int | None = None
    normalized = answer
    if "\n" not in answer and ";" in answer and re.search(r"(?:^|;\s*)(?:Câu\s+)?\d+(?:/\d+)?\s*[).:]", answer, re.I):
        normalized = re.sub(r"\s*;\s*(?=(?:Câu\s+)?\d+(?:/\d+)?\s*[).:])", "\n", answer, flags=re.I)
    for line in normalized.splitlines():
        match = re.match(r"^\s*(?:Câu\s+)?(\d+)(?:/\d+)?[.):]\s*(.*)$", line, re.I)
        if match:
            current = int(match.group(1))
            parsed.setdefault(current, []).append(match.group(2).strip())
        elif current is not None and line.strip():
            parsed[current].append(line.strip())
    return {
        ids[number - 1]: text
        for number, parts in parsed.items()
        if 1 <= number <= len(ids) and (text := "\n".join(parts).strip())
    }


def coverage_prompt(question: str, evidence_lines: list[str]) -> str:
    """[2] Dựng prompt kiểm tra độ phủ."""
    ev = "\n".join(f"- {ln}" for ln in evidence_lines) or "- (chưa có)"
    return "\n".join(
        [
            _COVERAGE_SYSTEM,
            "",
            "=== CÂU HỎI ===",
            question.strip(),
            "",
            "=== CĂN CỨ ĐÃ TÌM ĐƯỢC ===",
            ev,
            "",
            "=== JSON ===",
        ]
    )


def _parse_coverage(raw: str) -> dict[str, Any] | None:
    return parse_refiner_json(raw)


class QueryDecomposer:
    """Gap-filling & Triage 3 trạng thái cho câu đơn và câu nhiều ý."""

    def __init__(
        self,
        llm: Any | None = None,
        max_rounds: int = MAX_ROUNDS,
        clarify_question: str = "",
        sub_query_rewriter: Callable[[str, str], str] | None = None,
        kg: Any | None = None,
    ) -> None:
        self.llm = llm
        self.max_rounds = max_rounds
        self.clarify_question = clarify_question
        self.sub_query_rewriter = sub_query_rewriter
        self._kg = kg

    def _get_kg(self) -> Any | None:
        if self._kg is not None:
            return self._kg
        for mod_path in ("agents.KgAccess", "KgAccess", "graph.kg.access", "graph.kg"):
            try:
                mod = __import__(mod_path, fromlist=["KgAccess"])
                kg_cls = getattr(mod, "KgAccess", None)
                if callable(kg_cls):
                    try:
                        self._kg = kg_cls(use_neo4j=False)
                    except TypeError:
                        self._kg = kg_cls()
                    return self._kg
            except Exception:
                continue
        return None

    def _lookup_docs_with_article(
        self, articles: list[str], clauses: list[str] | None = None
    ) -> list[str]:
        """Tra nhanh danh sách văn bản trong KgAccess/Registry có chứa Điều/Khoản."""
        if not articles:
            return []
        target_art = str(articles[0]).strip()
        target_clause = str(clauses[0]).strip() if clauses else ""
        if not target_art:
            return []

        kg = self._get_kg()
        registry_fn = getattr(kg, "registry", None) if kg is not None else None
        if callable(registry_fn):
            try:
                registry = registry_fn() or {}
            except Exception:
                registry = {}
        else:
            try:
                from graph.kg.loader import load_registry
                registry = load_registry()
            except Exception:
                registry = {}

        if kg is None:
            return []

        finder = getattr(kg, "find_documents_by_article", None)
        if callable(finder):
            try:
                found = finder(target_art) or []
                return [str(x).strip() for x in found if str(x).strip()][:5]
            except Exception:
                pass

        all_nodes_fn = getattr(kg, "all_nodes", None)
        if callable(all_nodes_fn):
            try:
                nodes_container = all_nodes_fn()
            except Exception:
                nodes_container = None
        else:
            nodes_container = (
                getattr(kg, "nodes", None)
                or getattr(getattr(kg, "graph", None), "nodes", None)
                or getattr(getattr(kg, "_graph", None), "nodes", None)
            )
        get_node = getattr(kg, "get_node", None)

        def _node_exists(node_id: str) -> bool:
            if nodes_container is not None and node_id in nodes_container:
                return True
            if callable(get_node):
                try:
                    return get_node(node_id) is not None
                except Exception:
                    return False
            return False

        matched: list[str] = []
        for so_hieu, meta in registry.items():
            prefixes = _normalize_doc_prefixes(so_hieu)
            hit = False
            for prefix in prefixes:
                art_node = f"{prefix}_D{target_art}"
                clause_node = f"{art_node}_K{target_clause}" if target_clause else ""
                if (clause_node and _node_exists(clause_node)) or _node_exists(art_node):
                    hit = True
                    break
                if nodes_container is not None and any(
                    str(nid).startswith(f"{art_node}_") for nid in nodes_container
                ):
                    hit = True
                    break
            if hit:
                ten = str(meta.get("ten_van_ban") or meta.get("nhom_pl") or "").strip()
                label = f"{so_hieu} – {ten}" if ten and so_hieu not in ten else (ten or so_hieu)
                matched.append(label)

        return matched[:5]

    def _single_intent_scope_hint(self, question: str) -> str | None:
        self._last_clarification_options: list[str] = []
        q = (question or "").strip()
        if not q:
            return None

        if re.search(
            r"\b\d{1,5}/\d{4}/(?:QH\d+|NĐ-CP|TT-[A-Z0-9-]+|UBTVQH\d+)\b|\b(?:Điều|Khoản|Điểm)\s+\d+",
            q,
            re.IGNORECASE,
        ):
            return None

        def _is_no_llm(llm_obj: Any) -> bool:
            return llm_obj is None or getattr(llm_obj, "name", None) == "none"

        if not _is_no_llm(self.llm):
            try:
                _sp = getattr(self.llm, "set_purpose", None)
                if callable(_sp):
                    _sp("clarification")
                raw = self.llm.complete(build_clarification_prompt(q))
                m = re.search(r"\{.*\}", raw or "", re.S)
                if m:
                    data = json.loads(m.group(0))
                    if not bool(data.get("needs_clarification")):
                        return None
                    asked = str(data.get("question") or "").strip()
                    opts = data.get("options")
                    if isinstance(opts, list):
                        self._last_clarification_options = [
                            str(x).strip() for x in opts if str(x).strip()
                        ][:4]
                    if asked:
                        return asked
            except Exception:
                pass

        if len(q.split()) <= 6:
            return (
                "Bạn vui lòng nêu rõ hơn tình huống cụ thể, loại hình doanh nghiệp "
                "hoặc sắc thuế đang quan tâm để hệ thống tra cứu chính xác?"
            )
        return None

    def rewrite_clarified_intent(
        self,
        *,
        original_question: str,
        original_sub_query: str,
        clarification: str,
        user_answer: str,
    ) -> tuple[str, dict[str, Any]]:
        """Create one auditable standalone query for a clarified intent."""
        llm = self.llm
        if llm is None or getattr(llm, "name", None) == "none":
            return "", {"status": "ERROR", "reason": "rewrite_llm_unavailable"}

        source = "\n".join(part for part in (
            original_sub_query.strip(),
            f"Câu hỏi làm rõ: {clarification.strip()}" if clarification.strip() else "",
            f"Thông tin người dùng: {user_answer.strip()}" if user_answer.strip() else "",
        ) if part)
        context = self._context(original_question, [])
        context += "\n\nÝ cần xử lý độc lập: " + source
        try:
            setter = getattr(llm, "set_purpose", None)
            if setter:
                setter("clarified_intent_rewrite")
            rewritten = str(llm.complete(build_rewriter_prompt(source, context)) or "")
            rewritten = rewritten.strip().strip('"').splitlines()[0].strip()
        except Exception:
            return "", {"status": "ERROR", "reason": "rewrite_llm_error"}
        if not rewritten:
            return "", {"status": "ERROR", "reason": "rewrite_empty"}

        original_anchors = extract_anchors(original_sub_query)
        allowed_anchors = extract_anchors(source)
        rewritten_anchors = extract_anchors(rewritten)
        fields = ("doc_numbers", "articles", "clauses", "points", "dates")
        has_original_anchor = any(getattr(original_anchors, field) for field in fields)
        missing = {
            field: [value for value in getattr(original_anchors, field)
                    if value not in getattr(rewritten_anchors, field)]
            for field in fields
        }
        added = {
            field: [value for value in getattr(rewritten_anchors, field)
                    if value not in getattr(allowed_anchors, field)]
            for field in fields
        }
        missing = {key: value for key, value in missing.items() if value}
        added = {key: value for key, value in added.items() if value}
        if not has_original_anchor:
            missing = {}
        audit = {
            "status": "REJECTED" if missing or added else "ANCHORS_VALIDATED",
            "original_sub_query": original_sub_query,
            "clarification": clarification,
            "user_answer": user_answer,
            "rewritten_query": rewritten,
            "missing_anchors": missing,
            "unsupported_anchors": added,
            "semantic_review": "not_proven_automatically",
        }
        return ("" if missing or added else rewritten), audit

    # -- API chính -------------------------------------------------------

    def should_check(self, question: str) -> bool:
        """Có đáng gọi Qwen kiểm tra độ phủ không (lọc rẻ)?"""
        if self.llm is None:
            return False
        return is_multi_intent(question)

    def _rule_based_multi_intent_plan(self, question: str) -> dict[str, Any] | None:
        """Fallback chỉ dùng cho các split không mơ hồ."""
        temporal_matches = list(re.finditer(
            r"(?i)(?:trước|từ|kể từ|sau|tại|vào)\s+(?:ngày\s+)?"
            r"\d{1,2}/\d{1,2}/\d{4}",
            question,
        ))
        if len(temporal_matches) >= 2 and re.search(r"(?i)\bso\s+sánh\b", question):
            intents: list[dict[str, Any]] = []
            article_match = re.search(r"(?i)Điều\s+\d+[a-z]?", question)
            doc_match = re.search(
                r"\d{1,3}/\d{4}/(?:NĐ-CP|NĐ|QH\d+|TT-[A-Z0-9-]+)",
                question,
                re.I,
            )
            doc_label_match = re.search(r"(?i)(Nghị định|Luật|Thông tư)\s+", question)
            anchor_prefix = " ".join(
                part for part in (
                    article_match.group(0).strip() if article_match else "",
                    f"{doc_label_match.group(1)} {doc_match.group(0)}".strip()
                    if doc_label_match and doc_match else "",
                ) if part
            )
            if not anchor_prefix and doc_match:
                anchor_prefix = doc_match.group(0)
            for index, match in enumerate(temporal_matches[:2], start=1):
                sub = (
                    f"{anchor_prefix} {match.group(0)} "
                    f"{'quy định những khoản nào' if index == 1 else 'được bổ sung những khoản nào'}"
                ).strip()
                constraint = parse_temporal_constraint(sub)
                intents.append({
                    "intent_id": f"intent-{index}",
                    "intent_index": index - 1,
                    "sub_query": sub,
                    "original_sub_query": sub,
                    "original_sub_question": sub,
                    "source_clause": sub,
                    "triage": TRIAGE_IN_DOMAIN_CLEAR,
                    "is_out_of_domain": False,
                    "needs_clarification": False,
                    "clarification": "",
                    "options": [],
                    "clarification_options": [],
                    "ambiguity_type": "",
                    "missing_scope": [],
                    "temporal_expression": match.group(0),
                    "temporal_constraint": constraint,
                    "temporal_operator": constraint.get("operator") if constraint else None,
                    "raw_date": constraint.get("raw_date") if constraint else None,
                    "normalized_target_date": constraint.get("normalized_target_date") if constraint else None,
                    "temporal_constraint_source": constraint.get("temporal_constraint_source") if constraint else None,
                })
            return {
                "planned": True,
                "status": "planned",
                "clarification_round": 0,
                "intents": intents,
                "clarification_options": [],
            }

        parts = [
            part.strip(" ,;:-")
            for part in re.split(
                r"\b(?:và|cũng như)\b|;",
                question,
                flags=re.I,
            )
            if part.strip(" ,;:-")
        ]
        if len(parts) < 2:
            return None

        def out_of_domain(text: str) -> bool:
            return bool(re.search(
                r"(?i)\b(?:thời tiết|bản tin thời tiết|dự báo)\b"
                r"|ngoài phạm vi pháp luật|out of domain",
                text,
            ))

        doc_sets = [set(resolve_explicit_doc_numbers(part)[0]) for part in parts]
        distinct_docs = set().union(*doc_sets)
        ood_count = sum(1 for part in parts if out_of_domain(part))
        has_semicolon_split = bool(re.search(r";", question))
        complete_semicolon_parts = has_semicolon_split and len(parts) == 2 and all(
            re.search(r"(?:gì|nào|thế nào|\?)", part, re.I)
            for part in parts
        )
        if len(distinct_docs) < 2 and not (
            (ood_count == 1 and any(doc_sets))
            or complete_semicolon_parts
        ):
            return None

        # Chỉ dùng rule-based hoàn toàn tất định (0 LLM call) cho các mảnh đã rõ ràng
        scope_hints: list[str | None] = []
        for part in parts:
            if out_of_domain(part):
                scope_hints.append(None)
                continue
            part_docs, _ = resolve_explicit_doc_numbers(part)
            part_anchors = extract_anchors(part)
            if not part_docs and (part_anchors.articles or part_anchors.clauses):
                art_label = f"Điều {part_anchors.articles[0]}" if part_anchors.articles else "điều khoản này"
                scope_hints.append(f"Bạn muốn tra cứu {art_label} của văn bản pháp luật nào?")
            else:
                scope_hints.append(None)

        intents_list: list[dict[str, Any]] = []
        for index, part in enumerate(parts[:12], start=1):
            is_ood = out_of_domain(part)
            hint = scope_hints[index - 1] if not is_ood else None
            needs = False if is_ood else bool(hint)
            triage = (
                TRIAGE_OUT_OF_DOMAIN if is_ood
                else (TRIAGE_IN_DOMAIN_NEEDS_CLARIFICATION if needs else TRIAGE_IN_DOMAIN_CLEAR)
            )
            intents_list.append({
                "intent_id": f"intent-{index}",
                "intent_index": index - 1,
                "sub_query": part,
                "original_sub_query": part,
                "original_sub_question": part,
                "source_clause": part,
                "triage": triage,
                "is_out_of_domain": is_ood,
                "needs_clarification": needs,
                "clarification": str(hint or "") if needs else "",
                "options": [],
                "clarification_options": [],
                "ambiguity_type": "",
                "missing_scope": [],
                "temporal_expression": "",
                "temporal_constraint": parse_temporal_constraint(part),
            })
        return {
            "planned": True,
            "status": "planned",
            "clarification_round": 0,
            "intents": intents_list,
            "clarification_options": getattr(self, "_last_clarification_options", []),
        }

    @staticmethod
    def _is_actionable_subquestion(part: str) -> bool:
        """A split fragment usable as an independent retrieval target."""
        text = (part or "").strip()
        if len(text) < 8:
            return False
        if re.search(r"(?i)(?:gì|nào|thế nào|như thế nào|\?|？)", text):
            return True
        if re.search(r"(?i)\b(?:điểm|khoản|điều)\s*\d+|\d{1,3}/\d{4}/", text):
            return True
        return False

    def _permissive_split_plan(self, question: str) -> dict[str, Any] | None:
        """Planner-error fallback: split a multi-intent question on conjunctions/semicolons."""
        parts = [
            part.strip(" ,;:-")
            for part in re.split(r"\b(?:và|cũng như)\b|;", question, flags=re.I)
            if part.strip(" ,;:-")
        ]
        kept = [part for part in parts if self._is_actionable_subquestion(part)]
        if len(kept) < 2:
            comma_parts = [
                part.strip(" ,;:-")
                for part in re.split(r",", question)
                if part.strip(" ,;:-")
            ]
            kept = [p for p in comma_parts if len(p) >= 8]
            if len(kept) < 2:
                return None
        intents: list[dict[str, Any]] = []
        for index, part in enumerate(kept[:4], start=1):
            is_ood = bool(re.search(
                r"(?i)\b(?:thời tiết|bản tin thời tiết|dự báo)\b"
                r"|ngoài phạm vi pháp luật|out of domain",
                part,
            ))
            sub_anchors = extract_anchors(part)
            kg_opts = (
                self._lookup_docs_with_article(sub_anchors.articles, sub_anchors.clauses)
                if (not is_ood and not sub_anchors.doc_numbers and sub_anchors.articles)
                else []
            )
            hint = None if is_ood else (
                f"Bạn muốn tra cứu Điều {sub_anchors.articles[0]} của văn bản nào?"
                if kg_opts
                else self._single_intent_scope_hint(part)
            )
            needs = False if is_ood else bool(hint)
            opts = kg_opts or (getattr(self, "_last_clarification_options", []) if needs else [])
            triage = (
                TRIAGE_OUT_OF_DOMAIN if is_ood
                else (TRIAGE_IN_DOMAIN_NEEDS_CLARIFICATION if needs else TRIAGE_IN_DOMAIN_CLEAR)
            )
            intent: dict[str, Any] = {
                "intent_id": f"intent-{index}",
                "intent_index": index - 1,
                "sub_query": part,
                "original_sub_query": part,
                "original_sub_question": part,
                "source_clause": part,
                "triage": triage,
                "is_out_of_domain": is_ood,
                "needs_clarification": needs,
                "clarification": str(hint or "") if needs else "",
                "options": opts if needs else [],
                "clarification_options": opts if needs else [],
                "temporal_expression": "",
                "temporal_constraint": parse_temporal_constraint(part),
            }
            intents.append(intent)
        return {
            "planned": True,
            "status": "planned",
            "intents": intents,
            "planner_fallback": "permissive_split",
            "planner_diagnostic": {"fallback": "permissive_split"},
        }

    def plan(self, question: str) -> dict[str, Any]:
        """Phân tách và phân loại 3 trạng thái Triage trước khi truy xuất."""
        question = (question or "").strip()
        anchors_q = extract_anchors(question)
        resolved_docs, ambiguous_docs = resolve_explicit_doc_numbers(question)

        # Fast-path tất định: câu đơn đã có đủ số hiệu văn bản + Điều/Khoản/Điểm
        if (
            not is_multi_intent(question)
            and resolved_docs
            and (anchors_q.articles or anchors_q.clauses or anchors_q.points)
        ):
            return {
                "planned": False,
                "status": "single_intent",
                "intents": [{
                    "intent_id": "intent-1",
                    "intent_index": 0,
                    "sub_query": question,
                    "original_sub_query": question,
                    "original_sub_question": question,
                    "source_clause": question,
                    "triage": TRIAGE_IN_DOMAIN_CLEAR,
                    "is_out_of_domain": False,
                    "needs_clarification": False,
                    "clarification": "",
                    "options": [],
                    "clarification_options": [],
                    "temporal_expression": "",
                    "temporal_constraint": parse_temporal_constraint(question),
                }],
            }

        # Fast-path tất định cho câu đơn khái niệm/tra cứu đã rõ lĩnh vực và không thiếu anchor
        if (
            not is_multi_intent(question)
            and not ambiguous_docs
            and not (not resolved_docs and (anchors_q.articles or anchors_q.clauses))
            and len(question.split()) >= 7
            and detect_legal_group(question) is not None
            and re.search(
                r"(?i)\b(?:là gì|bao nhiêu|khi nào|thế nào|như thế nào|điều kiện|thủ tục|mức thuế|thuế suất|thời hạn)\b",
                question,
            )
        ):
            return {
                "planned": False,
                "status": "single_intent",
                "intents": [{
                    "intent_id": "intent-1",
                    "intent_index": 0,
                    "sub_query": question,
                    "original_sub_query": question,
                    "original_sub_question": question,
                    "source_clause": question,
                    "triage": TRIAGE_IN_DOMAIN_CLEAR,
                    "is_out_of_domain": False,
                    "needs_clarification": False,
                    "clarification": "",
                    "options": [],
                    "clarification_options": [],
                    "temporal_expression": "",
                    "temporal_constraint": parse_temporal_constraint(question),
                }],
            }

        # Nếu câu đơn có tên+số văn bản trùng nhiều năm trong registry -> hỏi đúng các năm đó (0 LLM)
        if (
            not is_multi_intent(question)
            and not resolved_docs
            and ambiguous_docs
            and (anchors_q.articles or anchors_q.clauses)
        ):
            art_label = f"Điều {anchors_q.articles[0]}" if anchors_q.articles else "điều khoản này"
            clarify_msg = f"Có nhiều văn bản cùng số trong dữ liệu; bạn muốn tra cứu {art_label} của văn bản nào?"
            return {
                "planned": True,
                "status": "single_intent",
                "intents": [{
                    "intent_id": "intent-1",
                    "intent_index": 0,
                    "sub_query": question,
                    "original_sub_query": question,
                    "original_sub_question": question,
                    "source_clause": question,
                    "triage": TRIAGE_IN_DOMAIN_NEEDS_CLARIFICATION,
                    "is_out_of_domain": False,
                    "needs_clarification": True,
                    "clarification": clarify_msg,
                    "options": ambiguous_docs[:5],
                    "clarification_options": ambiguous_docs[:5],
                    "temporal_expression": "",
                    "temporal_constraint": parse_temporal_constraint(question),
                }],
                "clarification_options": ambiguous_docs[:5],
            }

        # Fallback không có LLM (test NoLLM / llm=None)
        if self.llm is None or getattr(self.llm, "name", None) == "none":
            is_ood = bool(re.search(
                r"(?i)\b(?:thời tiết|bản tin thời tiết|dự báo)\b|ngoài phạm vi pháp luật|out of domain",
                question,
            ))
            kg_opts = (
                self._lookup_docs_with_article(anchors_q.articles, anchors_q.clauses)
                if (not is_ood and not resolved_docs and (anchors_q.articles or anchors_q.clauses))
                else []
            )
            tax_donation = bool(re.search(
                r"(?i)(?:đóng góp từ thiện|khoản từ thiện).*(?:giảm thuế|ưu đãi thuế|miễn thuế)",
                question,
            ))
            vague_scope = bool(re.search(
                r"(?i)không nêu văn bản|dữ kiện vụ việc|kết luận pháp lý cụ thể",
                question,
            ))
            missing_scope: list[str] = []
            ambiguity_type = ""
            clarify_msg = ""
            needs = False

            if not is_ood:
                if not resolved_docs and (anchors_q.articles or anchors_q.clauses):
                    needs = True
                    missing_scope = ["document"]
                    ambiguity_type = "document"
                    art_label = f"Điều {anchors_q.articles[0]}" if anchors_q.articles else "điều khoản này"
                    clarify_msg = f"Bạn muốn tra cứu {art_label} của văn bản pháp luật nào?"
                elif tax_donation:
                    required = {
                        "tax_type": bool(re.search(r"(?i)thuế\s+(?:TNCN|TNDN|GTGT|thu nhập cá nhân|thu nhập doanh nghiệp)", question)),
                        "taxpayer": bool(re.search(r"(?i)cá nhân|doanh nghiệp|hộ kinh doanh|người nộp thuế", question)),
                        "donation_type": bool(re.search(r"(?i)ủng hộ|quyên góp|từ thiện\s+(?:cho|tại|đến)\s+\w+", question)),
                    }
                    missing_scope = [k for k, present in required.items() if not present]
                    if missing_scope:
                        needs = True
                        ambiguity_type = "scope"
                        questions_map = {
                            "tax_type": "sắc thuế đang hỏi",
                            "taxpayer": "đối tượng nộp thuế",
                            "donation_type": "loại khoản đóng góp từ thiện",
                        }
                        clarify_msg = "Vui lòng cho biết " + ", ".join(questions_map[k] for k in missing_scope) + "."
                elif vague_scope or len(question.split()) <= 6:
                    needs = True
                    ambiguity_type = "scope"
                    missing_scope = ["scope"]
                    clarify_msg = (
                        "Bạn vui lòng nêu rõ hơn tình huống cụ thể, loại hình doanh nghiệp "
                        "hoặc sắc thuế đang quan tâm để hệ thống tra cứu chính xác?"
                    )

            triage = (
                TRIAGE_OUT_OF_DOMAIN if is_ood
                else (TRIAGE_IN_DOMAIN_NEEDS_CLARIFICATION if needs else TRIAGE_IN_DOMAIN_CLEAR)
            )
            return {
                "planned": True,
                "status": "single_intent",
                "intents": [{
                    "intent_id": "intent-1",
                    "intent_index": 0,
                    "sub_query": question,
                    "original_sub_query": question,
                    "original_sub_question": question,
                    "source_clause": question,
                    "triage": triage,
                    "is_out_of_domain": is_ood,
                    "needs_clarification": needs,
                    "clarification": clarify_msg,
                    "options": kg_opts if needs else [],
                    "clarification_options": kg_opts if needs else [],
                    "ambiguity_type": ambiguity_type,
                    "missing_scope": missing_scope,
                    "temporal_expression": "",
                    "temporal_constraint": parse_temporal_constraint(question),
                }],
                "clarification_options": kg_opts if needs else [],
            }

        # Nếu là câu nhiều ý khớp rule-based -> 0 LLM call
        if is_multi_intent(question):
            rule_plan = self._rule_based_multi_intent_plan(question)
            if rule_plan is not None:
                for it in rule_plan.get("intents", []):
                    is_ood = bool(it.get("is_out_of_domain"))
                    needs = False if is_ood else bool(it.get("needs_clarification"))
                    sub_q = str(it.get("sub_query") or "")
                    sub_anchors = extract_anchors(sub_q)
                    sub_resolved, sub_amb = resolve_explicit_doc_numbers(sub_q)
                    opts = list(it.get("clarification_options") or it.get("options") or [])
                    if not is_ood and not sub_resolved and (sub_anchors.articles or sub_anchors.clauses):
                        needs = True
                        kg_opts = sub_amb or self._lookup_docs_with_article(sub_anchors.articles, sub_anchors.clauses)
                        if kg_opts:
                            opts = kg_opts[:5]
                        if not it.get("clarification"):
                            art_label = f"Điều {sub_anchors.articles[0]}" if sub_anchors.articles else "điều khoản này"
                            it["clarification"] = f"Bạn muốn tra cứu {art_label} của văn bản pháp luật nào?"
                    it["is_out_of_domain"] = is_ood
                    it["needs_clarification"] = needs
                    it["triage"] = (
                        TRIAGE_OUT_OF_DOMAIN if is_ood
                        else (TRIAGE_IN_DOMAIN_NEEDS_CLARIFICATION if needs else TRIAGE_IN_DOMAIN_CLEAR)
                    )
                    if is_ood or not needs:
                        it["clarification"] = ""
                        opts = []
                    it["options"] = opts
                    it["clarification_options"] = opts
                first_opts = next(
                    (it["clarification_options"] for it in rule_plan["intents"] if it.get("clarification_options")),
                    [],
                )
                rule_plan["clarification_options"] = first_opts
                return rule_plan

        # Gọi Luna với schema Triage hợp nhất cho cả câu đơn và câu nhiều ý
        raw_output = ""
        try:
            setter = getattr(self.llm, "set_purpose", None)
            if callable(setter):
                setter("decomposition_plan")
            raw_output = str(self.llm.complete(build_triage_plan_prompt(question)) or "")
        except Exception as exc:
            permissive = self._permissive_split_plan(question) if is_multi_intent(question) else None
            if permissive is not None:
                return permissive
            return {
                "planned": True,
                "status": "llm_error",
                "intents": [{
                    "intent_id": "intent-1",
                    "sub_query": question,
                    "original_sub_query": question,
                    "triage": TRIAGE_IN_DOMAIN_CLEAR,
                    "is_out_of_domain": False,
                    "needs_clarification": False,
                    "clarification": "",
                    "options": [],
                    "clarification_options": [],
                    "temporal_expression": "",
                }],
                "planner_diagnostic": {
                    "error_type": type(exc).__name__,
                    "error_message": str(exc)[:240],
                },
            }

        safe_output = re.sub(
            r"<think\b[^>]*>.*?</think\s*>", "", raw_output,
            flags=re.IGNORECASE | re.DOTALL,
        ).strip()[:500]
        data = _parse_coverage(raw_output)
        if data is None:
            return {
                "planned": True,
                "status": "parse_error",
                "intents": [{
                    "intent_id": "intent-1",
                    "sub_query": question,
                    "original_sub_query": question,
                    "triage": TRIAGE_IN_DOMAIN_CLEAR,
                    "is_out_of_domain": False,
                    "needs_clarification": False,
                    "clarification": "",
                    "options": [],
                    "clarification_options": [],
                    "temporal_expression": "",
                }],
                "planner_diagnostic": {"raw_output": safe_output},
            }

        raw_intents = data.get("intents") if isinstance(data, dict) else None
        if not isinstance(raw_intents, list) or not raw_intents:
            return {
                "planned": True,
                "status": "invalid_plan",
                "intents": [{
                    "intent_id": "intent-1",
                    "sub_query": question,
                    "original_sub_query": question,
                    "triage": TRIAGE_IN_DOMAIN_CLEAR,
                    "is_out_of_domain": False,
                    "needs_clarification": False,
                    "clarification": "",
                    "options": [],
                    "clarification_options": [],
                    "temporal_expression": "",
                }],
                "planner_diagnostic": {"raw_output": safe_output},
            }

        # Giữ logic tách 2 mốc thời gian khi so sánh
        temporal_matches = list(re.finditer(
            r"(?i)(?:đến\s+trước|đến\s+(?:hết\s+)?|kể\s+từ|từ|trước|sau|tại|vào)\s+"
            r"(?:ngày\s+)?\d{1,2}/\d{1,2}/\d{4}",
            question,
        ))
        is_time_comparison = (
            len(temporal_matches) >= 2
            and bool(re.search(r"(?i)so\s+sánh|\bvà\b", question))
        )
        if is_time_comparison:
            planned_dates = {
                (parse_temporal_constraint(
                    str(item.get("sub_query") or item.get("query") or "")
                ) or {}).get("normalized_target_date")
                for item in raw_intents if isinstance(item, dict)
            }
            if len(raw_intents) < 2 or len({value for value in planned_dates if value}) < 2:
                common = question[:temporal_matches[0].start()].strip(" ,;:-")
                raw_intents = [{
                    "source_clause": question,
                    "sub_query": f"{common} {match.group(0)}".strip(),
                    "triage": TRIAGE_IN_DOMAIN_CLEAR,
                    "temporal_expression": match.group(0),
                    "clarification": "",
                    "options": [],
                } for match in temporal_matches[:2]]

        intents: list[dict[str, Any]] = []
        seen: set[str] = set()
        for intent_number, raw in enumerate(raw_intents[:12], start=1):
            if isinstance(raw, str):
                raw = {"sub_query": raw, "triage": TRIAGE_IN_DOMAIN_CLEAR}
            if not isinstance(raw, dict):
                continue

            sub = str(raw.get("sub_query") or raw.get("query") or "").strip()
            if not sub or sub in seen:
                continue
            seen.add(sub)

            source_clause = str(raw.get("source_clause") or "").strip()
            if not source_clause or source_clause.casefold() not in question.casefold():
                source_clause = question

            # Chống rò rỉ số hiệu văn bản chéo giữa các intent
            source_anchors = set(extract_anchors(source_clause).doc_numbers)
            elsewhere_anchors = set().union(*(
                set(extract_anchors(str(other.get("source_clause") or "")).doc_numbers)
                for other in raw_intents if isinstance(other, dict) and other is not raw
            )) if len(raw_intents) > 1 else set()
            sub_anchors_obj = extract_anchors(sub)
            for doc_number in set(sub_anchors_obj.doc_numbers) - source_anchors:
                if doc_number not in elsewhere_anchors:
                    continue
                sub = re.sub(
                    rf"(?i)(?:luật|nghị định|thông tư|văn bản số)\s*{re.escape(doc_number)}|{re.escape(doc_number)}",
                    "", sub,
                )
                sub = re.sub(r"\s{2,}", " ", sub).strip(" ,;:.-")

            sub_anchors_obj = extract_anchors(sub)
            raw_triage = str(raw.get("triage") or "").strip().upper()
            clarification = str(raw.get("clarification") or "").strip()
            raw_options = raw.get("options") or raw.get("clarification_options") or []
            options = [str(o).strip() for o in raw_options if str(o).strip()][:5] if isinstance(raw_options, list) else []

            ambiguity_type = str(raw.get("ambiguity_type") or "").strip()
            missing_scope_raw = raw.get("missing_scope")
            if isinstance(missing_scope_raw, (list, tuple)):
                missing_scope = [str(value).strip() for value in missing_scope_raw if str(value).strip()]
            elif missing_scope_raw:
                missing_scope = [str(missing_scope_raw).strip()]
            else:
                missing_scope = []

            ood_signal = bool(
                raw_triage == TRIAGE_OUT_OF_DOMAIN
                or raw.get("is_out_of_domain") is True
                or str(raw.get("is_out_of_domain") or "").strip().lower() in {"true", "yes"}
                or re.search(
                    r"(?i)\b(?:thời tiết|bản tin thời tiết|dự báo|vượt đèn đỏ|"
                    r"đèn tín hiệu giao thông|giao thông đường bộ|giấy phép lái xe|"
                    r"gplx|ly hôn|hình sự)\b|ngoài\s+phạm\s+vi|ngoài\s+lĩnh\s+vực|không\s+thuộc\s+phạm\s+vi|\bOOD\b|out\s+of\s+domain",
                    f"{sub} {clarification}",
                )
            )

            if ood_signal:
                triage = TRIAGE_OUT_OF_DOMAIN
                is_out_of_domain = True
                needs = False
                clarification = ""
                options = []
            else:
                is_out_of_domain = False
                sub_resolved, sub_ambiguous = resolve_explicit_doc_numbers(sub)
                has_doc_name = bool(re.search(
                    r"(?i)\b(?:Luật|Nghị\s+định|Thông\s+tư|Nghị\s+quyết|Quyết\s+định)\s+(?:số\s+)?(?:\d+|Doanh\s+nghiệp|Quản\s+lý\s+thuế|Thuế\s+\S+)",
                    sub,
                ))
                needs = (
                    raw_triage == TRIAGE_IN_DOMAIN_NEEDS_CLARIFICATION
                    or bool(raw.get("needs_clarification"))
                    or bool(clarification)
                )

                # Nếu đã có Điều/Khoản kèm văn bản khớp duy nhất trong registry (vd: Điều 33 Khoản 1 Nghị định 168) -> đi thẳng tra cứu
                if (sub_anchors_obj.articles or sub_anchors_obj.clauses) and (sub_resolved or (has_doc_name and not sub_ambiguous)):
                    needs = False
                    clarification = ""
                    options = []
                # Nếu hỏi Điều/Khoản cụ thể nhưng có nhiều năm trùng số hoặc thiếu tên/số hiệu -> bắt buộc làm rõ với đúng ứng viên
                elif not sub_resolved and (sub_anchors_obj.articles or sub_anchors_obj.clauses):
                    needs = True
                    kg_docs = sub_ambiguous[:5] if sub_ambiguous else self._lookup_docs_with_article(sub_anchors_obj.articles, sub_anchors_obj.clauses)
                    if kg_docs:
                        options = kg_docs
                    if not clarification:
                        art_label = f"Điều {sub_anchors_obj.articles[0]}" if sub_anchors_obj.articles else "điều khoản này"
                        clarification = f"Bạn muốn tra cứu {art_label} của văn bản pháp luật nào?"

                tax_donation = bool(re.search(
                    r"(?i)(?:đóng góp từ thiện|khoản từ thiện).*(?:giảm thuế|ưu đãi thuế|miễn thuế)",
                    sub,
                ))
                if tax_donation:
                    required = {
                        "tax_type": bool(re.search(r"(?i)thuế\s+(?:TNCN|TNDN|GTGT|thu nhập cá nhân|thu nhập doanh nghiệp)", source_clause)),
                        "taxpayer": bool(re.search(r"(?i)cá nhân|doanh nghiệp|hộ kinh doanh|người nộp thuế", source_clause)),
                        "donation_type": bool(re.search(r"(?i)ủng hộ|quyên góp|từ thiện\s+(?:cho|tại|đến)\s+\w+", source_clause)),
                    }
                    missing = [key for key, present in required.items() if not present]
                    if missing:
                        needs = True
                        questions = {
                            "tax_type": "sắc thuế đang hỏi",
                            "taxpayer": "đối tượng nộp thuế",
                            "donation_type": "loại khoản đóng góp từ thiện",
                        }
                        clarification = "Vui lòng cho biết " + ", ".join(questions[k] for k in missing) + "."

                if needs and not clarification:
                    clarification = f"Bạn vui lòng làm rõ thêm dữ kiện cho ý: {sub}?"

                triage = (
                    TRIAGE_IN_DOMAIN_NEEDS_CLARIFICATION if needs
                    else TRIAGE_IN_DOMAIN_CLEAR
                )
                if not needs:
                    options = []

            temporal_expression = str(raw.get("temporal_expression") or "").strip()
            temporal_constraint = parse_temporal_constraint(
                sub if not temporal_expression else f"{sub} {temporal_expression}"
            )

            intents.append({
                "intent_id": str(raw.get("intent_id") or f"intent-{intent_number}"),
                "intent_index": len(intents),
                "sub_query": sub,
                "original_sub_query": sub,
                "original_sub_question": sub,
                "source_clause": source_clause,
                "triage": triage,
                "is_out_of_domain": is_out_of_domain,
                "needs_clarification": needs,
                "clarification": clarification,
                "options": options,
                "clarification_options": options,
                "ambiguity_type": ambiguity_type,
                "missing_scope": missing_scope,
                "temporal_expression": temporal_expression or str(
                    (temporal_constraint or {}).get("temporal_expression") or ""
                ),
                "temporal_constraint": temporal_constraint,
                "temporal_operator": temporal_constraint.get("operator") if temporal_constraint else None,
                "raw_date": temporal_constraint.get("raw_date") if temporal_constraint else None,
                "normalized_target_date": temporal_constraint.get("normalized_target_date") if temporal_constraint else None,
                "temporal_constraint_source": temporal_constraint.get("temporal_constraint_source") if temporal_constraint else None,
            })

        if not intents:
            return {
                "planned": True,
                "status": "invalid_plan",
                "intents": [{
                    "intent_id": "intent-1",
                    "sub_query": question,
                    "original_sub_query": question,
                    "triage": TRIAGE_IN_DOMAIN_CLEAR,
                    "is_out_of_domain": False,
                    "needs_clarification": False,
                    "clarification": "",
                    "options": [],
                    "clarification_options": [],
                    "temporal_expression": "",
                }],
                "planner_diagnostic": {"raw_output": safe_output},
            }

        first_opts = next(
            (it["clarification_options"] for it in intents if it.get("clarification_options")),
            [],
        )
        return {
            "planned": True,
            "status": "planned" if len(intents) > 1 else "single_intent",
            "clarification_round": 0,
            "intents": intents,
            "clarification_options": first_opts,
        }

    def fill(
        self,
        question: str,
        evidence: list[Any],
        runner: Callable[[str], list[Any]],
        evidence_cap: int = MAX_EVIDENCE,
    ) -> tuple[list[Any], dict[str, Any]]:
        """[3] Lấp các ý con CHƯA có căn cứ trong `evidence`."""
        if not self.should_check(question):
            seed = [
                str(getattr(e, "node_id", None) or getattr(e, "id", None))
                for e in evidence
            ]
            return evidence, {
                "filled": 0,
                "rounds": 0,
                "per_intent": [
                    {"sub_query": question, "node_ids": [s for s in seed if s]}
                ],
            }

        merged = list(evidence)
        seen = {getattr(e, "node_id", None) or getattr(e, "id", None) for e in merged}
        total_filled = 0
        meta: dict[str, Any] = {"filled": 0, "rounds": 0}
        rewritten: dict[str, str] = {}
        seed_ids = [str(nid) for nid in seen if nid is not None]
        own_ids: dict[str, set[str]] = {}
        intents: list[str] = []

        no_progress_streak: dict[str, int] = {}
        skipped_calls: dict[str, int] = {}
        intent_exec: dict[str, str] = {}
        stopped: dict[str, dict[str, Any]] = {}
        pending: dict[str, str] = {}

        for round_idx in range(1, self.max_rounds + 1):
            meta["rounds"] = round_idx
            lines = [self._line(e) for e in merged]
            data = self._coverage(question, lines)
            if data is None:
                meta["stop_reason"] = "coverage_unparsed"
                break

            clarify = data.get("clarify")
            if clarify:
                meta["clarify"] = str(clarify).strip()

            llm_uncovered = [
                str(x).strip() for x in (data.get("uncovered") or []) if str(x).strip()
            ]
            intents = [
                str(x).strip() for x in (data.get("intents") or []) if str(x).strip()
            ]
            meta.setdefault("intents", intents)

            found = {nid for nid in seen if nid is not None}
            uncovered: list[str] = []
            for it in intents:
                req = self._intent_required_nodes(it)
                if req:
                    if not any(
                        self._node_in_pool(r, f) for r in req for f in found
                    ):
                        uncovered.append(it)
                else:
                    if it in llm_uncovered:
                        uncovered.append(it)
            for x in llm_uncovered:
                if x not in intents and x not in uncovered:
                    uncovered.append(x)

            if not uncovered:
                meta["stop_reason"] = "covered"
                break

            context = self._context(question, lines)
            added_this_round: dict[str, int] = {}
            for sub in uncovered:
                if len(merged) >= evidence_cap:
                    meta["stop_reason"] = "budget_evidence"
                    break
                if sub in stopped:
                    skipped_calls[sub] = skipped_calls.get(sub, 0) + 1
                    continue
                sub_q = sub
                if self.sub_query_rewriter is not None:
                    out = self.sub_query_rewriter(sub, context)
                    if out and out != sub:
                        sub_q = out
                        rewritten[sub] = out
                try:
                    new_ev = runner(sub_q)
                except Exception:
                    intent_exec[sub] = "FAILED"
                    new_ev = []
                bag = own_ids.setdefault(sub, set())
                added = 0
                for ev in new_ev:
                    key = getattr(ev, "node_id", None) or getattr(ev, "id", None)
                    if key is not None and key in seen:
                        continue
                    seen.add(key)
                    if key is not None:
                        bag.add(str(key))
                    merged.append(ev)
                    added += 1
                if new_ev and intent_exec.get(sub) != "FAILED":
                    intent_exec[sub] = "OK"
                elif not new_ev and intent_exec.get(sub) != "FAILED":
                    intent_exec[sub] = "EMPTY"
                added_this_round[sub] = added
                total_filled += added
                meta["filled"] = total_filled
                if len(merged) >= evidence_cap:
                    meta["stop_reason"] = "budget_evidence"
                    break

            for sub in uncovered:
                if sub in stopped:
                    continue
                a = added_this_round.get(sub, 0)
                if a == 0:
                    no_progress_streak[sub] = no_progress_streak.get(sub, 0) + 1
                else:
                    no_progress_streak[sub] = 0
                if no_progress_streak[sub] >= 2:
                    stopped[sub] = {"round": round_idx, "exec": intent_exec.get(sub, "EMPTY"), "calls_saved": 0}
                    pending[sub] = (
                        "failed"
                        if intent_exec.get(sub) == "FAILED"
                        else ("insufficient" if self._intent_required_nodes(sub) else "ood_gate")
                    )
            if len(merged) >= evidence_cap:
                break
        else:
            meta["stop_reason"] = "max_rounds"

        if rewritten:
            meta["rewritten"] = rewritten

        for sub, s in stopped.items():
            s["calls_saved"] = skipped_calls.get(sub, 0)
            s["pending"] = pending.get(sub, "insufficient")
        if stopped:
            meta["stopped"] = stopped

        meta["per_intent"] = [
            {
                "sub_query": rewritten.get(it, it),
                "node_ids": sorted({
                    nid for nid in seed_ids
                    if any(
                        self._node_in_pool(required, nid)
                        for required in self._intent_required_nodes(it)
                    )
                } | own_ids.get(it, set())),
                "status": "stopped"
                if it in stopped
                else ("covered" if meta.get("stop_reason") == "covered" else "open"),
                "execution": intent_exec.get(
                    it, "EMPTY" if it in stopped else "OK"
                ),
                "pending": pending.get(it),
            }
            for it in (intents or [question])
        ]

        return merged, meta

    # -- helpers ---------------------------------------------------------

    @staticmethod
    def _node_in_pool(required: str, found: str) -> bool:
        """Node `found` có THỎA yêu cầu `required` không (bidirectional cha/con)."""
        return (
            required == found
            or found.startswith(required + "_")
            or required.startswith(found + "_")
        )

    def _intent_required_nodes(self, intent_text: str) -> list[str]:
        """Node CẦN TÌM cho 1 ý con (tất định, không LLM)."""
        try:
            from retrieval.QueryUnderstanding import understand
            from retrieval.QueryRouter import anchor_node_ids

            return list(anchor_node_ids(understand(intent_text)))
        except Exception:
            return []

    def _line(self, evidence: Any) -> str:
        if isinstance(evidence, dict):
            return (
                f"{evidence.get('citation') or evidence.get('node_id') or ''}"
                f" | {(evidence.get('text') or '')[:120]}"
            )
        return (
            f"{getattr(evidence, 'citation', '') or getattr(evidence, 'node_id', '')}"
            f" | {(getattr(evidence, 'text', '') or '')[:120]}"
        )

    def _coverage(self, question: str, lines: list[str]) -> dict[str, Any] | None:
        prompt = coverage_prompt(question, lines)
        try:
            _sp = getattr(self.llm, "set_purpose", None)
            if _sp:
                _sp("coverage_check")
            raw = self.llm.complete(prompt)
        except Exception:
            return None
        return _parse_coverage(raw)

    @staticmethod
    def _context(question: str, lines: list[str]) -> str:
        parts = [f"CÂU HỎI GỐC: {question.strip()}"]
        if lines:
            parts.append("CĂN CỨ ĐÃ TÌM ĐƯỢC:\n" + "\n".join(lines))
        return "\n\n".join(parts)


__all__ = [
    "MAX_EVIDENCE",
    "MAX_ROUNDS",
    "QueryDecomposer",
    "TRIAGE_IN_DOMAIN_CLEAR",
    "TRIAGE_IN_DOMAIN_NEEDS_CLARIFICATION",
    "TRIAGE_OUT_OF_DOMAIN",
    "VERDICT_COVERED",
    "VERDICT_FAILED",
    "VERDICT_INSUFFICIENT",
    "VERDICT_OOD",
    "build_rewriter_prompt",
    "coverage_prompt",
    "default_sub_query_rewriter",
    "is_multi_intent",
]