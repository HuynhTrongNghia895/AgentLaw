"""QueryRefiner — Chuẩn hóa câu hỏi, lọc OOD và gợi ý làm rõ từ KG/Registry.

Nguyên tắc:
  1. Nhận diện nhanh lời chào (GREETING) và câu ngoài phạm vi (OUT_OF_DOMAIN)
     bằng rule tất định — tuyệt đối không bật ClarificationWizard cho OOD.
  2. Không dùng LLM tự ý viết lại/chèn số hiệu văn bản vào câu hỏi gốc để
     tránh lệch anchor hoặc bịa số hiệu.
  3. Nếu câu đơn có Điều/Khoản/Điểm nhưng thiếu số hiệu văn bản, tự tra nhanh
     KgAccess / DocumentRegistry để đưa đúng các văn bản chứa điều khoản đó
     vào menu lựa chọn (thay vì bốc mù 5 văn bản đầu danh sách).
  4. Câu nhiều ý (multi-intent) được chuyển thẳng cho QueryDecomposer.plan()
     để phân loại Triage độc lập từng ý.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from retrieval.QueryUnderstanding import RE_DOC_NUMBER, extract_anchors

GREETING_REPLY = (
    "Xin chào! Tôi là trợ lý tra cứu pháp luật Việt Nam (lĩnh vực Doanh nghiệp và Thuế). "
    "Bạn muốn tra cứu quy định, thủ tục hay văn bản pháp luật nào?"
)

OOD_REPLY = (
    "Nội dung bạn hỏi nằm ngoài phạm vi hỗ trợ tra cứu pháp luật doanh nghiệp "
    "và thuế Việt Nam của hệ thống."
)

GREETING_PATTERNS = [
    r"^\s*(?:xin\s+)?chào(?:\s+(?:bạn|bot|trợ\s*lý|ai|ad|admin|shop|anh|chị|em))?\s*[!?.~]*\s*$",
    r"^\s*(?:hello|hi|hey|alo|helo|hế\s*lô)(?:\s+(?:bạn|bot|trợ\s*lý|ai|ad|admin))?\s*[!?.~]*\s*$",
    r"^\s*(?:bạn\s+)?(?:là\s+ai|làm\s+được\s+gì|giúp\s+gì\s+được(?:\s+cho\s+tôi)?|có\s+thể\s+giúp\s+gì)\s*[?!.]*\s*$",
    r"^\s*(?:cảm\s+ơn|thanks|thank\s+you)(?:\s+(?:bạn|nhiều|nhé|nha))?\s*[!?.]*\s*$",
    r"^\s*(?:tạm\s+biệt|bye|goodbye)\s*[!?.]*\s*$",
]

OOD_PATTERNS = [
    r"\b(?:thời\s+tiết|dự\s+báo\s+thời\s+tiết|nhiệt\s+độ|mưa\s+nắng)\b",
    r"\b(?:bóng\s+đá|tỷ\s+số|world\s+cup|ngoại\s+hạng\s+anh|champions\s+league)\b",
    r"\b(?:nấu\s+ăn|công\s+thức\s+món|món\s+ngon|ẩm\s+thực)\b",
    r"\b(?:xem\s+bói|tử\s+vi|cung\s+hoàng\s+đạo|xổ\s+số|vietlott)\b",
    r"\b(?:giá\s+vàng|tỷ\s+giá\s+ngoại\s+tệ|chứng\s+khoán\s+hôm\s+nay|coin|bitcoin)\b",
    r"(?:ngoài\s+phạm\s+vi\s+pháp\s+luật|out\s+of\s+domain)",
]

# Chỉ coi là đã nêu rõ tên văn bản khi gọi đúng tên đạo luật cụ thể (không tính "luật thuế" chung chung)
SPECIFIC_NAMED_LAW_HINTS = [
    r"\bluật\s+doanh\s+nghiệp\b",
    r"\bluật\s+đầu\s+tư\b",
    r"\bluật\s+quản\s+lý\s+thuế\b",
    r"\bluật\s+thuế\s+giá\s+trị\s+gia\s+tăng\b",
    r"\bluật\s+thuế\s+gtgt\b",
    r"\bluật\s+thuế\s+thu\s+nhập\s+doanh\s+nghiệp\b",
    r"\bluật\s+thuế\s+tndn\b",
    r"\bluật\s+thuế\s+thu\s+nhập\s+cá\s+nhân\b",
    r"\bluật\s+thuế\s+tncn\b",
    r"\bluật\s+thuế\s+tiêu\s+thụ\s+đặc\s+biệt\b",
    r"\bluật\s+thuế\s+xuất\s+khẩu\b",
    r"\bluật\s+hỗ\s+trợ\s+doanh\s+nghiệp\s+nhỏ\s+và\s+vừa\b",
    r"\bbộ\s+luật\s+lao\s+động\b",
    r"\bbộ\s+luật\s+dân\s+sự\b",
]


@dataclass
class RefineResult:
    """Kết quả phân loại và làm rõ truy vấn."""

    status: str  # "GREETING" | "OUT_OF_DOMAIN" | "CLEARED" | "VAGUE"
    refined_query: str = ""
    follow_up: str = ""
    choices: list[str] = field(default_factory=list)


def is_greeting(question: str) -> bool:
    """Nhận diện nhanh lời chào xã giao."""
    q = (question or "").strip()
    if not q or len(q) > 80:
        return False
    return any(re.match(pat, q, re.IGNORECASE) for pat in GREETING_PATTERNS)


def is_out_of_domain(question: str) -> bool:
    """Nhận diện nhanh câu hỏi đơn ngoài phạm vi pháp luật doanh nghiệp/thuế."""
    q = (question or "").strip()
    if not q:
        return False
    anchors = extract_anchors(q)
    if anchors.doc_numbers or anchors.articles or anchors.clauses or anchors.points:
        return False
    if re.search(
        r"\b(?:luật|nghị\s+định|thông\s+tư|nghị\s+quyết|quyết\s+định|thuế|doanh\s+nghiệp|công\s+ty|hộ\s+kinh\s+doanh|điều\s+khoản|pháp\s+luật)\b",
        q,
        re.IGNORECASE,
    ):
        return False
    return any(re.search(pat, q, re.IGNORECASE) for pat in OOD_PATTERNS)


def _has_specific_named_law(question: str) -> bool:
    q = (question or "").strip()
    return any(re.search(pat, q, re.IGNORECASE) for pat in SPECIFIC_NAMED_LAW_HINTS)


def _normalize_doc_prefixes(so_hieu: str) -> list[str]:
    raw = str(so_hieu or "").strip()
    if not raw:
        return []
    base = re.sub(r"[^0-9A-Za-zÀ-ỹĐđ]+", "_", raw).strip("_")
    ascii_d = base.replace("Đ", "D").replace("đ", "d")
    return list(dict.fromkeys([base, ascii_d]))


def parse_refiner_json(raw: str) -> dict[str, Any] | None:
    """Trích xuất JSON an toàn từ đầu ra LLM (bỏ qua block <think> hoặc markdown)."""
    if not raw or not isinstance(raw, str):
        return None
    cleaned = re.sub(
        r"<think\b[^>]*>.*?</think\s*>",
        "",
        raw,
        flags=re.IGNORECASE | re.DOTALL,
    ).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()

    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None
    return None


def _extract_doc_tokens(text: str) -> set[str]:
    tokens = {d.upper() for d in extract_anchors(text).doc_numbers}
    for m in RE_DOC_NUMBER.finditer(text or ""):
        tokens.add(m.group(1).upper())
    return tokens


def _filter_choices_against_allowed(
    choices: list[str],
    allowed_documents: list[str] | None = None,
) -> list[str]:
    """Lọc lựa chọn gợi ý, chặn triệt để số hiệu văn bản bịa không có trong kho."""
    cleaned = [str(c).strip() for c in (choices or []) if str(c).strip()]
    if not cleaned:
        return []
    if not allowed_documents:
        return cleaned[:5]

    allowed_doc_nums: set[str] = set()
    allowed_titles: list[str] = []
    for doc in allowed_documents:
        doc_str = str(doc).strip()
        if not doc_str:
            continue
        allowed_doc_nums |= _extract_doc_tokens(doc_str)
        allowed_titles.append(doc_str.casefold())

    valid: list[str] = []
    for choice in cleaned:
        choice_docs = _extract_doc_tokens(choice)
        if choice_docs:
            # Nếu gợi ý có số hiệu văn bản -> mọi số hiệu phải tồn tại trong allowed_documents
            if choice_docs.issubset(allowed_doc_nums):
                valid.append(choice)
            continue

        # Gợi ý mô tả phạm vi/tên văn bản không kèm số hiệu -> yêu cầu độ dài đủ nghĩa
        c_low = choice.casefold()
        if len(c_low) >= 8 and (
            any(c_low in title for title in allowed_titles)
            or not re.search(r"\b(?:luật|nghị\s+định|thông\s+tư|nghị\s+quyết|quyết\s+định)\b", c_low)
        ):
            valid.append(choice)

    return valid[:5]


_CLARIFY_ONLY_PROMPT = """\
VAI TRÒ:
Bạn là trợ lý phân loại mức độ rõ ràng của câu hỏi tra cứu pháp luật Việt Nam
(chuyên sâu lĩnh vực Doanh nghiệp và Thuế).

NHIỆM VỤ:
Đánh giá câu hỏi ngắn bên dưới thuộc trạng thái nào:
1. "OUT_OF_DOMAIN": Ngoài phạm vi pháp luật doanh nghiệp và thuế Việt Nam.
2. "CLEARED": Thuộc phạm vi doanh nghiệp/thuế và đã đủ rõ tình huống/chủ thể/thủ tục để tra cứu.
3. "VAGUE": Thuộc phạm vi doanh nghiệp/thuế nhưng thiếu dữ kiện trọng yếu nên cần hỏi lại 1 câu ngắn gọn.

QUY TẮC BẮT BUỘC:
- Nếu "OUT_OF_DOMAIN": đặt "question": "" và "options": [].
- Nếu "VAGUE": chỉ chọn văn bản trong DANH SÁCH VĂN BẢN CÓ SẴN nếu gợi ý tên văn bản; tuyệt đối không tự bịa số hiệu văn bản.
- Không viết lại câu hỏi; chỉ trả về DUY NHẤT 1 JSON hợp lệ:
{
  "status": "CLEARED" | "VAGUE" | "OUT_OF_DOMAIN",
  "question": "",
  "options": []
}
"""


class QueryRefiner:
    """Bộ tiền xử lý truy vấn an toàn, không làm sai lệch anchor văn bản."""

    def __init__(
        self,
        llm: Any | None = None,
        allowed_documents: list[str] | None = None,
        kg: Any | None = None,
    ) -> None:
        self.llm = llm
        self.allowed_documents = list(allowed_documents or [])
        self._kg = kg

    def _get_kg(self) -> Any | None:
        if self._kg is not None:
            return self._kg
        for mod_path in ("graph.kg.access", "graph.kg"):
            try:
                mod = __import__(mod_path, fromlist=["KgAccess"])
                kg_cls = getattr(mod, "KgAccess", None)
                if callable(kg_cls):
                    self._kg = kg_cls()
                    return self._kg
            except Exception:
                continue
        return None

    def lookup_docs_with_article(
        self, articles: list[str], clauses: list[str] | None = None
    ) -> list[str]:
        """Tra nhanh trong KgAccess/DocumentRegistry các văn bản thực sự có Điều/Khoản này."""
        if not articles:
            return []
        target_art = str(articles[0]).strip()
        target_clause = str(clauses[0]).strip() if clauses else ""
        if not target_art:
            return []

        kg = self._get_kg()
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

    @staticmethod
    def _is_multi_intent(question: str) -> bool:
        try:
            from retrieval.QueryDecomposer import is_multi_intent
            return is_multi_intent(question)
        except Exception:
            return bool(re.search(r";|\bvà\b|\bcũng như\b", question or "", re.IGNORECASE))

    def refine(
        self,
        question: str,
        user_answer: str = "",
        conversation_context: str = "",
    ) -> RefineResult:
        """Phân loại & làm rõ câu hỏi mà không làm biến dạng số hiệu/điều khoản."""
        q = (question or "").strip()
        ans = (user_answer or "").strip()

        if not q:
            return RefineResult(
                status="VAGUE",
                follow_up="Bạn muốn tra cứu vấn đề pháp lý nào?",
            )

        # 1. Lời chào xã giao
        if not ans and is_greeting(q):
            return RefineResult(
                status="GREETING",
                follow_up=GREETING_REPLY,
            )

        # 2. Người dùng đã trả lời làm rõ -> ghép nguyên vẹn ngữ cảnh, không để LLM tự sửa anchor
        if ans:
            merged = f"{q} (Thông tin bổ sung: {ans})"
            return RefineResult(
                status="CLEARED",
                refined_query=merged,
            )

        # 3. Câu đa ý -> chuyển thẳng cho QueryDecomposer.plan() tách Triage từng ý
        if self._is_multi_intent(q):
            return RefineResult(
                status="CLEARED",
                refined_query=q,
            )

        # 4. Câu đơn ngoài phạm vi pháp luật -> trả OUT_OF_DOMAIN, không hỏi lại
        if is_out_of_domain(q):
            return RefineResult(
                status="OUT_OF_DOMAIN",
                refined_query=q,
                follow_up=OOD_REPLY,
                choices=[],
            )

        # 5. Kiểm tra anchor điều khoản / số hiệu văn bản bằng extract_anchors chuẩn
        anchors = extract_anchors(q)
        has_provision = bool(anchors.articles or anchors.clauses or anchors.points)
        has_doc = bool(anchors.doc_numbers) or _has_specific_named_law(q)

        if has_provision and not has_doc:
            kg_choices = self.lookup_docs_with_article(anchors.articles, anchors.clauses)
            art_label = f"Điều {anchors.articles[0]}" if anchors.articles else "điều khoản này"
            return RefineResult(
                status="VAGUE",
                follow_up=f"Bạn muốn tra cứu {art_label} của văn bản pháp luật nào?",
                choices=kg_choices,
            )

        if has_doc or has_provision:
            return RefineResult(
                status="CLEARED",
                refined_query=q,
            )

        # 6. Câu ngắn, không có anchor cụ thể -> hỏi LLM phân loại (chỉ lấy câu hỏi + options, giữ nguyên query)
        if self.llm is not None and getattr(self.llm, "name", "") not in ("none", ""):
            try:
                setter = getattr(self.llm, "set_purpose", None)
                if callable(setter):
                    setter("query_refine")
                docs_block = ""
                if self.allowed_documents:
                    docs_block = (
                        "\n=== DANH SÁCH VĂN BẢN CÓ SẴN ===\n"
                        + "\n".join(f"- {d}" for d in self.allowed_documents)
                    )
                prompt = f"{_CLARIFY_ONLY_PROMPT}{docs_block}\n\n=== CÂU HỎI ===\n{q}\n\n=== JSON ==="
                data = parse_refiner_json(str(self.llm.complete(prompt) or ""))
                if isinstance(data, dict):
                    st = str(data.get("status") or "").strip().upper()
                    if st == "OUT_OF_DOMAIN":
                        return RefineResult(
                            status="OUT_OF_DOMAIN",
                            refined_query=q,
                            follow_up=OOD_REPLY,
                            choices=[],
                        )
                    if st == "VAGUE":
                        asked = str(data.get("question") or "").strip()
                        raw_opts = data.get("options") if isinstance(data.get("options"), list) else []
                        filtered_opts = _filter_choices_against_allowed(raw_opts, self.allowed_documents)
                        if asked:
                            return RefineResult(
                                status="VAGUE",
                                follow_up=asked,
                                choices=filtered_opts,
                            )
            except Exception:
                pass

        if len(q.split()) <= 5:
            return RefineResult(
                status="VAGUE",
                follow_up=(
                    "Bạn vui lòng nêu rõ hơn tình huống cụ thể, loại hình doanh nghiệp "
                    "hoặc sắc thuế đang quan tâm để hệ thống tra cứu chính xác?"
                ),
                choices=[],
            )

        return RefineResult(
            status="CLEARED",
            refined_query=q,
        )


__all__ = [
    "GREETING_PATTERNS",
    "GREETING_REPLY",
    "OOD_PATTERNS",
    "OOD_REPLY",
    "QueryRefiner",
    "RefineResult",
    "is_greeting",
    "is_out_of_domain",
    "parse_refiner_json",
]