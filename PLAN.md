# Phase 2 — Hai luồng, Unified Planner (6 Skill / 1 Prompt), Scope Safety Gate, module consolidation

## Context

AgentLaw chốt kiến trúc hai execution lane theo từng intent:

```text
User Query + Conversation State
  → Unified Planner (Luna, MỘT lần gọi — QueryDecomposer.py + planner_prompt.md)
  → Scope Safety Gate (policy, bounded counter-evidence probe)
  → Orchestrator (verify anchor, chọn lane, fallback, tổng hợp, cập nhật conversation state)
  → Fast-track  |  Retrieval
      (verified anchor → Graphiti/KG direct,   (Primary → rerank → Related
       không Top-K/rerank)                       → Evidence Eval → Synthesis)
```

Nguyên tắc bất biến:

- Unified Planner (module thực tế: `src/agents/QueryDecomposer.py`) là nơi duy nhất quyết định semantic scope: `IN_DOMAIN` / `OUT_OF_DOMAIN` / `AMBIGUOUS` / `UNKNOWN` (kèm `NOT_APPLICABLE` cho greeting/thanks/bye).
- Planner là MỘT lần gọi Luna: 6 Skill là 6 section trong 1 System Prompt, KHÔNG phải 6 module, KHÔNG phải 6 lần gọi, KHÔNG thêm LLM call phụ (gộp hết clarification/rewrite/triage call riêng hiện có).
- Planner KHÔNG tự kết luận văn bản/provision tồn tại trong Registry/KG; anchor chỉ là candidate; không chọn lane, không tạo node id, không verify.
- Orchestrator là owner DUY NHẤT của verify anchor + chọn lane + fallback (không còn AnchorVerifier/QueryRouter làm authority riêng; route-classify LLM call của AnchorVerifier bị bỏ).
- Fast-track: anchor verified + truy vấn Graphiti/KG trả được node → evidence. Không vector, không Top-K, không reranker, không cosine gate. Không lấy được node (dù anchor đã verify) → fallback Retrieval, KHÔNG trả rỗng như thành công.
- Reranker score không được phân loại OOD; OOD chỉ từ Planner (+ Safety Gate).
- Multi-intent xử lý độc lập theo từng intent; một intent OOD không làm mất intent hợp lệ khác.
- Related Evidence không trộn vào pool rerank của Primary Evidence.
- Conversation context: state tổng quát per phiên (3 khối `pending` / `legal_context` / `last_interaction`), Orchestrator cập nhật bằng MỘT hàm duy nhất, Planner đọc kèm current_query. Việc phân biệt câu mới / câu bổ sung / trả lời wizard nằm trong prompt Planner (thủ tục quyết định 3 bước), không phải code case-by-case.
- "Thiếu dữ kiện ≠ OOD": thiếu số hiệu vb / Điều-Khoản / sắc thuế / mốc thời gian → `IN_DOMAIN + NEEDS_CLARIFICATION` (hoặc `AMBIGUOUS/UNKNOWN`), không phải OOD.

PLAN.md giữ vai trò kế hoạch triển khai Phase 2, đồng bộ với `AGENTLAW_IMPLEMENTATION_ROADMAP.md`.

## Tầng 1 — Unified Planner (QueryDecomposer + planner_prompt.md + planner_skills.py)

### 6 Skill (6 section của 1 System Prompt)

| # | Skill | Nhiệm vụ |
|---|---|---|
| 1 | Interaction Classification | `GREETING/THANKS/GOODBYE/NORMAL_QUERY/CLARIFICATION_RESPONSE/CONTEXTUAL_FOLLOW_UP`; độc lập với scope; GREETING/THANKS/GOODBYE → `scope=NOT_APPLICABLE`, không sinh legal context |
| 2 | Context Understanding | Đọc conversation state tổng quát (không dump lịch sử); thủ tục 3 bước: (B1) `pending.active=true` và câu hiện tại giải quyết được missing_fields → `CLARIFICATION_RESPONSE`; (B2) pending tắt + câu ngắn/đại từ + `legal_context.active=true` → `CONTEXTUAL_FOLLOW_UP` (gộp resolved_query từ subject/topics/anchor_refs có sẵn, không suy thêm); (B3) còn lại → `NORMAL_QUERY`; câu ngắn/mơ hồ không context → `UNKNOWN + clarification`. Greeting lượt trước KHÔNG sinh legal context |
| 3 | Clarification Handling | Wizard = output của Planner khi intent in-domain nhưng thiếu dữ kiện; 1 câu hỏi + 2–4 options sát trọng tâm; không hỏi cho intent OOD; thiếu dữ kiện ≠ OOD |
| 4 | Query Understanding | Tách single/multi-intent; giữ nguyên chủ thể/đối tượng/hành vi/mốc thời gian; mỗi intent có `intent_id`; không bịa intent; intent độc lập (một OOD không kéo intent khác) |
| 5 | Scope Classification | 4 trạng thái + NOT_APPLICABLE; phạm vi dữ liệu ưu tiên = 4 nhóm pháp lý thật (`doanh_nghiep`, `thue_gtgt`, `thue_tndn`, `quan_ly_thue` — truyền động từ registry, ví dụ chỉ mang tính tham khảo, không phải keyword list đóng) |
| 6 | Query Rewriting | `original_query → resolved_query` (ghép với pending/legal context hợp lệ); không bịa số hiệu/Điều-Khoản; không đổi chủ thể; phát `anchor_candidates`; không kết luận anchor tồn tại trong KG |

### File prompt/skill

- `src/agents/planner_prompt.md` (mới): 1 System Prompt duy nhất gồm 6 skill section + vai trò + phạm vi 4 nhóm + nguyên tắc scope + quy tắc context + output contract + ví dụ (ghi rõ: tham khảo, không đầy đủ, không bắt buộc, không dùng làm keyword classifier).
- `src/agents/planner_skills.py` (mới, adapter kỹ thuật — KHÔNG phải 6 skill runtime): đọc `planner_prompt.md`; ráp runtime context; JSON parser (thay `parse_refiner_json`); schema output + validate.
- `QueryDecomposer.py`: giữ làm module Planner; bỏ OOD regex post-check (chỉ Planner + Safety Gate quyết định OOD); tách phần gap-filling (`fill()`) về Retrieval/Evidence Coverage.

### Planner output (execution contract)

```json
{
  "interaction_type": "GREETING|THANKS|GOODBYE|NORMAL_QUERY|CLARIFICATION_RESPONSE|CONTEXTUAL_FOLLOW_UP",
  "scope": "NOT_APPLICABLE|IN_DOMAIN|OUT_OF_DOMAIN|AMBIGUOUS|UNKNOWN",
  "clarity": "CLEAR|NEEDS_CLARIFICATION|UNCERTAIN",
  "original_query": "...",
  "resolved_query": "...",
  "clarification_required": false,
  "clarification_question": "",
  "intents": [{
    "intent_id": "...",
    "original_sub_query": "...",
    "resolved_query": "...",
    "scope": "...",
    "clarity": "...",
    "intent_type": "tra_cuu|hieu_luc|so_sanh|time_travel|chinh_xac|other",
    "legal_group_candidates": ["doanh_nghiep|thue_gtgt|thue_tndn|quan_ly_thue"],
    "anchor_candidates": {"document_numbers": [], "document_names": [],
                          "articles": [], "clauses": [], "points": [], "dates": []},
    "clarification_required": false,
    "clarification_question": ""
  }]
}
```

Planner KHÔNG trả: `route`, `anchor_verified`, `node_exists`, `target_node_ids`, `fast_track/retrieval`, rerank decision. Các trường này do Orchestrator tạo sau verify.

### Conversation state (do Orchestrator lưu, Planner đọc)

```json
{
  "pending": {
    "active": false,
    "intent_ids": [],
    "original_question": "",
    "clarification_question": "",
    "missing_fields": []
  },
  "legal_context": {
    "active": true,
    "subject": "...",
    "topics": ["..."],
    "anchor_refs": {"documents": [], "articles": [], "clauses": []},
    "last_resolved_query": "...",
    "last_turn_scope": "IN_DOMAIN"
  },
  "last_interaction": "NORMAL_QUERY"
}
```

- Không code nhánh riêng cho từng case (greeting, wizard, follow-up, câu mới) — các case phát sinh tự động từ state + thủ tục 3 bước trong prompt.
- Greeting: `last_interaction=GREETING`, không chạm `legal_context`/`pending` → câu sau luôn xử lý theo B3.
- Wizard: `pending.active=true`; trả lời đúng → B1; user bỏ qua wizard hỏi câu mới → B3, `legal_context` cập nhật theo chủ đề mới.
- Token có giới hạn: 1 subject + ≤3 topics + ≤5 anchor refs + 1 last query; chủ đề mới thay, không tích lũy.
- Mở rộng từ `planner_state` hiện có (Orchestrator.py:963–972 đã lưu original_question + pending_intent_ids + options — gần đúng khối `pending`; thêm `legal_context` + `last_interaction`).

## Tầng 2 — Scope Safety Gate

Không đổi so với quyết định trước:

- Policy boundary, KHÔNG phải Planner thứ hai; không gọi Luna lần 2 theo mặc định; không Hard OOD Detector bằng keyword.
- OOD rõ (không tín hiệu đáng nghi) → giữ OOD theo Planner (`scope_source = planner`), không tốn probe.
- OOD đáng nghi (anchor pháp lý / mốc thời gian / ngữ cảnh hội thoại / mixed intent) → bounded counter-evidence probe nội bộ (dense retrieval trước; optional rerank; KHÔNG Graphiti, KHÔNG gap-fill, KHÔNG synthesis, KHÔNG Web; opt-in theo tín hiệu).
- Probe rỗng + OOD đáng nghi → `UNKNOWN` + clarification ngắn (không xác nhận OOD, `ood_verified_independently=false`).
- Probe tìm evidence mạnh → `REJECT_OOD` → intent đi Retrieval. Lỗi probe không phải bằng chứng OOD.
- Trả `COUNTER_EVIDENCE_FOUND | NO_COUNTER_EVIDENCE | RETRIEVAL_ERROR`, không trả `is_ood`; per-intent (probe mang `intent_id`).
- Ngưỡng "evidence mạnh" chưa chốt số; cân nhắc reranker sau khi có dữ liệu kiểm thử; KHÔNG áp `FAST_TRACK_THRESHOLD=0.70`/`ABSTAIN_THRESHOLD=0.5`.

## Tầng 3 — Orchestrator (verify + lane + state)

- Nhận Planner output; lấy anchor từ `original_query + resolved_query + anchor_candidates`, đối chiếu lại trước khi verify.
- Verify-by-level deterministic (chuyển về từ `AnchorVerifier.py`): registry (vb tồn tại) → node đúng cấp trên ĐÚNG văn bản (R5 anti-trùng-số) → đúng cấp Điều/Khoản/Điểm (R4) → fallback §4.3 (chỉ khi điều chưa có khoản + có thân điều); anchor chết KHÔNG cho semantic search thay; provision thiếu vb không tự map; intent UNRESOLVED không kéo thụt intent khác.
- Chọn lane theo intent:
  - Verified anchor + Graphiti/KG trả được node → **Fast-track** (truy vấn thẳng node, kèm status note; không vector/rerank; câu "hiện hành/mới nhất" không dùng fast-track nội dung cũ).
  - Fast-track không lấy được node → **fallback Retrieval** (không trả rỗng như thành công).
  - Thiếu anchor / anchor chết / câu hỏi mở / in-domain không đủ điều kiện → **Retrieval** (không thiếu anchor ≠ OOD).
- Bỏ `FAST_TRACK_THRESHOLD`/dense confidence làm điều kiện fast-track.
- Bỏ OOD keyword classifier (QueryRefiner) và `_is_clearly_in_domain` override ngược (LegalRetrieval:1038) — OOD chỉ từ Planner + Safety Gate.
- Cập nhật conversation state bằng MỘT hàm `update_state(prev, planner_output, execution_result)`: đặt/gỡ `pending` theo `clarification_required`; gộp `legal_context` từ resolved_query + anchor_candidates; ghi `last_interaction`.
- Fast-track/Retrieval theo từng intent độc lập; tổng hợp theo intent.

## Sub-phase Phase 2

Giữ:
- **2.1** KG relation lookup dedup.
- **2.2** Reranker double-pass decision.
- **2.3** Graphiti và OOD ordering.

Cập nhật:
- **2.4 Unified Planner (6 Skill / 1 Prompt / 1 Luna call) + Planner→Orchestrator contract + conversation state.**
  Tạo `planner_prompt.md` (6 skill section, ví dụ tham khảo, phạm vi 4 nhóm truyền động từ registry) + `planner_skills.py` (loader, JSON parser thay `parse_refiner_json`, schema/validate). Chuẩn hóa output: `interaction_type`, 4 scope + NOT_APPLICABLE, `clarity`, per-intent (intent_id, resolved_query, anchor_candidates, legal_group_candidates, clarification), `AMBIGUOUS` → clarification (không retrieval đoán ý). Bỏ triage 3-trạng-thái cũ, LLM call riêng (triage → 1 call; clarification call, rewriter call, `_CLARIFY_ONLY_PROMPT`, `route_classify_prompt` của AnchorVerifier đều gộp/bỏ). Định nghĩa conversation state 3 khối + hàm update duy nhất ở Orchestrator. Bỏ OOD regex post-check trong QueryDecomposer. Prereq của Safety Gate.
- **2.5 Scope Safety Gate** (như Tầng 2 ở trên; không đổi).
- **2.6 Orchestrator owns anchor verification + lane execution.** Chuyển verify-by-level của `AnchorVerifier.py` vào Orchestrator (giữ nguyên invariant R4/R5/fallback §4.3); chuyển route/execution của `QueryRouter.py` vào Orchestrator (bỏ cosine gate fast-track); Fast-track = verified anchor + KG/Graphiti direct + fallback Retrieval khi node rỗng/lỗi; per-intent lane decision có provenance (route + lý do + trạng thái anchor).
- **2.7 Primary/Related Evidence separation** (như cũ): Related không vào pool rerank Primary; BGE vắng vẫn giữ Related; low-score in-domain → INSUFFICIENT (không OOD); gộp 2.3 OOD ordering; xóa 2 OOD score gate trong `_synthesize`; tách `fill()` gap-fill khỏi QueryDecomposer về Retrieval/Evidence Coverage.
- **2.8 Module consolidation (audit-driven, bao gồm xóa file).** Audit consumer/dependency/test trước; chuyển utility cần thiết; đồng bộ consumer + test; SAU ĐÓ xóa:
  | File | Xử lý |
  |---|---|
  | `src/retrieval/QueryRefiner.py` | Xóa (semantics gộp vào Planner; `parse_refiner_json` chuyển sang `planner_skills.py`; OOD keyword, LLM clarify, KG lookup, user-answer concat, greeting layer — bỏ hết) |
  | `src/retrieval/QueryUnderstanding.py` | Xóa (parser regex anchor/date giữ lại nếu Orchestrator/Retrieval còn cần — chuyển thành utility nội bộ, không còn là semantic decision authority) |
  | `src/retrieval/AnchorVerifier.py` | Xóa (verify-by-level chuyển vào Orchestrator; route_classify LLM call bỏ) |
  | `src/retrieval/QueryRouter.py` | Xóa (route/execution chuyển Orchestrator; helper `vb_key`/`anchor_node_ids` chuyển nếu còn dùng) |
  | `QueryDecomposer.py` | Giữ (Unified Planner; tách `fill()` đi) |
  | `prompts.py` | Giữ `LEGAL_SYSTEM_PROMPT`, `WEB_AGENT_SYSTEM_PROMPT`, `CONFLICT_SYSTEM_PROMPT` (hậu Planner); Bỏ `CLARIFICATION_SYSTEM_PROMPT`, `TRIAGE_PLAN_SYSTEM_PROMPT`, `build_clarification_prompt`, `build_triage_plan_prompt` (thay bằng planner_prompt.md + planner_skills.py); `build_rewriter_prompt` bỏ (gộp vào Skill 6); `LEGAL`/`WEB`/`CONFLICT` giữ đến phase khác có làm việc tới |

## Execution order / dependency

```text
2.4 (Planner prompt/skills/contract/state) → 2.5 (Scope Safety Gate)
2.6 (Orchestrator verify + lane, thay AnchorVerifier/QueryRouter) → 2.7 (primary/related, gộp 2.3)
2.1, 2.2: chạy độc lập nếu không trùng code (2.2 nên chờ 2.7 vì 2.7 gộp OOD ordering)
2.8 (consolidation + xóa file): cuối, sau 2.5/2.6/2.7 ổn định; audit trước, xóa sau
```

## Verification (khi triển khai)

- Greeting → `NOT_APPLICABLE`, không đi Safety Gate/Retrieval; lượt sau greeting luôn `NORMAL_QUERY` (legal_context trống).
- "Còn cái kia thì sao?" có legal_context → `CONTEXTUAL_FOLLOW_UP` + resolved_query gộp; không có context → `UNKNOWN` + clarification, không bịa.
- Wizard: user trả đúng missing_fields → `CLARIFICATION_RESPONSE`, intent khác không bị kéo; user bỏ wizard hỏi mới → `NORMAL_QUERY`, pending gỡ.
- Planner OOD rõ, không tín hiệu đáng nghi → giữ OOD, `scope_source=planner`, không probe.
- OOD đáng nghi + probe rỗng → `UNKNOWN` + clarification ngắn; evidence mạnh → REJECT_OOD → Retrieval.
- Fast-track: verified anchor + node có → trả evidence + status note; node rỗng/lỗi → fallback Retrieval (không thành công rỗng); không vector/rerank/cosine gate.
- Missing provision ≠ OOD: intent thiếu anchor vẫn đi Retrieval khi Planner không đánh OOD.
- Multi-intent: intent OOD không làm mất intent hợp lệ; probe/lane mang `intent_id`.
- Planner output không chứa `route`/`anchor_verified`/`node_exists`; các trường đó chỉ Orchestrator tạo.
- 2.8: sau xóa 4 file, full test suite pass; không module nào còn import `QueryRefiner`/`QueryUnderstanding`/`AnchorVerifier`/`QueryRouter` (trừ utility đã chuyển).

## Files

- `src/agents/QueryDecomposer.py`: Unified Planner (triage/clarification/rewrite/anchor → 1 call); tách `fill()`.
- `src/agents/planner_prompt.md` (mới): 6 skill section + prompt + ví dụ tham khảo + output contract.
- `src/agents/planner_skills.py` (mới): load prompt, ráp runtime context, parser/validate JSON, schema.
- `src/agents/Orchestrator.py`: verify anchor (từ AnchorVerifier), lane decision + execution boundary (từ QueryRouter), fallback, `update_state()`, bỏ override OOD cũ.
- `src/agents/LegalRetrieval.py`: `_final_rerank`, `_enrich_with_graph_relations`, 2 OOD score gates, `fill()` (gap-fill), bỏ `_is_clearly_in_domain`.
- `src/agents/prompts.py`: giữ LEGAL/WEB/CONFLICT; bỏ CLARIFICATION/TRIAGE prompt (diện 2.4).
- `src/retrieval/QueryRefiner.py`, `QueryUnderstanding.py`, `AnchorVerifier.py`, `QueryRouter.py`: xóa trong 2.8 sau audit + đồng bộ.
- `src/retrieval/vector_store.py`: `search()` cho bounded counter-evidence probe.
- `tests/*`: cập nhật theo Planner contract mới (interaction_type, 4 scope, anchor_candidates), test conversation state, test fallback fast-track→retrieval, test xóa file.
