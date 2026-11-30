# Phase 2 — Unified Planner → Scope Safety Gate → Orchestrator Lane Decision

## 1. Trạng thái và phạm vi

Phase 2 đã hoàn tất việc đồng bộ boundary kiến trúc và code flow đến lane decision. Phase này chỉ kiểm tra đường đi, contract và quyết định lane; chưa kiểm tra chất lượng câu trả lời pháp lý.

```text
User input
  ↓
QueryDecomposer.plan()
  ├─ gọi Unified Planner / Luna một lần
  ├─ xử lý interaction và context
  ├─ tách intent
  ├─ xác định scope
  ├─ clarification / query rewriting
  └─ trích xuất anchor candidates
  ↓
Planner output
  ↓
Scope Safety Gate
  ├─ xử lý theo từng intent
  ├─ IN_DOMAIN → pass-through
  ├─ OUT_OF_DOMAIN rõ → không probe, giữ OOD
  ├─ OUT_OF_DOMAIN đáng nghi → bounded probe
  ├─ AMBIGUOUS → bounded probe
  └─ UNKNOWN → bounded probe
  ↓
Orchestrator.run(planner_output, safety_result)
  ├─ merge execution eligibility
  ├─ lọc intent được phép thực thi
  ├─ verify_anchor()
  └─ choose_lane()
       ├─ Fast-track
       └─ Retrieval
  ↓
Kết thúc boundary Phase 2
```

Phase 2 không yêu cầu:

- LegalRetrieval execution thực tế;
- chất lượng câu trả lời;
- evidence correctness;
- rerank, synthesis, Graphiti hoặc Web;
- gap-fill;
- full regression test;
- test live KG/Web.

## 2. Trách nhiệm module

### `src/agents/QueryDecomposer.py`

Unified Planner duy nhất:

- Nhận user question và conversation state.
- Gọi Luna đúng một lần cho mỗi user turn.
- Tạo planner output theo contract `unified_v1`.
- Xử lý interaction, context, intent, scope, clarification và query rewriting.
- Trích xuất `anchor_candidates`.
- Không verify Registry/KG, không tạo node ID và không chọn lane.

### `src/agents/planner_skills.py`

Chỉ cung cấp:

- load/build Planner prompt;
- parse và validate JSON contract;
- extract anchor candidates;
- parse temporal constraints;
- pure anchor/date utilities.

Không làm route, fast-track, retrieval, KG verification hoặc LLM call phụ.

### Scope Safety Gate

- Chạy theo từng `intent_id`.
- `IN_DOMAIN`: pass-through, không probe.
- `OUT_OF_DOMAIN` rõ: giữ OOD, không probe.
- `OUT_OF_DOMAIN` đáng nghi: bounded probe.
- `AMBIGUOUS`: bounded probe.
- `UNKNOWN`: bounded probe.
- Có counter-evidence mạnh ở scope chưa chắc chắn: chuyển hiệu lực thành `IN_DOMAIN`, cho phép xét lane.
- Không có evidence: giữ trạng thái chưa chắc chắn tương ứng; không xác nhận OOD.
- Probe lỗi: không dùng lỗi làm bằng chứng OOD và không execute.
- Một intent OOD không chặn intent hợp lệ khác.

### `src/agents/Orchestrator.py`

Nhận Planner output sau Safety Gate:

```python
run(
    planner_output,
    safety_result,
    conversation_state=None,
    query_time="",
)
```

Chịu trách nhiệm:

- `merge_execution_eligibility()` theo `intent_id`;
- lọc intent được phép thực thi;
- `verify_anchor()` bằng `anchor_candidates` của Planner;
- kiểm tra Registry/KG;
- `choose_lane()`;
- trả lane decision `fast_track` hoặc `retrieval`.

Orchestrator không gọi Planner, không semantic-parse lại query và không dùng route-classify/cosine/reranker score để chọn lane.

### `src/agents/LegalRetrieval.py`

Execution backend sau khi lane đã được chọn ở phase tiếp theo. `LegalRetrieval.plan_question()` không thuộc luồng mục tiêu Phase 2 và đã được loại khỏi integration path.

## 3. Planner contract và eligibility

Planner output phải có:

```text
planner_contract = unified_v1
interaction_type
scope
clarity
original_query
resolved_query
intents[]
```

Mỗi intent phải có:

```text
intent_id
original_sub_query
resolved_query
scope
clarity
intent_type
legal_group_candidates
anchor_candidates
clarification_required
```

### Eligible

Intent được xét anchor/lane khi:

```text
scope = IN_DOMAIN
clarification_required = false
```

hoặc:

```text
scope ban đầu = OUT_OF_DOMAIN / AMBIGUOUS / UNKNOWN
Safety Gate = COUNTER_EVIDENCE_FOUND
```

### Không eligible

```text
OUT_OF_DOMAIN rõ
UNKNOWN không có counter-evidence
AMBIGUOUS không có counter-evidence
NOT_APPLICABLE
clarification_required = true
probe lỗi
```

### Lane decision

```text
verified anchor + KG node
  → fast_track

anchor thiếu hoặc chưa verify
  → retrieval

anchor verified nhưng KG lookup rỗng/lỗi
  → retrieval fallback
```

Fast-track không dựa trên cosine threshold, reranker score hoặc route-classify LLM.

## 4. Những thay đổi đã hoàn thành

### QueryDecomposer

- Đã bỏ dependency lỗi `MAX_ROUNDS`.
- Đã bổ sung import cần thiết cho fallback parser.
- Đã gọi `validate_planner_output()` sau parse.
- Output invalid được đánh dấu bằng `planner_error` và không được coi là contract hợp lệ.
- Đã bỏ fallback tự suy luận greeting khi không có LLM.
- Đã giữ một lần gọi Unified Planner và contract `unified_v1`.

### Orchestrator

- Đã thêm `merge_execution_eligibility()`.
- Đã thêm `execute_plan()` cho boundary lane decision.
- `verify_anchor()` nhận anchor candidates từ Planner.
- `choose_lane()` nhận kết quả verification, không tự verify lại.
- Đã loại semantic reclassification khỏi boundary mới.
- Đã loại greeting helper, planner resume cũ và context rewrite cũ khỏi boundary `run()`.
- Đã đổi `run()` để nhận `planner_output` và `safety_result`.
- Đã cập nhật Scope Safety Gate để probe `AMBIGUOUS` và `UNKNOWN`.

### LegalRetrieval

- Đã xóa adapter `plan_question()` khỏi luồng mục tiêu.

## 5. Kiểm tra đã thực hiện

Đã xác nhận import:

```text
QueryDecomposer import OK
```

Đã compile thành công:

```text
src/agents/QueryDecomposer.py
src/agents/Orchestrator.py
src/agents/LegalRetrieval.py
```

Test boundary Phase 2 chưa chạy chính thức.

## 6. Hướng test boundary Phase 2

Dùng **một file JSONL fixture duy nhất** và một runner chung. Không chia thành ba lớp test riêng vì tất cả scenario kiểm tra cùng một pipeline:

```text
User input
  → QueryDecomposer.plan()
  → planner_output
  → scope_safety_gate()
  → Orchestrator.run(planner_output, safety_result)
  → eligibility / verify_anchor / choose_lane
```

Test chỉ assert flow events, contract, scope, probe call và lane decision; không assert answer/evidence/content.

### Scenario được chốt

#### A — Multi-intent trong domain

Một intent đầy đủ thông tin và một intent mơ hồ/clarification.

Kiểm tra:

- Planner tách đúng hai intent.
- Intent rõ vẫn được xử lý độc lập.
- Intent mơ hồ không chặn intent rõ.
- Intent mơ hồ không được verify anchor/chọn lane nếu chưa đủ điều kiện.

#### B — Mixed scope

Một intent `OUT_OF_DOMAIN` và một intent `IN_DOMAIN`.

Kiểm tra:

- Scope được gắn theo từng intent.
- OOD không chặn intent pháp lý.
- Intent IN_DOMAIN vẫn đi qua verify/lane.
- Intent OOD rõ không probe và không đi lane.

#### C — Conversation hai turn

```text
Turn 1: greeting
Turn 2: câu hỏi pháp lý hoặc OOD
```

Kiểm tra:

- Planner được gọi cho từng turn.
- Greeting có interaction phù hợp và `NOT_APPLICABLE`.
- Greeting không tạo legal context giả.
- Turn 2 vẫn đi qua Planner → Safety Gate → Orchestrator.

#### E — KG fallback

Planner trích xuất anchor nhưng KG không trả node.

Kiểm tra:

```text
anchor verification không đủ để fast-track
→ lane = retrieval
```

Không kiểm tra kết quả retrieval.

#### G — Invalid Planner contract

Planner trả output thiếu hoặc sai field bắt buộc.

Kiểm tra:

- Validator phát hiện lỗi.
- Output lỗi không được coi là `unified_v1` hợp lệ.
- Không đưa contract lỗi vào lane decision.

#### I — UNKNOWN probe

Planner trả `scope = UNKNOWN`.

Kiểm tra tối thiểu:

- Planner gắn đúng `UNKNOWN`.
- Safety Gate nhận đúng `intent_id`.
- Safety Gate thực hiện bounded probe.
- Không cần assert answer hoặc lane.

`AMBIGUOUS` đã được bao phủ bởi intent mơ hồ trong Scenario A, không tạo scenario riêng. Scenario D và F không thêm vì logic đã được bao phủ bởi A/E.

## 7. Trạng thái sau Phase 2

| Hạng mục | Trạng thái |
|---|---|
| Unified Planner một lần gọi | Đã triển khai |
| Planner contract và validation | Đã triển khai |
| Anchor candidates | Đã có |
| Scope Safety Gate | Đã triển khai |
| Probe `AMBIGUOUS`/`UNKNOWN` | Đã triển khai |
| Merge execution eligibility | Đã triển khai |
| Verify anchor boundary | Đã triển khai |
| KG lane decision | Đã triển khai |
| Fast-track/Retrieval decision | Đã triển khai |
| `LegalRetrieval.plan_question()` | Đã loại khỏi luồng mục tiêu |
| Boundary JSONL test | Chưa chạy chính thức |
| LegalRetrieval execution | Phase sau |
| Answer/evidence quality | Phase sau |
