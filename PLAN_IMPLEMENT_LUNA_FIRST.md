# Kế hoạch triển khai Luna-first Planner contract

## Context

Raw output từ Luna đã thể hiện semantic phù hợp với các scenario Phase 2, nhưng contract hiện tại trong `planner_skills.py` vẫn dùng các tên/shape cũ (`clarity`, `clarification_required`, `legal_group_candidates`, anchor root hoặc cấu trúc cũ). Validator đang chạy trực tiếp trên raw output, khiến output hợp lệ như greeting bị loại và bị fallback thành `UNKNOWN`. Cần chốt và triển khai một canonical Luna-first contract trước khi đồng bộ Orchestrator.

## Mục tiêu và bất biến

- Dùng Luna-first naming: `domain`, `scope`, `query_status`, `needs_clarification`, `clarification_question`, `original_query`, `resolved_query`, `intent_type`, `subject`, `object`, `anchor_candidates`.
- Root mô tả toàn request; intent mô tả query con. `intent.original_query` không sao chép root.
- `domain` tách biệt `scope`; execution dùng `intent.scope`, không suy scope intent từ root.
- `anchor_candidates` chỉ nằm trong intent, chỉ là candidate; Orchestrator mới verify Registry/KG.
- `READY + needs_clarification=true` và `NEEDS_CLARIFICATION + false` là invalid.
- `UNCERTAIN` có thể có hoặc không clarification; không tự execution-eligible.
- Root `needs_clarification=true` nếu có intent pending theo UX hiện tại; không xóa trạng thái READY của intent khác.
- Greeting/thanks/goodbye: `scope=NOT_APPLICABLE`, `intents=[]`, không synthetic intent.
- Validator phân biệt optional, recoverable và execution-critical; thiếu execution-critical thì fail-closed, không tự điền suy đoán.
- Scenario G chạy offline deterministic, không cố ép Luna trả invalid JSON.

## Phạm vi file

1. `src/agents/planner_prompt.md`
   - Mô tả canonical root/intent schema, enum, anchor shape, required/optional và invariants.
   - Yêu cầu duy nhất `query_status`, `needs_clarification`; không dùng alias cũ trong output.
   - Ghi rõ mixed-intent, greeting và per-intent scope.

2. `src/agents/planner_skills.py`
   - Thay enum/validator cũ bằng Luna-first contract.
   - Thêm pure `normalize_planner_output()` trước validation, chỉ map alias chắc chắn và ghi warnings; không suy execution-critical values.
   - Chuẩn hóa anchor object theo intent: `documents[{number,name}]`, `provisions[{article,clause,point}]`, `dates`.
   - Validate root/intent invariants và root-vs-intent scope combinations.
   - Giữ parser/extract utility cần thiết, không chọn lane/verify KG.

3. `src/agents/QueryDecomposer.py`
   - Parse → normalize → validate canonical contract.
   - Không fallback ghi đè output semantic hợp lệ; không synthetic intent cho `NOT_APPLICABLE`.
   - Lưu planner warnings/error metadata; không tạo execution decision.

4. `src/agents/Orchestrator.py` (chỉ sau khi contract được duyệt và planner layer ổn định)
   - Audit rồi đổi consumer sang `domain`, `query_status`, `needs_clarification`, canonical anchor shape.
   - Giữ execution eligibility là quyết định riêng của Orchestrator; không đổi route architecture ngoài contract migration.
   - Cập nhật state và anchor verification theo anchor intent-level.

5. `tests/test_phase2_boundary.py` và `tests/fixtures/phase2_boundary.jsonl`
   - Cập nhật assert theo schema mới.
   - A/B/C/E/I tiếp tục gọi Luna thật và in raw UTF-8/progress.
   - G chạy offline với malformed/mismatch fixtures: missing execution-critical, invariant conflict, invalid anchor shape.
   - Chỉ assert Planner → Gate → Orchestrator đến lane decision; không assert answer/evidence.

6. Các test/consumer cũ
   - Grep và phân loại consumer legacy trước khi sửa; không xóa/sửa hàng loạt test execution ngoài boundary Phase 2.
   - Báo rõ test legacy cần migration hoặc nằm ngoài phạm vi.

## Thứ tự thực hiện

### Phase 1 — Contract review

- Lập truth table root/intent scope.
- Audit consumer `intent_type`, `domain`, `query_status`, `needs_clarification`, anchor keys.
- Chốt enum mở/đóng cho `intent_type` dựa trên consumer; không tự đóng enum trước evidence.
- Chốt required/optional/execution-critical.

### Phase 2 — Planner layer

- Sửa prompt.
- Implement normalize/validate trong `planner_skills.py`.
- Sửa QueryDecomposer parse flow.
- Chạy `py_compile` và targeted offline contract tests; chưa gọi Luna trong bước kiểm tra deterministic.

### Phase 3 — Boundary consumer

- Đồng bộ Orchestrator sau khi Planner canonical output ổn định.
- Kiểm tra per-intent scope, root clarification gate, anchor verification/lane fallback.
- Chạy static/import checks.

### Phase 4 — Boundary test

- Chạy G offline trước.
- Chạy A/B/C/E/I với Luna thật, `-s`, output progress/raw lưu UTF-8 nếu môi trường cho phép.
- Chạy lại đủ sáu scenario và báo cáo từng raw output, normalized output, safety verdict và lane.

## Verification

- `python -m py_compile src/agents/planner_skills.py src/agents/QueryDecomposer.py src/agents/Orchestrator.py tests/test_phase2_boundary.py`
- Targeted deterministic tests cho validator/normalizer và Scenario G.
- `PYTHONPATH=src python -m pytest tests/test_phase2_boundary.py -q -s` sau khi được phép gọi Luna.
- Kiểm tra không còn consumer boundary dùng tên cũ ngoài compatibility/legacy scope đã ghi nhận.
- Không gọi live Neo4j/Graphiti/Web/benchmark; không đánh giá answer/evidence quality.
