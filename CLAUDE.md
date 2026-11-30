# CLAUDE.md — AgentLaw

Trợ lý pháp lý doanh nghiệp & thuế Việt Nam (legal QA). Mục tiêu là trả lời có căn cứ, fail-closed khi thiếu bằng chứng.

## 1. Project overview và tài liệu

- Phạm vi: tra cứu pháp luật doanh nghiệp và thuế Việt Nam.
- Công nghệ chính: FastAPI, LangGraph-like orchestration, BGE-M3/FAISS, BGE Reranker, Neo4j/Graphiti, LLM Luna, React/IndexedDB.
- Tài liệu cần đọc theo task:
  - `PLAN.md`: kế hoạch triển khai và các boundary kiến trúc hiện tại.
  - `IMPLEMENTATION_PLAN.md`: audit/roadmap cũ; đối chiếu khi task liên quan.
  - `src/agents/planner_prompt.md`: Unified Planner system prompt.
  - `src/agents/planner_skills.py`: parser, validator và pure utilities của Planner.
- Không in hoặc commit secrets trong `.env`, credentials hay settings local.

## 2. Luồng kiến trúc hiện tại

Luồng tổng quát:

```text
User input
  → QueryDecomposer.plan()
  → Unified Planner output
  → Scope Safety Gate
  → Orchestrator.run(planner_output, safety_result)
      → merge execution eligibility
      → verify anchor với Registry/KG
      → chọn lane
  → Fast-track hoặc Retrieval
  → Evidence / synthesis / response ở các bước hậu lane
```

### Ownership

- `src/agents/QueryDecomposer.py`: Unified Planner; nhận user query và conversation state, gọi Luna một lần, xử lý interaction/context/intent/scope/clarification/rewrite và trích xuất `anchor_candidates`.
- `src/agents/planner_skills.py`: load/build prompt, parse/validate Planner contract và pure anchor/date utilities. Không chọn lane, không verify KG, không gọi LLM phụ.
- Scope Safety Gate: policy boundary cho scope theo từng intent. `IN_DOMAIN` pass-through; OOD rõ không probe; scope chưa chắc chắn có thể bounded-probe theo `PLAN.md`.
- `src/agents/Orchestrator.py`: nhận Planner output sau Safety Gate; merge eligibility, verify anchor, kiểm tra Registry/KG, chọn Fast-track/Retrieval và điều phối hậu lane.
- `src/agents/LegalRetrieval.py`: execution/retrieval sau khi lane đã được chọn; không phải semantic Planner owner.
- `src/agents/WebSearchAgent.py`, `ConflictResolver.py`: các bước hậu retrieval khi policy cho phép.

Planner chỉ phát hiện candidate; `anchor_candidates` không chứng minh văn bản/provision tồn tại. Orchestrator mới là owner của anchor verification và lane selection. Không dùng `LegalRetrieval.plan_question()` làm entrypoint Planner mới.

## 3. Cấu trúc repository

```text
api_server.py        FastAPI bridge
src/agents/          Planner, Orchestrator, LegalRetrieval, Web, KG access, tracing
src/graph/           Neo4j/KG construction, loading và materialization
src/retrieval/       Vector store, reranking và utilities hậu lane
src/utils/           Prompt và shared utilities
data/                Metadata, raw/processed documents, chunks, indexes, logs
docs/                Project documentation
tests/                Unit/integration tests và offline fixtures
evaluation/          Benchmark và evaluation artifacts
scripts/             CLI, ingestion và operational tools
frontend/            React client
tools/               Development/support tools
```

Nguồn dữ liệu pháp lý chính nằm trong `data/metadata/`, đặc biệt Registry và document relations. Không tự chạy ingestion, build index/KG hoặc benchmark nếu chưa được yêu cầu.

## 4. Nguyên tắc kiến trúc bất biến

- Unified Planner gọi Luna một lần mỗi user turn; không thêm LLM call phụ cho clarification, rewrite hoặc route.
- Planner không verify Registry/KG, không tạo node ID và không chọn lane.
- Orchestrator không semantic-parse lại query bằng authority cũ.
- Anchor candidate khác anchor đã verify.
- Verified anchor + KG node mới được Fast-track; không dùng cosine/reranker threshold để quyết định Fast-track.
- Anchor thiếu/chưa verify hoặc KG lookup không có node phải fallback Retrieval.
- Multi-intent xử lý độc lập; một intent OOD không chặn intent hợp lệ khác.
- Reranker score không được dùng để kết luận OOD.
- Evidence phải giữ provenance và phân biệt Primary Evidence với Legal Context.
- Phân biệt ngày ban hành, ngày hiệu lực và thời điểm áp dụng; sửa đổi một phần không đồng nghĩa hết hiệu lực toàn văn.
- Web là nguồn không tin cậy; phải đối chiếu với nguồn nội bộ/VBPL.

## 5. Engineering rules

- Sửa root cause tại đúng tầng; không hardcode theo câu hỏi mẫu và không nhân bản logic giữa Orchestrator/API/frontend.
- Không tự thay đổi kiến trúc, API contract, state schema, prompt, model/provider hoặc thứ tự xử lý khi chưa phân tích ảnh hưởng và được duyệt.
- Nếu đề xuất lệch tầng, thừa hoặc thiếu, phải nêu rõ nguyên nhân và phương án.
- Sửa module nào thì chạy `py_compile` hoặc targeted test cho module đó.
- Khi chưa đủ thông tin, báo phần chưa xác minh thay vì tự mở rộng phạm vi.

## 6. Testing và verification

- Ưu tiên targeted/offline tests; phân biệt lỗi code, dữ liệu và môi trường.
- Không gọi test fail là bug code khi chưa xác định baseline.
- Sau mỗi phase báo file sửa, test đã chạy/kết quả và phần chưa xác minh.
- Không tự chuyển phase khi chưa được user duyệt.
- Test boundary phải kiểm tra đúng ownership và call flow trước khi kiểm tra answer/evidence quality.

## 7. Legal và data integrity

- Không bịa số hiệu văn bản, điều khoản hoặc URL.
- Thiếu căn cứ phải báo rõ `NO_EVIDENCE`.
- Không in API key, password hoặc nội dung `.env` ra chat/log.

## Ngôn ngữ

Phản hồi cho user chỉ dùng Tiếng Việt và English (thuật ngữ, tên code). Không dùng ngôn ngữ khác.
