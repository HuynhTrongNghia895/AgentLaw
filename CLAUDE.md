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

## 8. Quy trình thực hiện task

### Trước khi triển khai

Với task có một trong các đặc điểm sau:

- sửa từ 2 file trở lên;
- thay đổi schema, API, prompt, state hoặc architecture;
- thay đổi ownership hoặc behavior ảnh hưởng downstream;
- chưa rõ root cause hoặc có nhiều cách sửa hợp lý;

agent phải:

1. Đọc file task và các file được task tham chiếu trực tiếp.
2. Nêu rõ:
   - behavior hiện tại;
   - root cause đã xác nhận;
   - behavior mong muốn;
   - các file dự kiến sửa;
   - các file xác định không sửa.
3. Đưa ra implementation plan ngắn.
4. Hỏi các điểm còn mơ hồ.
5. Chờ user duyệt trước khi chỉnh sửa.

Task đơn giản, chỉ sửa một file và không thay đổi behavior có thể thực hiện trực tiếp.

### Quyền ưu tiên của task file

- `CLAUDE.md` chứa quy tắc làm việc chung của repository.
- File task chứa mục tiêu, phạm vi, file được phép sửa, giới hạn khám phá, test được phép chạy và acceptance criteria.
- Agent phải tuân thủ các giới hạn cụ thể trong file task.
- File task không được override security rules hoặc architecture invariants.
- Nếu file task mâu thuẫn với quy tắc repository, agent phải dừng và hỏi user.

### Kiểm soát phạm vi

- Không sửa ngoài phạm vi `In scope`.
- Không audit downstream consumer không liên quan.
- Không sửa compatibility code chỉ để làm legacy test pass.
- Nếu cần đọc hoặc sửa file ngoài scope:
  1. dừng trước khi thực hiện;
  2. nêu dependency trực tiếp;
  3. giải thích vì sao file đó cần thiết;
  4. hỏi user có cho phép mở rộng không.
- Vấn đề ngoài scope phải được ghi nhận là `deferred`, không tự xử lý.

### Giới hạn khám phá mặc định

Nếu file task không quy định khác:

- Đọc tối đa 5 file ở vòng đầu.
- Chỉ search trong các thư mục liên quan trực tiếp.
- Tối đa 3 lượt search có giới hạn thư mục.
- Không grep toàn repository.
- Không đọc toàn bộ file lớn nếu chưa xác định đoạn liên quan.
- Không tự audit toàn bộ consumer của một symbol hoặc schema.
- Nếu cần đọc file thứ 6 hoặc search rộng hơn, phải giải thích lý do trước.

### Kiểm thử và verification

- Chỉ chạy test được liệt kê trong file task.
- Nếu file task không liệt kê test, chỉ chạy targeted test trực tiếp liên quan đến behavior đã sửa.
- Chạy `py_compile` cho các module Python đã sửa.
- Không chạy full test suite, benchmark, live Luna, live KG, Web hoặc ingestion nếu chưa được yêu cầu.
- Nếu test fail do vấn đề ngoài scope, không tự sửa; báo rõ và ghi nhận là `deferred`.
- Báo cáo riêng:
  - `passed`;
  - `failed`;
  - `skipped`;
  - `blocked`;
  - `unverified`.
- Không tuyên bố hoàn thành một phase nếu mới chỉ kiểm chứng boundary của phase đó.

### Đơn vị triển khai

- Mỗi phiên implementation chỉ được thực hiện một task/work package được user chỉ định rõ.
- Không tự chuyển sang task kế tiếp dù dependency đã sẵn sàng.
- Trước khi sửa, task file phải có đủ: mục tiêu; current behavior/root cause; target behavior; files bắt buộc đọc; files được phép sửa; files không được sửa; interfaces/contracts; targeted tests; verification; out of scope; deferred items; dependency và điều kiện bắt đầu.
- Nếu task file thiếu thông tin cần thiết hoặc code thực tế mâu thuẫn với plan, phải dừng và hỏi user; không tự suy diễn.
- Nếu cần file ngoài danh sách của task, phải dừng trước khi đọc hoặc sửa và xin phép mở rộng.
- Kết thúc phiên sau verification của task hiện tại và báo cáo trạng thái; không thực hiện task tiếp theo trong cùng phiên nếu user chưa giao rõ.

### Stop conditions

Phải dừng và hỏi user nếu xảy ra một trong các trường hợp sau:

- cần đọc hoặc sửa file ngoài scope;
- interface hoặc behavior thực tế khác với plan;
- thiếu fixture/test để chứng minh behavior mục tiêu;
- phát sinh policy hoặc architecture decision mới;
- task vượt giới hạn một phiên;
- cần thay đổi schema, API, prompt, model/provider hoặc thứ tự xử lý ngoài plan đã duyệt.

### Khi nào phải hỏi lại

Agent phải hỏi user trước khi sửa nếu:

- yêu cầu có từ hai cách hiểu hợp lý trở lên;
- schema hoặc API thay đổi ownership của downstream module;
- test legacy mâu thuẫn với canonical contract hiện tại;
- cần sửa file ngoài scope;
- phải chọn giữa nhiều policy hoặc architecture approach;
- root cause chưa được xác nhận.