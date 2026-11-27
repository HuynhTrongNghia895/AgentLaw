# CLAUDE.md — AgentLaw

Trợ lý pháp lý doanh nghiệp & thuế Việt Nam (legal QA). Chuỗi: `api_server.py` (`POST /api/chat`) → `Orchestrator.run` → `LegalRetrieval.answer` (QueryUnderstanding → Router: Exact/KG | FAISS/BM25 → Graphiti/KG → QueryDecomposer → rerank → synthesis) → optional `WebSearchAgent` + `ConflictResolver` → response `{answer, evidences, citations, clarification, trace}`.

## 1. Project Overview & Documentation Map

- Phạm vi: tra cứu văn bản doanh nghiệp & thuế; không trả lời khi thiếu căn cứ (fail-closed).
- Công nghệ: FastAPI + LangGraph-like orchestration, BGE-M3/FAISS, BGE-Reranker-M3, Neo4j + Graphiti (bi-temporal), LLM Luna (OpenAI-compatible); frontend React + IndexedDB.
- Tài liệu: `IMPLEMENTATION_PLAN.md` (hiện trạng audit + P0/P1/P2 — đọc trước khi sửa pipeline) · `src/agents/prompts.py` (prompt & builders) · `.env` (keys — không bao giờ in nội dung).
- Lệnh: `.venv\Scripts\python.exe -m pytest` · `... scripts\ask.py "..."` · `... -m uvicorn api_server:app --host 127.0.0.1 --port 8000` · frontend: `npm.cmd run dev` (port 5173). Ingestion/build index/build KG/acceptance runner: chỉ chạy khi được yêu cầu.

## 2. Architecture Overview & Repository Structure

Kiến trúc mục tiêu (5 tầng, chi tiết trong tài liệu kiến trúc do user cung cấp): **Query Understanding → Retrieval Router → Evidence Processing → Legal Verification → Answer Synthesis**. Các nguyên tắc bất biến:

- Fast-track KHÔNG dựa cosine; Anchor hợp lệ = validate theo Registry/Neo4j, cosine chỉ dùng semantic path.
- Multi-intent: decompose → mỗi sub-question retrieval độc lập → coverage/gap-fill riêng từng ý.
- Evidence fusion: phân biệt Primary vs Legal Context; Reranker không được loại bằng chứng sửa đổi/bãi bỏ; giữ provenance (node_id, document_id, nguồn: vector/exact/graph).
- Legal Version: 2 cấp Document & Provision; phân biệt `Issue Date`/`Effective Date`; fail-closed khi KG thiếu dữ liệu.
- Web: chỉ kích hoạt có điều kiện (hiệu lực hiện tại, văn bản mới, xung đột, thiếu quan hệ KG); domain restriction, nguồn untrusted.
- Conflict: không chọn theo ngày ban hành mới nhất; kiểm tra cùng văn bản/cùng điều khoản + quan hệ AMENDS/REPLACES/REPEALS + hiệu lực tại thời điểm hỏi.
- Chốt lại: ưu tiên **đúng & kiểm soát bằng chứng trước, tối ưu latency sau**; không thêm Agent mới nếu node/subgraph hiện có đã đủ.

Thư mục chính: `api_server.py` (FastAPI bridge) · `src/agents/` (Orchestrator, LegalRetrieval, QueryDecomposer, WebSearchAgent, ConflictResolver, GraphitiBridge, KgAccess, llm.py, tracing.py) · `src/retrieval/` (QueryUnderstanding, QueryRouter, QueryRefiner, AnchorVerifier, Reranker, embedder, vector_store) · `src/graph/` (Neo4jBuilder/Client, kg/) · `data/metadata/DocumentRegistry.csv` + `DocumentRelations.csv` (source of truth) · `frontend/src/` (App.tsx, services/chatService.ts, db/conversations.ts, types/chat.ts) · `scripts/`, `evaluation/`, `tests/`.

## 3. Engineering Rules & Coding Conventions

- Sửa root-cause tại đúng tầng chịu trách nhiệm; không hardcode riêng câu hỏi mẫu; không thêm logic trùng ở Orchestrator/API/frontend.
- Không tự thay đổi kiến trúc, API contract, state schema, prompt, model/provider hay thứ tự xử lý nếu chưa phân tích ảnh hưởng và user duyệt.
- Proactive challenge: nếu đề xuất của user lệch tầng/thừa/thiếu → cảnh báo kèm nguyên nhân + 2–3 phương án, không làm im lặng.
- Test as you build: sửa module nào → `py_compile`/test targeted module đó ngay.

## 4. Token & Tool Discipline

- Chỉ đọc file liên quan trực tiếp task; ưu tiên đọc đúng function/vùng code, không dump file.
- Không `/init`, không quét repo, không grep/glob rộng khi đã biết vị trí; không đọc lại file đã kiểm tra trong task.
- Không tự spawn subagent; không chạy benchmark/ingestion/build index/build KG khi chưa được yêu cầu.
- Thiếu thông tin → báo rõ phần chưa xác minh, không tự mở rộng phạm vi.

## 5. Testing & Verification

- Ưu tiên targeted tests (vd `pytest tests/test_query_decomposer.py -k multi`); đọc file dữ liệu thật (CSV/JSONL) trước khi viết assertion.
- Phân biệt rõ lỗi code / lỗi dữ liệu / lỗi môi trường (dịch vụ, index thiếu); không gọi test fail là bug code khi chưa có baseline.
- Sau mỗi phase báo: file sửa, test đã chạy + kết quả, phần chưa xác minh; không tự chuyển phase khi user duyệt từng bước.

## 6. Legal & Data Integrity

- Không bịa số hiệu văn bản, điều khoản, URL; thiếu căn cứ → báo thiếu rõ (NO_EVIDENCE).
- Phân biệt ngày ban hành / ngày có hiệu lực / thời điểm áp dụng; sửa đổi một phần ≠ hết hiệu lực toàn bộ.
- Web là untrusted: đối chiếu với nội bộ/VBPL; không in nội dung `.env` (API key, password) ra chat/log.

## Ngôn ngữ (hard constraint)

Phản hồi cho user chỉ dùng **Tiếng Việt + Tiếng Anh** (thuật ngữ, tên code). Không lẫn ngôn ngữ khác (vd tiếng Trung).
