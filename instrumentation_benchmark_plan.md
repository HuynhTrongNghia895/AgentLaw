# Context

AgentLaw đã có `TraceRecorder`/`TracedLLM` nhưng trace hiện chỉ ghi purpose, kích thước prompt/output và tổng duration của LLM call. Báo cáo audit tĩnh cho thấy còn thiếu `request_id`, provider/model, thời gian chờ trước provider, retry, latency từng stage, tổng request, và counters cho reranker/KG/Web/Graphiti. Mục tiêu là đo runtime trên cấu hình hiện tại để xác định bottleneck trước khi tối ưu, không thay đổi logic nghiệp vụ, prompt, routing, retrieval hoặc dữ liệu.

# Approach

1. **Mở rộng trace context ở tầng API/orchestrator**
   - Tạo `request_id` an toàn tại `/api/chat` (cho phép nhận/gắn ID do client cung cấp nếu phù hợp, nhưng không log nội dung request hay secret).
   - Truyền ID vào `Orchestrator.run` và các trace objects mà không đổi hợp đồng nghiệp vụ hiện tại; đảm bảo lỗi/early-return vẫn có request timing.
   - Ghi `request_total` và các stage spans bằng `perf_counter`, xuất trace benchmark ở dạng JSONL/JSON trong thư mục kết quả đã loại khỏi git, không đưa prompt, câu hỏi, API key hay response nhạy cảm vào log.

2. **Instrument LLM backend tại đúng boundary provider**
   - Trong `BaseLLM`/backend implementations và `FallbackLLM`, ghi một event cho mỗi attempt thực tế với `request_id`, provider, model, purpose, intent_id nếu có, `wait_ms`, `provider_ms`, `retry_index`, `retry_sleep_ms`, status và error type đã redact.
   - Đo thời gian chờ lock/semaphore/queue nếu tồn tại; nếu không có cơ chế chờ thì ghi nhận rõ `queue_wait_ms=0`/`lock_wait_ms=0` theo cách không tạo lock mới.
   - Giữ nguyên retry/fallback semantics; không đổi timeout, model, provider, Luna/Qwen configuration, payload hoặc thứ tự gọi.
   - Bảo đảm thread-local purpose/request context không làm nhiễm chéo concurrent requests.

3. **Instrument retrieval/KG/Graphiti/Web boundaries**
   - Bọc `Reranker.rerank`/`rerank_for_search`, relation calls (`KgAccess.relations_of`, Neo4j query boundary), Graphiti lookup và Web search/fetch/summary với stage duration, count, status và request_id.
   - Ghi model-load/initialization latency riêng với per-request inference latency khi có thể, để không nhầm cold start với bottleneck request.
   - Không log Cypher params, URL query data, source content hoặc legal prompt; chỉ ghi operation name và counts/latencies.

4. **Expose trace for benchmark consumption**
   - Thêm trường trace runtime vào internal result/API response chỉ ở dạng metadata cần thiết (hoặc file sink cấu hình được), không thay đổi các field nghiệp vụ hiện có.
   - Có feature flag/environment variable để bật instrumentation; mặc định giữ behavior cũ và tránh ghi log production ngoài ý muốn.
   - Chuẩn hóa schema summary: request total, stage totals, `llm_calls`, provider/model/purpose, retries, queue/lock waits, reranker count, KG/Graphiti/Web counts, errors.

5. **Add targeted tests and benchmark runner**
   - Viết unit tests cho trace schema, request_id propagation, retry accounting, provider/model redaction, failure/timeout accounting, and no-secret guarantee.
   - Thêm benchmark script/test harness dùng các case: exact, semantic, multi-intent, clarification, resume, OOD, Web, conflict. Case input lấy từ cấu hình/test fixtures hiện có; không chạy ingestion, build index/KG hoặc full evaluation.
   - Chạy từng test targeted và `py_compile` sau mỗi module. Chỉ chạy benchmark khi provider/service/API key hiện tại khả dụng; nếu thiếu thì ghi rõ blocked, không fake số liệu.

6. **Produce measured report**
   - Xuất bảng theo từng case: số LLM calls, calls tuần tự, provider/model, tổng latency, stage latency, retry/sleep, queue/lock wait, reranker/KG/Graphiti/Web counts.
   - Phân loại `measured`, `not measured`, `inference`; chỉ kết luận bottleneck khi có event runtime tương ứng.

# Critical files

- `src/agents/tracing.py`: mở rộng trace dataclasses/recorder và context-safe event collection.
- `src/agents/llm.py`: provider attempt/retry/provider timing và backend/model identity.
- `api_server.py`: request ID/tổng request boundary và safe trace export.
- `src/agents/Orchestrator.py`: truyền request context, stage spans, early-return/finalization.
- `src/agents/LegalRetrieval.py`: retrieval/rerank/Graphiti stage boundaries nếu chưa được bao phủ từ lower-level hooks.
- `src/retrieval/Reranker.py`: reranker call counter và latency.
- `src/agents/KgAccess.py`, `src/graph/Neo4jClient.py`: KG operation/query timing.
- `src/agents/WebSearchAgent.py`, `src/agents/ConflictResolver.py`: Web/fetch/summary/conflict timing.
- `tests/`: targeted instrumentation regression tests; benchmark harness ở `scripts/` hoặc `evaluation/` chỉ nếu vị trí hiện có phù hợp.

# Verification

- `\.venv\\Scripts\\python.exe -m py_compile` trên từng module đã sửa.
- Chạy targeted pytest cho trace, LLM retry, API request propagation và benchmark schema; không chạy full suite nếu chưa được yêu cầu.
- Khởi động/kiểm tra chỉ các service cần cho benchmark; không đổi model/provider. Chạy từng case đại diện, lưu raw metrics và summary.
- Nếu API key, Ollama/Luna, Neo4j, Graphiti, Tavily hoặc index thiếu, đánh dấu case `blocked` và báo dependency/error thật; không tạo số liệu giả.
- Đối chiếu mỗi kết luận với event runtime: phân biệt provider latency, nội bộ, retry, lock/queue wait, và tuần tự hóa LLM. Không sửa optimization trong phase này.
