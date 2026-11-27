# AgentLaw Implementation Roadmap

Tài liệu bàn giao roadmap và trạng thái triển khai AgentLaw. Tài liệu này được tạo mới, không thay thế hoặc chỉnh sửa `IMPLEMENTATION_PLAN.md`.

## Phạm vi và nguyên tắc chung

AgentLaw là hệ thống tra cứu pháp lý doanh nghiệp và thuế Việt Nam theo chuỗi:

```text
api_server.py (POST /api/chat)
  → Orchestrator.run
  → LegalRetrieval.answer
  → QueryUnderstanding / Router
  → Exact, KG, FAISS/BM25, Graphiti/KG
  → QueryDecomposer / rerank / synthesis
  → optional WebSearchAgent
  → ConflictResolver
  → {answer, evidences, citations, clarification, trace}
```

Kiến trúc mục tiêu theo hai execution lane và một policy boundary:

1. **Unified Planner:** semantic understanding; scope `IN_DOMAIN` / `OUT_OF_DOMAIN` / `AMBIGUOUS` / `UNKNOWN` (và `NOT_APPLICABLE` cho greeting/thanks/bye); single/multi-intent, decomposition, clarification, context understanding, query rewriting; giữ `original_query`, tạo `resolved_query`; trích xuất anchor candidates. Không xác minh văn bản/provision tồn tại trong Registry/KG.

   Module thực tế vẫn là `src/agents/QueryDecomposer.py`. Sáu Skill là sáu section trong một System Prompt và một lần gọi Luna, không phải sáu module hay sáu lần gọi. Prompt mới lưu tại `src/agents/planner_prompt.md`; adapter/parser/schema tại `src/agents/planner_skills.py`. Conversation state tổng quát (`pending` / `legal_context` / `last_interaction`) được Orchestrator lưu và truyền vào Planner. Consolidation (2.8) phải dựa trên audit trách nhiệm và dependency, không gộp cơ học các module.
2. **Scope Safety Gate:** policy boundary kiểm tra Planner output; không phải Planner thứ hai, không gọi Luna lần hai theo mặc định, không tạo Hard OOD Detector bằng keyword. Có thể chạy bounded internal counter-evidence probe chỉ để phản bác OOD khi có evidence pháp lý đủ mạnh; probe rỗng/yếu/lỗi không xác nhận OOD. Ban đầu có thể là policy function, chưa cần module/agent mới.
3. **Orchestrator:** agent tổng và execution controller; xác minh anchor qua Registry/KG; chọn Fast-track hoặc Retrieval theo từng intent; điều phối fallback và tổng hợp; không phân loại lại semantic scope/intent.
4. **Fast-track:** verified exact anchor → truy vấn đúng node/provision từ KG; không tự mở rộng nội dung; fallback Retrieval nếu KG thiếu evidence.
5. **Retrieval:** Primary Evidence → rerank; Related Evidence từ Graphiti/KG được đánh giá riêng, không trộn vào pool rerank Primary; sau đó Evidence Evaluation → Answer Synthesis.

Unified Planner hợp nhất trách nhiệm và contract, không bắt buộc hợp nhất source file cơ học. Anchor verification là boundary deterministic do **Orchestrator sở hữu duy nhất** (chuyển từ `AnchorVerifier.py`); route/execution lane thuộc Orchestrator. Fast-track truy vấn Graphiti/KG trực tiếp node đã verify (không Top-K/rerank), fallback Retrieval khi không lấy được node. Conversation context dùng state tổng quát (không code case-by-case); phân biệt câu mới/câu bổ sung/trả lời wizard nằm trong prompt Planner (thủ tục 3 bước).

Các bất biến cần giữ trong mọi phase:

- Fast-track không dựa vào cosine; anchor phải được validate qua Registry/Neo4j. Cosine chỉ dành cho semantic path.
- Multi-intent phải decompose, retrieval độc lập theo từng sub-question và coverage/gap-fill độc lập.
- Evidence fusion phải phân biệt Primary Evidence và Legal Context, giữ provenance gồm `node_id`, `document_id` và nguồn `vector/exact/graph`.
- Reranker không được loại bằng chứng sửa đổi, bãi bỏ hoặc thay thế chỉ vì điểm xếp hạng.
- Legal Version phải phân biệt cấp Document và Provision, đồng thời phân biệt Issue Date và Effective Date.
- KG thiếu dữ liệu phải fail-closed.
- Web là nguồn untrusted, chỉ được kích hoạt theo policy; phải giới hạn domain và đối chiếu với nguồn nội bộ/VBPL.
- Conflict không được chọn nguồn chỉ theo ngày ban hành mới nhất; phải kiểm tra cùng văn bản/cùng điều khoản, quan hệ `AMENDS/REPLACES/REPEALS` và hiệu lực tại thời điểm hỏi.
- Ưu tiên correctness và kiểm soát evidence trước latency/cost.
- Không thêm Agent mới nếu node/subgraph hiện có đã đủ.
- Kiểm thử ưu tiên unit/integration test offline bằng mock/fixture. Không tự gọi Web Search, Internet, external API hoặc live Web test.
- Nếu cần live Web test để xác minh tích hợp thực tế, phải nêu rõ mục đích, truy vấn, dịch vụ, phạm vi và chi phí dự kiến; chờ phê duyệt trước.

---

# Phần I — Kế hoạch triển khai AgentLaw

Roadmap thực tế gồm Phase 0 đến Phase 6, tổng cộng bảy phase.

## Phase 0 — Data gate và baseline verification

### Mục tiêu

Xác minh benchmark và runtime trace hiện có trước khi sửa các hạng mục P0/P2 phụ thuộc dữ liệu. Không chạy lại benchmark mặc định và không suy diễn từ tên scenario hoặc static audit.

### Phạm vi công việc

- Đọc kết quả benchmark đã lưu trong `data/logs/benchmark/`.
- Đối chiếu route thực tế, gate, planner state, LLM calls, retries, latency, reranker, Neo4j, Graphiti và Web trigger.
- Ghi rõ metric không xuất hiện là chưa đủ dữ liệu.
- Xác định scenario lệch route kỳ vọng.

### File và dữ liệu liên quan

- `data/logs/benchmark/summary.csv`.
- `data/logs/benchmark/runtime.jsonl`.
- Có thể đọc `scripts/benchmark_api.py`, `scripts/benchmark_scenarios.json` nếu cần hiểu schema, nhưng không chạy benchmark mặc định.

### Dependency

Phase 0 là data gate cho P0-3, P0-4, P0-5, P2-1, P2-3 và P2-4.

### Acceptance criteria

- Có bảng đủ tám scenario với số liệu thực tế.
- Scenario lệch route được ghi riêng cùng runtime evidence.
- Không coi `status=ok` là bằng chứng pipeline pháp lý đã đúng.
- Không chạy lại benchmark nếu không có phê duyệt/lý do kỹ thuật cụ thể.

### Điều kiện chuyển phase

Hoàn tất báo cáo baseline và được duyệt phase tiếp theo. Nếu thiếu metric quan trọng, chỉ được chạy bổ sung đúng phạm vi metric/scenario đã được duyệt.

---

## Phase 1 — Chốt OOD policy thống nhất

### Mục tiêu

Tách rõ phạm vi câu hỏi khỏi độ đầy đủ evidence, đồng thời xác lập Web evidence boundary.

### Policy đã chốt

#### Request-level OOD

Nếu planner kết luận toàn request là `OUT_OF_DOMAIN`:

- Chặn toàn bộ legal retrieval.
- Không gọi Graphiti/Neo4j relation expansion.
- Không gọi Web Search.
- Không gọi Web Summary.
- Không gọi ConflictResolver.
- Trả lời rõ rằng câu hỏi nằm ngoài phạm vi hỗ trợ.

Web không được dùng để biến câu hỏi OOD thành in-domain.

#### OOD và insufficient evidence

Hai trạng thái tách biệt hoàn toàn:

```text
Planner scope classification
  ├─ OUT_OF_DOMAIN
  │    └─ block retrieval + Web → ngoài phạm vi hỗ trợ
  └─ IN_DOMAIN
       └─ retrieval + evidence validation
            ├─ đủ evidence → có thể trả lời
            └─ thiếu evidence
                 ├─ bổ sung Web nếu policy cho phép
                 └─ vẫn thiếu → từ chối kết luận / insufficient basis
```

- Planner quyết định phạm vi.
- Retrieval và evidence validation quyết định evidence có đủ hay không.
- `INSUFFICIENT_EVIDENCE` không phải loại OOD.
- Exact anchor đã verify không bị semantic score gate chặn nhầm.
- Mixed multi-intent xử lý theo từng intent; chỉ chặn toàn request khi toàn bộ intent OOD.

#### Web evidence gate

Phân biệt:

- `WEB_NOT_NEEDED`: không gọi Web và không cần Summary.
- Web Search đã chạy: bắt buộc đi qua Fetch/Extract, Summary, Relevance Filtering, Support/Admissibility evaluation trước khi chuyển sang ConflictResolver.

`WEB_SUMMARY_ENABLED=false` không được âm thầm bỏ qua bước bắt buộc trong Web Search flow. Nếu Summary hoặc Relevance Filtering thất bại, evidence chưa được đánh giá không được coi là admissible.

#### UNCERTAIN và independent verification

`UNCERTAIN` chỉ được promotion khi có evidence hoặc phương pháp kiểm chứng độc lập, ví dụ:

- Tra cứu văn bản tại nguồn chính thức như `vbpl.vn` hoặc `chinhphu.vn`.
- Đối chiếu đúng số hiệu, điều/khoản, nội dung claim và thời điểm hiệu lực.
- Cùng kiểm tra quan hệ sửa đổi/thay thế/bãi bỏ nếu có.

Gọi lại cùng một LLM trên cùng input/evidence không phải independent verification. Không tạo Agent mới chỉ để làm verification này.

### Phạm vi file dự kiến

- `src/agents/QueryDecomposer.py`: planner OOD, per-intent OOD, triage và regex override.
- `src/agents/LegalRetrieval.py`: exact/semantic behavior, score gate, insufficient evidence.
- `src/agents/Orchestrator.py`: request-level OOD blocking, per-intent merge, Web predicate và Resolver boundary.
- `src/agents/WebSearchAgent.py`: Web trigger, Summary, relevance/support/admissibility và failure semantics.
- `tests/test_query_decomposer.py`.
- `tests/test_orchestrator_web.py`.
- Các test fixture offline liên quan nếu cần.

Không tự ý đổi API contract, model/provider, prompt, Neo4j/Cypher, frontend hoặc kiến trúc.

### Acceptance criteria

- Request-level OOD không gọi retrieval hoặc Web.
- Regex/in-domain signal không override planner OOD.
- `INSUFFICIENT_EVIDENCE` xuất hiện độc lập trong IN_DOMAIN flow.
- Mixed multi-intent giữ trạng thái riêng theo intent.
- Exact verified anchor không bị semantic gate loại sai.
- Web Search đã chạy luôn qua Summary + Relevance Filtering.
- Evidence chưa admissible không vào ConflictResolver như valid evidence.
- `UNCERTAIN` chỉ promotion bằng verification độc lập.

### Điều kiện chuyển phase

Chạy targeted offline unit/integration tests bằng mock/fixture. Không chạy live Web test mặc định. Sau khi acceptance criteria offline đạt, phần live Web integration còn lại do user tự thực hiện hoặc được duyệt thành đợt riêng.

---

## Phase 2 — P0 retrieval/graph correctness + kiến trúc hai luồng + Unified Planner (6 Skill / 1 Prompt)

### Mục tiêu

Xử lý các vấn đề correctness trong KG relation lookup, reranker control flow và thứ tự Graphiti/OOD dựa trên runtime evidence Phase 0, đồng thời triển khai kiến trúc hai execution lane (Unified Planner → Scope Safety Gate → Orchestrator → Fast-track/Retrieval) đã thống nhất ở phần đầu tài liệu. Planner gồm 6 Skill trong 1 System Prompt, 1 lần gọi Luna; Orchestrator là owner duy nhất của verify anchor + chọn lane + fallback + cập nhật conversation state.

Phase 2 gồm các sub-phase cũ (2.1–2.3) và các sub-phase kiến trúc (2.4–2.8). Các sub-phase mới chạy theo dependency, trong đó **2.4 bắt buộc hoàn thành trước 2.5** (Scope Safety Gate chỉ thiết kế được sau khi Planner output contract đã ổn định). Việc đổi tên module không được dùng làm tiêu chí hoàn thành; hợp nhất trách nhiệm và contract, không gộp source file cơ học. Sau khi đồng bộ consumer/test, các file cũ (`QueryRefiner`, `QueryUnderstanding`, `AnchorVerifier`, `QueryRouter`) bị xóa trong 2.8.

### Phase 2.1 — KG relation lookup dedup

#### Phạm vi

Ưu tiên một trong:

- `src/agents/LegalRetrieval.py` nếu dedup thuộc orchestration theo request.
- `src/agents/KgAccess.py` nếu cần cache/reuse ở access layer.

Không sửa `src/graph/Neo4jClient.py` nếu không xác định root cause tại đó.

#### Quy tắc

Key phải phân biệt tối thiểu `(so_hieu, dieu, as_of_date)`; khác `as_of_date` không được dedup nhầm.

#### Acceptance criteria

- Multi-intent cùng provision giảm Neo4j query lặp.
- Evidence/relation output không đổi.
- Single-intent vẫn lấy đủ relation.

### Phase 2.2 — Quyết định reranker double-pass

#### Phạm vi

- Đọc `src/agents/LegalRetrieval.py` và `src/retrieval/Reranker.py`.
- Chỉ sửa control flow trong `LegalRetrieval.py` nếu số liệu cho thấy có thể bỏ/hợp nhất pass mà không giảm chất lượng.
- Không mặc định bỏ pass vì latency.

#### Acceptance criteria

So sánh latency từng pass, top-k, evidence bị loại, overlap, anchor coverage, grounding/citation và answer quality. Nếu chưa đủ số liệu thì giữ nguyên code và ghi nhận phép đo cần bổ sung.

### Phase 2.3 — Graphiti và OOD ordering

#### Phạm vi

- `src/agents/LegalRetrieval.py`, đặc biệt `_needs_relation` và điểm gọi Graphiti.

#### Acceptance criteria

- OOD/no-evidence không gọi Graphiti hoặc Graphiti không ảnh hưởng OOD gate.
- Relation query in-domain vẫn nhận Graphiti context.

### Phase 2.4 — Unified Planner (6 Skill / 1 Prompt / 1 lần gọi Luna) + Planner→Orchestrator contract + conversation state

#### Mục tiêu

Chuẩn hóa Unified Planner về mặt contract, triển khai trong module hiện có `src/agents/QueryDecomposer.py`. Prompt mới lưu ở `src/agents/planner_prompt.md`; adapter/parser/schema ở `src/agents/planner_skills.py`. Định nghĩa rõ giao diện Planner → Orchestrator và conversation state trước khi thiết kế Scope Safety Gate.

#### Phạm vi

- Module nguồn: `src/agents/QueryDecomposer.py` (triển khai Unified Planner; giữ dependency hiện có trỏ về nó).
- `src/agents/planner_prompt.md` (mới): 1 System Prompt duy nhất gồm 6 Skill section — (1) Interaction Classification, (2) Context Understanding, (3) Clarification Handling, (4) Query Understanding, (5) Scope Classification, (6) Query Rewriting. Ví dụ chỉ mang tính tham khảo (không đầy đủ, không bắt buộc, không phải keyword list). Phạm vi dữ liệu ưu tiên = 4 nhóm pháp lý thật (`doanh_nghiep`, `thue_gtgt`, `thue_tndn`, `quan_ly_thue`), truyền động từ registry.
- `src/agents/planner_skills.py` (mới, adapter kỹ thuật — không phải skill runtime): đọc `planner_prompt.md`; ráp runtime context; JSON parser (thay `parse_refiner_json`); schema output + validate.
- Interaction type: `GREETING/THANKS/GOODBYE/NORMAL_QUERY/CLARIFICATION_RESPONSE/CONTEXTUAL_FOLLOW_UP`; độc lập với scope; greeting/thanks/bye → `scope=NOT_APPLICABLE`.
- Scope bốn trạng thái + NOT_APPLICABLE: `IN_DOMAIN / OUT_OF_DOMAIN / AMBIGUOUS / UNKNOWN`, mỗi intent một trạng thái.
- Single/multi-intent detection + decomposition; `original_query → resolved_query` sau khi làm rõ.
- Trích xuất anchor candidates (document/provision/date), temporal expression; clarification + rewrite theo từng intent.
- Conversation state 3 khối (`pending` / `legal_context` / `last_interaction`), Orchestrator cập nhật bằng 1 hàm `update_state()`; Planner đọc kèm current_query. Phân biệt câu mới/câu bổ sung/trả lời wizard theo thủ tục 3 bước trong prompt, không code case-by-case.
- Bỏ LLM call riêng hiện có: triage → 1 call; clarification call, rewriter call, `_CLARIFY_ONLY_PROMPT` (QueryRefiner), `route_classify_prompt` (AnchorVerifier) đều gộp/bỏ. Bỏ OOD regex post-check trong QueryDecomposer (OOD chỉ từ Planner + Safety Gate).
- Planner không tự kết luận văn bản/provision tồn tại; anchor chỉ là candidate chờ Orchestrator xác minh; Planner không trả `route`/`anchor_verified`/`node_exists`/`target_node_ids`.

#### Acceptance criteria

- Contract output Planner đủ rõ để Scope Safety Gate đọc scope + intent + anchor candidates mà không cần semantic re-classification.
- 1 lần gọi Luna cho toàn bộ Planner (không LLM call phụ cho clarification/rewrite); 6 Skill là 6 section trong 1 prompt.
- Per-intent state giữ `intent_id`; intent OOD không kéo theo intent khác.
- `AMBIGUOUS` → clarification, không tự chạy retrieval đoán ý.
- "Thiếu dữ kiện ≠ OOD": thiếu số hiệu/Điều-Khoản/sắc thuế/mốc thời gian → IN_DOMAIN + NEEDS_CLARIFICATION (hoặc AMBIGUOUS/UNKNOWN), không OOD.
- Greeting không sinh legal context; câu hỏi sau greeting luôn NORMAL_QUERY.
- Câu ngắn không context → UNKNOWN + clarification, không bịa resolved_query.
- Conversation state giới hạn token (1 subject + ≤3 topics + ≤5 anchor refs + 1 last query).

#### Dependency

- Là prereq bắt buộc của Phase 2.5 (Safety Gate chỉ chạy được khi Planner output contract ổn định).

### Phase 2.5 — Scope Safety Gate

#### Mục tiêu

Thêm policy boundary kiểm tra quyết định OOD của Planner; chống false-OOD mà không tạo classifier semantic thứ hai.

#### Phạm vi

- Validate Planner output (schema, scope hợp lệ, nhất quán intent/scope).
- OOD rõ, không có tín hiệu đáng nghi → giữ OOD theo Planner (`scope_source = planner`), không tốn probe.
- OOD đáng nghi (anchor/temporal/context/trộn mixed intent) → bounded internal counter-evidence probe: vector search nhỏ, optional small rerank; không Graphiti, không gap-fill, không synthesis, không Web; trả `COUNTER_EVIDENCE_FOUND | NO_COUNTER_EVIDENCE | RETRIEVAL_ERROR`, **không** trả `is_ood`.
- Probe có evidence mạnh → gỡ OOD (REJECT_OOD) → intent đi Retrieval; chưa chốt ngưỡng số, phải đánh giá bằng dữ liệu.
- Probe rỗng trong OOD đáng nghi → `UNKNOWN` + clarification ngắn; không xác nhận OOD và ghi `ood_verified_independently = false`.
- OOD rõ, không có tín hiệu đáng nghi → giữ OOD theo Planner, không chạy probe.
- Probe là **opt-in theo tín hiệu đáng nghi**, không bắt buộc cho mọi intent OOD.
- Probe lỗi → không dùng làm bằng chứng OOD.
- Ưu tiên dense retrieval để tìm counter-evidence; chỉ cân nhắc cross-encoder sau nếu cần. Không áp thẳng `FAST_TRACK_THRESHOLD=0.70` hoặc `ABSTAIN_THRESHOLD=0.5` vì đó là ngưỡng của ngữ cảnh khác.
- Xử lý per-intent, probe mang `intent_id`.

#### Acceptance criteria

- Không có Luna lần hai theo mặc định; không có `is_hard_ood()` keyword.
- Probe chỉ phản bác OOD, không chứng minh OOD; OOD đáng nghi + probe rỗng → `UNKNOWN` + clarification (không giữ OOD, không tự suy in-domain).
- OOD rõ, không đáng nghi → giữ OOD theo Planner, không tốn probe.
- OOD một intent không chặn intent IN_DOMAIN còn lại.
- Ngưỡng "evidence mạnh" không cố định bằng số hiện có; cần dữ liệu kiểm thử trước khi chốt.
- Metadata/trace phân biệt rõ nguồn quyết định (planner vs counter-evidence).

#### Dependency

- Bắt buộc sau Phase 2.4 (Planner contract).

### Phase 2.6 — Orchestrator owns anchor verification + Fast-track/Retrieval lane execution

#### Mục tiêu

Rạch rõ quyền chọn lane thuộc Orchestrator dựa trên kết quả xác minh anchor do chính Orchestrator thực thi; Fast-track chỉ chạy khi anchor đã xác minh. Logic verify-by-level chuyển từ `AnchorVerifier.py` vào Orchestrator (không còn module riêng); route/execution chuyển từ `QueryRouter.py` vào Orchestrator.

#### Phạm vi

- Orchestrator verify-by-level (chuyển từ `AnchorVerifier.py`, giữ nguyên invariant): registry (vb tồn tại) → node đúng cấp trên ĐÚNG văn bản (anti-trùng-số) → đúng cấp Điều/Khoản/Điểm → fallback article-body (chỉ khi điều chưa có khoản + có thân điều); anchor chết không cho semantic search thay; provision thiếu vb không tự map; intent UNRESOLVED không kéo thụt intent khác. Bỏ LLM route-classify call cũ.
- Fast-track: verified exact anchor → truy vấn Graphiti/KG TRỰC TIẾP node (không vector, không Top-K, không rerank, không cosine gate, bỏ `FAST_TRACK_THRESHOLD`); kèm status note; không mở rộng nội dung; câu hỏi hiện hành/mới nhất không dùng fast-track nội dung cũ; **KG/Graphiti không trả được node dù anchor đã verify → fallback Retrieval, không trả rỗng như thành công**.
- Retrieval: thiếu anchor / anchor chết / câu hỏi mở / in-domain không đủ điều kiện fast-track → retrieval; không thiếu anchor ≠ OOD.
- Bỏ OOD keyword classifier (QueryRefiner) và override ngược `_is_clearly_in_domain` (LegalRetrieval) — OOD chỉ từ Planner + Safety Gate.
- Orchestrator cập nhật conversation state bằng 1 hàm `update_state()` (đặt/gỡ `pending`, gộp `legal_context`, ghi `last_interaction`).
- Orchestrator không phân loại lại semantic; chỉ kiểm tra điều kiện thực thi và policy veto (thiếu điều kiện/lỗi kỹ thuật/violate policy).

#### Acceptance criteria

- Anchor unverified/absent không bao giờ fast-track.
- Fast-track không dùng cosine/vector score làm điều kiện; node rỗng/lỗi → fallback Retrieval.
- Không thiếu anchor ≠ OOD; intent vẫn đi Retrieval khi Planner không đánh OOD.
- Per-intent lane decision có provenance (route + lý do + trạng thái anchor).

#### Dependency

- Chuyển logic deterministic hiện có từ `AnchorVerifier.py` (giữ invariant) + `QueryRouter.py`; độc lập với 2.4/2.5 nhưng chạy sau 2.4 để Planner contract nhất quán.

### Phase 2.7 — Primary/Related Evidence separation + bỏ reranker-score OOD gates

#### Mục tiêu

Tách Related Evidence (Graphiti/KG) khỏi pool rerank Primary; loại bỏ hai OOD gate dựa trên reranker score; gộp OOD ordering của 2.3.

#### Phạm vi

- Retrieval lane: primary = internal hits, rerank riêng; related = node mở rộng quan hệ, tag `legal_context`, đánh giá riêng (provenance, tính hợp lệ quan hệ, hiệu lực, liên quan), không vào pool rerank primary.
- Related vẫn tồn tại khi BGE/reranker vắng.
- Xóa 2 OOD score gate trong `_synthesize`; low-score in-domain trả `INSUFFICIENT`/abstain, không OOD.
- Gộp 2.3: OOD/no-evidence không gọi Graphiti.

#### Acceptance criteria

- Related không đẩy primary khỏi top-k; BGE unavailable không làm mất related.
- Low-score + không anchor + in-domain → insufficient, không OOD.
- OOD chỉ từ Planner (+ Safety Gate), không từ reranker score.

#### Dependency

- Chạy sau 2.5 (OOD do Planner/Safety Gate phải ổn trước khi gỡ OOD gate của reranker) và sau 2.6 (lane boundaries rõ trước khi tách evidence). Gộp 2.3.

### Phase 2.8 — Module responsibility consolidation (audit-driven)

#### Mục tiêu

Rà soát và hợp nhất **trách nhiệm + contract** của các module theo bảng dưới, sau khi 2.5/2.6/2.7 đã ổn định. **Hợp nhất dựa trên audit trách nhiệm và dependency, không gộp cơ học source file**; không dùng việc đổi tên module làm tiêu chí hoàn thành. `QueryDecomposer.py` giữ làm Unified Planner. Sau khi audit + đồng bộ consumer/test, các file dưới bị xóa (không chỉ "giữ boundary").

#### Bảng hợp nhất trách nhiệm và xử lý file

| Module (file hiện tại) | Trách nhiệm mục tiêu | Xử lý file |
|---|---|---|
| `QueryDecomposer.py` (Unified Planner) | Tái sử dụng làm Unified Planner; tách phần gap-filling (`fill()`) chuyển về Retrieval/Evidence Coverage; giữ decomposition/clarification/rewrite trong 1 lần gọi Luna | Giữ |
| `src/agents/planner_prompt.md` (mới) | 1 System Prompt gồm 6 Skill section + output contract + ví dụ tham khảo | Tạo mới |
| `src/agents/planner_skills.py` (mới) | Adapter kỹ thuật: load prompt, ráp runtime context, JSON parser (thay `parse_refiner_json`), schema/validate | Tạo mới |
| `QueryRefiner.py` | Semantic (OOD keyword, LLM clarify, KG lookup, user-answer concat, greeting layer) gộp hết vào Planner + Orchestrator | Xóa |
| `QueryUnderstanding.py` | Parser regex anchor/date giữ lại nếu Orchestrator/Retrieval còn cần (chuyển thành utility nội bộ); không còn là semantic decision authority | Xóa (sau khi chuyển utility) |
| `AnchorVerifier.py` | Verify-by-level chuyển vào Orchestrator (giữ invariant R4/R5/fallback §4.3); bỏ route_classify LLM call | Xóa |
| `QueryRouter.py` | Route/execution chuyển Orchestrator (bỏ cosine gate fast-track); helper `vb_key`/`anchor_node_ids` chuyển nếu còn dùng | Xóa |
| `prompts.py` | Giữ `LEGAL_SYSTEM_PROMPT`, `WEB_AGENT_SYSTEM_PROMPT`, `CONFLICT_SYSTEM_PROMPT` (hậu Planner, xử lý phase khác); bỏ `CLARIFICATION_SYSTEM_PROMPT`, `TRIAGE_PLAN_SYSTEM_PROMPT`, `build_clarification_prompt`, `build_triage_plan_prompt`, `build_rewriter_prompt` (thay bằng planner_prompt.md + planner_skills.py) | Giữ (rút gọn) |

#### Acceptance criteria

- Dependency/consumer/test được truy vết trước khi xóa/di chuyển; không biến Orchestrator thành god object.
- Sau xóa `QueryRefiner`/`QueryUnderstanding`/`AnchorVerifier`/`QueryRouter`, không module nào còn import các file đó (trừ utility đã chuyển); full test suite pass.
- Không dùng việc đổi tên module làm tiêu chí hoàn thành.

#### Dependency

- Cuối Phase 2, sau 2.5 / 2.6 / 2.7 ổn định.

### Dependency và điều kiện chuyển phase

- Phase 0 phải cung cấp runtime evidence cho 2.1 / 2.2 / 2.3.
- Phase 1 OOD policy phải ổn định.
- Không sửa P0-3/P0-4/P0-5 nếu chưa có evidence hoặc user duyệt phép đo bổ sung.
- Ràng buộc thứ tự của các sub-phase kiến trúc mới:
  - **2.4 trước 2.5 (bắt buộc)**: Scope Safety Gate chỉ thiết kế được sau khi Unified Planner output contract đã ổn định.
  - 2.5 trước 2.7: OOD do Planner/Safety Gate phải ổn trước khi gỡ reranker-score OOD gate.
  - 2.6 trước 2.7: lane boundaries rõ trước khi tách Primary/Related Evidence.
  - 2.8 cuối, sau khi 2.5 / 2.6 / 2.7 ổn định.
- 2.1 / 2.2 có thể chạy song song nếu không trùng code, nhưng 2.2 (reranker double-pass) nên chờ 2.7 vì 2.7 gộp OOD ordering của 2.3.

---

## Phase 3 — P1 contract correctness và frontend consistency

### Mục tiêu

Chuẩn hóa relation/citation contract và state phía frontend, không làm thay đổi nguồn dữ liệu pháp lý.

### Phase 3.1 — Relation type contract

#### File dự kiến

- `api_server.py`.
- `frontend/src/types/chat.ts`.
- `frontend/src/App.tsx`.

#### Acceptance criteria

- Synthetic response có tối thiểu năm relation types.
- UI không hiển thị raw internal code như `GUIDES`, `MODIFIES`, `SUPPLEMENTS`.
- Unknown relation dùng fallback an toàn như `Quan hệ pháp lý`.

### Phase 3.2 — Backend `citations[]` là nguồn UI chính

#### File dự kiến

- `frontend/src/App.tsx`.
- Chỉ đọc service/types khi cần xác minh shape.

#### Acceptance criteria

- Có citations: drawer dùng excerpt/highlight từ backend.
- Citations rỗng: fallback reconstruct không crash và đánh dấu rõ.

### Phase 3.3 — Composite evidence/citation identity

#### Dependency

Sau Phase 3.2.

#### Phạm vi

Ưu tiên composite key UI `(type + node_id)` trong `frontend/src/App.tsx`. Chỉ namespace tại API nếu collision xảy ra rộng trên dữ liệu thật.

#### Acceptance criteria

Cùng `node_id` ở primary/context vẫn mở đúng item; dedup hiện có không bị phá.

### Phase 3.4 — Structured conversation state

#### File dự kiến

- `api_server.py`.
- `src/agents/Orchestrator.py`.
- `frontend/src/services/chatService.ts`.
- `frontend/src/types/chat.ts`.
- Có thể cần `frontend/src/App.tsx` để forward state.

#### Quy tắc

Backend cấp và quản lý schema/version, conversation/turn reference, document refs đã resolve, evidence/citation IDs và metadata cần cho resolution. Không dùng raw prompt/response hoặc fact frontend tự khai báo làm nguồn pháp lý.

Client cũ thiếu structured state phải fallback plain-text path; malformed/wrong version phải bị bỏ qua an toàn, không 500.

#### Acceptance criteria

Hội thoại ba lượt resolve được evidence/document lượt một; client mới gửi đúng schema; client cũ vẫn chạy; malformed state không tạo legal conclusion.

### Phase 3.5 — Persist wizard draft

#### File dự kiến

- `frontend/src/App.tsx`.
- `frontend/src/db/conversations.ts`.

#### Acceptance criteria

Reload khôi phục index/options/custom text; hoàn tất wizard dọn draft; session/phiếu khác không restore nhầm.

### Dependency và điều kiện chuyển phase

P1-1, P1-2, P1-5 độc lập tương đối; P1-3 sau P1-2; P1-4 là thay đổi contract lớn hơn và cần targeted tests riêng.

---

## Phase 4 — Web policy correctness

### Mục tiêu

Thực thi current-status Web policy, evidence role/admissibility, Summary/Relevance gate và five-condition current-status gate.

### Phase 4.1 — WP-1 Current-status Web Verification Policy

#### File dự kiến

- `src/agents/Orchestrator.py`.
- `src/agents/LegalRetrieval.py`.
- `src/retrieval/QueryUnderstanding.py`.
- `src/agents/WebSearchAgent.py`.
- Targeted tests.

#### Quy tắc

`current_status` là `WEB_REQUIRED`: Internal KG chạy trước để tạo baseline, Web luôn là bước verification/update/cross-check. Web evidence chỉ nhập sau relevance/support/admissibility. Web failure/no admissible evidence trong `WEB_REQUIRED` phải fail-closed, không khẳng định còn hiệu lực. `WEB_ELIGIBLE` có thể dùng internal evidence đủ nhưng không được gắn Web-confirmed.

#### Dependency

P0-1 và P0-2; không phụ thuộc WP-4/WP-5.

### Phase 4.2 — WP-3 Evidence Role and Admissibility Contract

#### Roles

- `DISCOVERY`.
- `SUPPORTING_EVIDENCE`.
- `LEGAL_CONFIRMATION`.
- `UNVERIFIED`.

Giữ độc lập `relevance_status`, `support_status`, `admissibility_status`; không thêm scoring threshold trong task này.

#### Acceptance criteria

Secondary source có thể discovery/supporting context nhưng không tự động là legal confirmation. Official source vẫn phải đúng document/provision/claim/temporal window.

### Phase 4.3 — WP-4 Web Summary and Relevance Gate

#### Dependency

WP-3; semantics Summary đã chốt: Web Search đã chạy thì Summary + Relevance Filtering bắt buộc.

#### File dự kiến

- `src/agents/WebSearchAgent.py`.
- `src/agents/Orchestrator.py`.
- `src/agents/ConflictResolver.py` nếu payload boundary cần chỉnh.

#### Acceptance criteria

`IRRELEVANT` không vào Resolver như valid evidence; `UNCERTAIN` không auto-accept; Summary failure không biến evidence chưa đánh giá thành admissible; output phải tách summary/filtering nếu một LLM call thực hiện cả hai.

### Phase 4.4 — WP-2 Five-condition current-status gate

#### Dependency

WP-1, WP-3, WP-4; P0-3 nếu dùng KG relation evidence; P0-5 nếu dùng Graphiti relation evidence.

#### Acceptance criteria

Reconcile Internal và Web trước khi đánh giá năm điều kiện. Thiếu điều kiện hoặc unresolved relation → `UNKNOWN`/insufficient basis. Thiếu `invalid_at` không suy ra còn hiệu lực. Document-level và provision-level phải tách biệt; partial amendment không làm mất hiệu lực toàn văn bản.

### Phase 4.5 — WP-5 Independent Verification for UNCERTAIN

#### Dependency

WP-3 và WP-4; cần dùng phương pháp độc lập đã chốt ở Phase 1.

#### Acceptance criteria

`UNCERTAIN` bị loại khỏi admissible evidence trước verification; chỉ promotion khi có evidence/phương pháp độc lập như canonical official fetch, document anchor, content/version check hoặc temporal relation check.

### Điều kiện chuyển phase

Chỉ dùng offline fixtures/replay fixtures đã lưu. Live Web verification là phần riêng, không tự chạy; user thực hiện hoặc phê duyệt đợt smoke test riêng.

---

## Phase 5 — Web evidence identity và payload inspection

### Phase 5.1 — WP-6 Phase A: read-only payload inspection

#### Mục tiêu

Không chốt schema ID cố định trước khi inspect payload thực tế.

#### Phạm vi đọc

- `src/agents/WebSearchAgent.py`: raw result, WebSource, extraction output.
- `src/agents/Orchestrator.py`: WebSource → SourceInfo/resolver payload.
- `src/agents/ConflictResolver.py`: input/output evidence fields.
- `src/agents/LegalRetrieval.py`: evidence/citation IDs vào synthesis.
- Payload/trace/replay fixture thực tế nếu có.

#### Kết quả cần có

Payload map, provenance-loss report, collision/backward-compatibility report và mapping source/result/evidence/derived summary.

Nếu không có Web payload thực tế lưu sẵn thì phải ghi rõ chưa thể replay; không tự gọi dịch vụ thật.

### Phase 5.2 — WP-6 Phase B: chốt schema

Chỉ sau khi Phase A được duyệt:

- Chọn identity strategy.
- Chọn derived-summary/provenance representation.
- Cập nhật schema và targeted tests.
- Đảm bảo tương thích citation/UI.

### Điều kiện chuyển phase

Không coi WP-6 completed chỉ vì đã đề xuất tên field/ID. Phải có payload inspection hoặc ghi rõ giới hạn dữ liệu.

---

## Phase 6 — P2 cost, overlap và state safety

### Phase 6.1 — P2-1 Request-level LLM budget

#### Dependency

Sau P0 baseline và correctness core; không tối ưu trước khi có số liệu.

#### File dự kiến

- `src/agents/llm.py`.
- `src/agents/Orchestrator.py`.
- `src/agents/LegalRetrieval.py`.
- `src/agents/WebSearchAgent.py`.
- `src/agents/ConflictResolver.py`.

#### Budget groups

Planning, synthesis, gap-fill/coverage, Web summary và conflict resolution.

#### Acceptance criteria

Call bắt buộc không bị chặn oan; nhóm degrade có thể skip an toàn; trace/metadata có `budget_exhausted`; không trả lời như đầy đủ evidence khi budget khiến evidence thiếu; quality không thoái hóa ngoài định mức.

### Phase 6.2 — P2-2 Web fetch vs Summary semantics

Policy đã chốt: Web Search đã chạy thì Summary/Relevance gate bắt buộc. `WEB_SUMMARY_ENABLED=false` không được tắt gate. Nếu cần technical/test mode khác, phải có cơ chế explicit riêng, không âm thầm bỏ qua.

#### File dự kiến

- `src/agents/WebSearchAgent.py`.
- Offline trace tests.

### Phase 6.3 — P2-3 Web Summary và ConflictResolver overlap

#### Dependency

Payload inspection từ Phase 0/Phase 5.

#### File dự kiến

- `src/agents/Orchestrator.py`.
- `src/agents/ConflictResolver.py`.

Chỉ reuse shared representation khi Resolver không cần raw để kiểm chứng độc lập. Verdict conflict không được thay đổi.

### Phase 6.4 — P2-4 Persistence race

#### Dependency

Chỉ làm nếu concurrency test xác nhận race.

#### File dự kiến

- `frontend/src/db/conversations.ts`.
- `frontend/src/App.tsx`.

Acceptance: hai request đồng thời giữ đủ message và không ghi đè state mới bằng response cũ.

### Phase 6.5 — P2-5 State validation

#### File dự kiến

- `api_server.py`.
- `src/agents/Orchestrator.py`.
- Frontend types/service nếu cần.

Malformed/wrong-version state phải degrade/reset an toàn, không 500, và có validation trace event.

---

## Thứ tự triển khai tổng thể

```text
Phase 0: baseline/data gate (COMPLETED)
  ├─ Phase 1: OOD policy + evidence/Web boundary (PENDING_LIVE_VERIFICATION)
  │    └─ Phase 4: Web correctness
  ├─ Phase 2: P0 retrieval/graph correctness + kiến trúc hai luồng + Unified Planner (6 Skill / 1 Prompt)
  │    ├─ 2.1 KG dedup (evidence-gated)
  │    ├─ 2.4 Unified Planner (6 Skill / 1 Prompt / 1 Luna call) + Planner→Orchestrator contract + conversation state
  │    │    └─ 2.5 Scope Safety Gate   (bắt buộc sau 2.4)
  │    ├─ 2.6 Orchestrator anchor verification + lane execution
  │    ├─ 2.2 reranker double-pass
  │    ├─ 2.3 Graphiti/OOD ordering
  │    ├─ 2.7 Primary/Related + bỏ reranker-score OOD (sau 2.5, 2.6; gộp 2.3)
  │    └─ 2.8 Module consolidation + xóa file cũ (audit-driven, cuối)
  └─ Phase 3: P1 contract/frontend correctness
       └─ Phase 5: Web payload identity inspection
            └─ Phase 6: cost/overlap/state safety
```

Chi tiết dependency chính:

```text
P0-1 → P0-2 → WP-1
P0-3 → WP-2 (sau WP-1)
WP-3 → WP-4
WP-3 + WP-4 → WP-2
WP-3 + WP-4 → WP-5
P2-3 payload inspection + P1-2/P1-3 → WP-6 Phase A
WP-6 Phase A → WP-6 Phase B/schema
WP-1 + WP-2 → WP-7/cache correctness nếu được mở lại
WP-2 → các tối ưu Web/cost tiếp theo

# Phase 2 nội bộ (kiến trúc hai luồng)
2.4 Unified Planner (6 Skill / 1 Prompt / 1 Luna call) + conversation state → 2.5 Scope Safety Gate (bắt buộc)
2.5 + 2.6 Orchestrator verify/lane/fallback → 2.7 Primary/Related + bỏ OOD score gate (gộp 2.3)
2.7 ổn định → 2.8 audit, đồng bộ consumer/test, rồi xóa module cũ
```

Ràng buộc cross-branch cần giữ: Planner contract (2.4) phải ổn định trước Scope Safety Gate (2.5); anchor verification (2.6) phải có trước Fast-track execution; tách Primary/Related (2.7) phải có trước Evidence Evaluation/Synthesis tương ứng. Các nhánh Phase 3–6 không bị ép phải chờ toàn bộ Phase 2 hoàn thành nếu không trùng code; các dependency Web hiện có giữ nguyên.

Mỗi phase phải dừng để báo cáo và chờ duyệt phase tiếp theo. Không tự chuyển phase.

---

# Phần II — Báo cáo Phase 0

## Trạng thái

`COMPLETED`

## Phạm vi dữ liệu đã đọc

Đã đọc trực tiếp:

- `data/logs/benchmark/summary.csv`.
- `data/logs/benchmark/runtime.jsonl`.

Không sửa file, không chạy code và không chạy lại benchmark trong Phase 0.

## Benchmark 8 scenarios

| Scenario | Status | Server ms | LLM calls | Retries | Reranker | Neo4j | Graphiti | Web |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `exact_lookup` | ok | 90,429 | 1 | 1 | 1 | 1 | 0 | 0 |
| `semantic_retrieval` | ok | 102,915 | 1 | 0 | 1 | 18 | 1 | 0 |
| `multi_intent` | ok | 25,960 | 2 | 1 | 0 | 0 | 0 | 0 |
| `clarification` | ok | 9,887 | 1 | 0 | 0 | 0 | 0 | 0 |
| `clarification_resume` | ok | 73,158 | 2 | 0 | 1 | 10 | 0 | 0 |
| `ood` | ok | 23,722 | 1 | 0 | 0 | 0 | 0 | 0 |
| `web_search` | ok | 78,930 | 1 | 0 | 1 | 7 | 1 | 0 |
| `conflict_resolution` | ok | 42,293 | 0 | 0 | 1 | 22 | 0 | 0 |

`Graphiti` trong bảng là số event `graphiti_search` đọc được từ runtime trace; `Web` là `web_runs`/Web run event. Tất cả summary có `status=ok`, nhưng status này chỉ cho biết request hoàn tất, không chứng minh route pháp lý đúng kỳ vọng.

## Chi tiết từng scenario

### `exact_lookup`

Đã xác minh:

- Exact retrieval có `output_count=1`.
- Có 1 Neo4j query, `result_count=1`.
- Có 1 reranker event với 2 candidates và 2 outputs.
- Có 1 synthesis LLM call, retry 1 lần rồi thành công.
- Không có Web.

Chưa xác minh: request-level LLM budget và nguyên nhân cần retry ngoài việc trace ghi nhận retry.

### `semantic_retrieval`

Đã xác minh:

- Vector retrieval có 15 outputs.
- Graph expansion có 15 inputs/15 outputs.
- Có 1 Graphiti search với `result_count=5`.
- Có 1 reranker event với 20 candidates và 20 outputs.
- Có 18 Neo4j queries.
- Có một LLM event với purpose `conflict_resolution`.

Chưa đủ dữ liệu để kết luận 18 Neo4j queries có duplicate theo `(so_hieu, dieu, as_of_date)` hay không. Chưa đủ dữ liệu để kết luận Graphiti có làm thay đổi OOD decision. Chưa kết luận purpose `conflict_resolution` là lỗi chỉ từ trace.

### `multi_intent`

Đã xác minh:

- Có 2 LLM calls.
- `decomposition_plan` retry 1 lần nhưng kết thúc `status=error`, `error_type=LLMError`.
- Sau đó có LLM call purpose `clarification` thành công.
- Không có retrieval, reranker, Neo4j, Graphiti hoặc Web.

Kết luận: scenario này rơi vào clarification, không phải multi-intent retrieval success path. Chưa có bằng chứng per-intent retrieval, coverage/gap-fill hoặc mixed OOD.

### `clarification`

Đã xác minh:

- Có 1 LLM call purpose `decomposition_plan`.
- Không có retrieval, reranker, Neo4j, Graphiti hoặc Web.
- Scenario đi theo clarification path.

Chưa có metric về planner state hoặc structured state trong baseline.

### `clarification_resume`

Đã xác minh:

- Input có `resumeFrom` và `userAnswer`.
- Có LLM call `clarified_intent_rewrite`.
- Sau đó có query understanding và routing.
- Có 10 Neo4j queries.
- Có 1 reranker event với 15 candidates và 15 outputs.
- Có synthesis LLM call và evidence validation.

Kết luận: có bằng chứng resume đã rewrite và tiếp tục retrieval/synthesis. Chưa xác minh structured state persistence, ownership/version validation hoặc reference tới evidence/document của lượt trước.

### `ood`

Đã xác minh:

- Có 1 LLM call purpose `decomposition_plan`.
- Có `legal_query_understanding`.
- Không có retrieval, reranker, Neo4j, Graphiti hoặc Web.

Kết luận: request không đi vào legal retrieval/Web/Graphiti. Chưa đủ trace để xác định explicit planner OOD flag, gate cụ thể, regex override hoặc precedence đầy đủ.

### `web_search`

Đã xác minh:

- Vector retrieval có 15 outputs.
- Graph expansion/fusion/gap-fill chạy.
- Có 1 Graphiti search với `result_count=5`.
- Có 1 reranker event với 19 candidates và 19 outputs.
- Có 7 Neo4j queries.
- Có 1 synthesis LLM call.
- `web_runs=0`; không có `web_run`, fetch, extraction hoặc WebSearchAgent event.

Kết luận: scenario tên `web_search` nhưng không trigger Web theo runtime. Không dùng scenario này làm bằng chứng cho Web eligibility, Web failure semantics hoặc Web Summary/ConflictResolver overlap.

### `conflict_resolution`

Đã xác minh:

- Vector retrieval có 15 outputs.
- Graph expansion/fusion/gap-fill chạy.
- Có 1 reranker event với 20 candidates và 20 outputs.
- Có 22 Neo4j queries.
- Legal version resolution có 5 inputs.
- Không có LLM call, Graphiti hoặc Web.

Chưa đủ dữ liệu để biết ConflictResolver dùng rule-based path hay không, nhận raw/summarized payload nào và có overlap với Web Summary hay không. 22 Neo4j queries chưa đủ để kết luận duplicate vì trace không có lookup key.

## Kết luận đã xác minh

- Baseline có đủ tám scenario và tất cả đều hoàn tất ở mức `status=ok`.
- `ood` không đi vào retrieval, Graphiti hoặc Web.
- `clarification_resume` có rewrite và tiếp tục pipeline.
- `web_search` không chạy Web thực tế theo trace.
- `multi_intent` không phải success-path retrieval do decomposition error rồi chuyển clarification.
- Một số scenario có Neo4j query count cao, nhưng chưa có key để kết luận duplicate.
- Mỗi trace chỉ thể hiện một reranker event; chưa thể kết luận về double-pass chỉ từ log.

## Điểm chưa đủ dữ liệu

Chưa thể kết luận:

- OOD threshold `0.10` có phù hợp production.
- Planner OOD có bị regex in-domain override.
- Graphiti có ảnh hưởng OOD score.
- Query Neo4j nào duplicate.
- Evidence ID có collision giữa primary/context.
- ConflictResolver nhận raw hay summarized Web payload.
- Persistence race trong request đồng thời.
- Structured conversation state persistence/validation.
- Web failure semantics từ baseline vì không có Web run.
- Reranker double-pass chỉ bằng runtime event hiện có.

## Hạng mục P0/P2 phụ thuộc runtime evidence

- P0-3 KG relation dedup: cần lookup key thực tế.
- P0-4 reranker double-pass: cần phân biệt pass và đo chất lượng/latency.
- P0-5 Graphiti/OOD: cần scenario OOD có relation keyword/no-evidence và trace gate.
- P2-1 LLM budget: cần call/purpose và budget behavior thực tế.
- P2-3 Web Summary/ConflictResolver overlap: cần payload thật.
- P2-4 persistence race: cần concurrency test, không có trong baseline tuần tự.

## Giới hạn baseline

- Baseline không chứng minh service Web hoạt động thực tế.
- Không có Web fetch/search trong scenario `web_search`.
- Không có live API/network measurement.
- Không có concurrent session test.
- Không có đủ metadata để map Neo4j query tới provision key.
- Không được suy diễn chất lượng legal answer chỉ từ `status=ok` hoặc latency.

---

# Phần III — Báo cáo Phase 1

## Trạng thái triển khai

Phase 1 đã triển khai các thay đổi offline trong working tree. Các acceptance criteria offline liên quan OOD/Web admissibility đã được kiểm tra bằng mock/fixture. Phần tích hợp Web thật chưa chạy.

## Những thay đổi đã thực hiện

### 1. Request-level OOD block

File sửa:

- `src/agents/Orchestrator.py`.

Khi planner xác định toàn bộ intent là `OUT_OF_DOMAIN`:

- Dừng trước retrieval.
- Không gọi Web.
- Trả route `ood`.
- Trả `execution_status = SKIPPED`.
- Trả thông báo ngoài phạm vi hỗ trợ.

### 2. Web evidence admissibility fields

File sửa:

- `src/agents/WebSearchAgent.py`.

Bổ sung trên `WebSource`:

- `relevance_status`.
- `support_status`.
- `admissibility_status`.

Các field được đưa vào `to_dict()` để giữ provenance khi truyền sang các tầng sau.

### 3. Mandatory Summary và evidence gate

File sửa:

- `src/agents/WebSearchAgent.py`.

Khi Web Search đã chạy:

- Luôn gọi Summary.
- Không dùng `WEB_SUMMARY_ENABLED=false` để âm thầm bỏ qua Summary.
- Gán trạng thái relevance/support/admissibility.
- Source không đủ điều kiện không được đánh dấu admissible.

### 4. ConflictResolver chỉ nhận Web evidence admissible

File sửa:

- `src/agents/Orchestrator.py`.

Chỉ Web source có `admissibility_status == "admissible"` được đưa vào phần merge/Resolver. Source chưa được đánh giá không được coi là valid legal evidence.

### 5. Test fixture và test mới

File test sửa/cập nhật:

- `tests/test_orchestrator_web.py`: Web fixture được bổ sung trạng thái admissibility.
- `tests/test_agents.py`: cập nhật test Summary theo policy bắt buộc.

File test tạo mới:

- `tests/test_phase1_policy.py`.

Test mới bao phủ:

- Request-level OOD chặn retrieval và Web.
- `INSUFFICIENT_EVIDENCE` không bị coi là OOD và vẫn có thể là Web target.
- Web source chưa admissible không được forward sang synthesis/Resolver.
- Verified anchor không bị verdict OOD chỉ vì score thấp trong nhánh intent verdict được kiểm tra.

## Kết quả kiểm thử

### Focused offline policy tests

Đã chạy targeted offline tests với mock/fixture:

```text
tests/test_phase1_policy.py
tests/test_agents.py -k ...
```

Kết quả:

```text
6 passed, 67 deselected
```

Không gọi network, Web Search thật, Tavily hoặc external API.

### Targeted regression set

Đã chạy:

```text
tests/test_phase1_policy.py
tests/test_query_decomposer.py
tests/test_orchestrator_web.py
tests/test_agents.py
tests/test_web_agent_x6.py
```

Kết quả:

```text
150 passed, 6 failed
```

Sáu test failure:

1. `tests/test_orchestrator_web.py::test_new_multi_intent_query_bypasses_global_refiner`
2. `tests/test_orchestrator_web.py::test_refiner_original_and_rewritten_query_are_returned_for_audit`
3. `tests/test_orchestrator_web.py::test_refiner_rewrite_with_invented_anchor_stops_before_retrieval`
4. `tests/test_orchestrator_web.py::test_planner_runs_before_per_intent_refiner_and_plan_is_forwarded`
5. `tests/test_agents.py::test_per_intent_synthesize_routes_string_to_text_builder`
6. `tests/test_agents.py::test_intent_answer_parser_splits_unheaded_second_paragraph_and_saves_answer`

Theo phạm vi đã thống nhất, sáu failure này chỉ được ghi nhận trong mục tồn đọng ngoài phạm vi Phase 1. Không xử lý trong Phase 1, không dùng chúng làm điều kiện chặn nghiệm thu OOD/Web admissibility nếu không ảnh hưởng acceptance criteria Phase 1, và không kết luận chúng là lỗi cũ hay mới.

## Phân loại bằng chứng

### Logic đã xác minh bằng unit test

Đã xác minh bằng mock/fixture:

- Planner-level OOD block.
- Request-level OOD không gọi retrieval/Web.
- `INSUFFICIENT_EVIDENCE` tách biệt với OOD.
- WebSource có các trạng thái relevance/support/admissibility.
- Source chưa admissible không đi vào synthesis/Resolver boundary.
- Verified anchor không bị biến thành OOD ở intent verdict test.

### Luồng phối hợp đã xác minh bằng integration test offline

Đã xác minh bằng object fixture sát runtime:

- Planner → Orchestrator OOD block.
- Internal answer → Web target khi evidence insufficient.
- WebSource/WebResult → admissibility filter → synthesis boundary.
- Web fetch/extraction fixture → Summary LLM mock → structured source fields.

### Payload thực tế đã xác minh bằng replay test

Chưa có Web payload thực tế phù hợp được lưu trong phạm vi đã kiểm tra để replay.

Các test Phase 1 dùng:

- `WebSource`.
- `WebResult`.
- Mock search client.
- Mock source fetcher.
- Mock LLM.
- Structured legal extraction fixture.

Các fixture này sát object/schema runtime hiện tại nhưng không phải bằng chứng Web Search hoạt động trong môi trường thực tế.

### Chưa thể xác minh

Chưa thể xác minh nếu không gọi live service:

- Tavily search hoạt động thực tế.
- Chất lượng nguồn trả về từ domain allowlist.
- Relevance filtering trên payload live.
- Summary LLM trên nội dung Web thực.
- Network timeout, rate limit, quota và chi phí thực tế.
- Redirect/content-type behavior trên nguồn thật.
- Current-status Web verification end-to-end.

Không tự chạy live Web/API test. Phần kiểm thử trực tiếp Web để user tự thực hiện và báo kết quả.

## Phân biệt Phase 1 với kiến trúc mục tiêu mới

Phase 1 đã triển khai và kiểm thử một phần OOD policy hiện hành: request-level OOD blocking, tách `INSUFFICIENT_EVIDENCE`, Web admissibility fields, mandatory Summary/evidence gate và boundary chỉ forward Web evidence admissible. Các kết quả, số liệu, test pass/failure và giới hạn xác minh ở trên được giữ nguyên.

Các nội dung của kiến trúc mục tiêu mới **chưa được triển khai trong Phase 1** gồm: chuẩn hóa `QueryDecomposer.py` thành Unified Planner với 6 Skill / 1 Prompt / 1 lần gọi Luna (prompt mới trong `planner_prompt.md`, adapter/parser trong `planner_skills.py`) + contract scope bốn trạng thái + conversation state; Scope Safety Gate; bounded counter-evidence probe (opt-in, dense-first, OOD đáng nghi + probe rỗng → `UNKNOWN` + clarification); Orchestrator sở hữu verify anchor + lane execution (Fast-track/Retrieval) + fallback; và chuẩn hóa Primary/Related Evidence theo lane mới. Phase 1 **không đồng nghĩa Scope Safety Gate đã hoàn thành**. Các nội dung này được lên kế hoạch trong Phase 2 theo dependency, không hồi tố vào báo cáo Phase 1.

## Các việc còn lại của Phase 1

- Không tiếp tục chia nhỏ hoặc chạy lặp lại offline tests nếu không có thay đổi code hoặc lý do kỹ thuật cụ thể.
- Không tạo Web payload giả đơn giản để thay thế replay fixture thực tế.
- Nếu user có payload Web thực tế đã lưu, có thể bổ sung replay test trong phase được duyệt.
- Phần xác minh còn lại của luồng thật là live Web integration test do user thực hiện.
- Không tự triển khai Phase 2 từ tài liệu này.

---

# Phần IV — Trạng thái và điểm tiếp tục

## Bảng trạng thái

| Phase | Status |
|---|---|
| Phase 0 | `COMPLETED` |
| Phase 1 | `PENDING_LIVE_VERIFICATION` |
| Phase 2 | `NOT_STARTED` |
| Phase 3 | `NOT_STARTED` |
| Phase 4 | `NOT_STARTED` |
| Phase 5 | `NOT_STARTED` |
| Phase 6 | `NOT_STARTED` |

`Phase 1` được ghi là `PENDING_LIVE_VERIFICATION` vì các acceptance criteria offline liên quan OOD/Web admissibility đã có focused test pass, còn Web integration thật chưa được xác minh. Sáu regression failure được ghi nhận ngoài phạm vi Phase 1 và không dùng để chặn acceptance criteria Phase 1 theo quyết định hiện tại.

## Quy tắc tiếp tục

- Không làm lại Phase 0.
- Không chạy lại offline test đã có kết quả nếu không có thay đổi code hoặc lý do kỹ thuật cụ thể.
- Không tự chạy live Web/API test.
- Không tự triển khai Phase 2.
- Không sửa `IMPLEMENTATION_PLAN.md`.
- Phase tiếp theo chỉ bắt đầu sau khi user duyệt.

## Đề xuất ngắn gọn cho Phase 2

Sau khi user hoàn tất live Web verification riêng và báo kết quả, Phase 2 bắt đầu theo dependency cứng của kiến trúc mới:

1. **Phase 2.4 trước:** read-only audit và chuẩn hóa Planner output contract (Unified Planner: `QueryDecomposer.py` + `planner_prompt.md` + `planner_skills.py`, 6 Skill / 1 Prompt / 1 Luna call + conversation state), consumer và test; chưa thiết kế Safety Gate trước khi contract ổn định.
2. **Phase 2.5 sau 2.4:** thiết kế/triển khai policy Scope Safety Gate và bounded counter-evidence probe; không dùng Hard OOD Detector, không dùng probe rỗng để xác nhận OOD.
3. **Phase 2.1 / 2.2 / 2.3:** tiếp tục các P0 inspection cũ theo runtime evidence: dedup Neo4j theo `(so_hieu, dieu, as_of_date)`, xác định reranker double-pass, và Graphiti/OOD ordering.
4. **Phase 2.6 → 2.7:** phân định lane/anchor verification, rồi tách Primary/Related Evidence và loại reranker-score OOD gates.
5. **Phase 2.8 cuối:** audit dependency/consumer/test trước khi di chuyển hoặc xóa module; không gộp source file cơ học.

Sau inspection mới đề xuất patch tối thiểu và targeted offline tests tương ứng. Không chạy ingestion, build KG, benchmark hoặc live Web trong Phase 2 nếu chưa được duyệt.
