Implementation Plan — AgentLaw (sau audit + benchmark 8 scenario)
0. Nền dữ liệu đầu vào (khai báo trước khi plan)
Đầu vào 1 — báo cáo audit: có đầy đủ trong context (V1–V9 verified, S1–S6 suspected, UNKNOWN list).
Đầu vào 2 — benchmark 8 scenario đã chạy trong phiên làm việc. P0-1 phải sử dụng trực tiếp các kết quả đã có, không mặc định chạy lại benchmark. Chỉ đối chiếu và ghi nhận những metric thực sự xuất hiện trong kết quả: route thực tế, số LLM calls, latency tổng/theo stage, reranker, Neo4j, Graphiti và Web trigger. Metric hoặc scenario không có số liệu tương ứng phải ghi rõ là chưa đủ dữ liệu; không suy diễn từ tên scenario, static audit hoặc expected call pattern.
Đã hoàn thành trong giai đoạn instrumentation (không lập lại trong plan này): runtime trace có request_id, boundary Luna (provider/model/purpose/retry/retry-sleep), Reranker, Neo4j, Graphiti, Web, các stage LegalRetrieval (understanding → routing → exact/vector → graph expansion → fusion → gap-fill → version → synthesis → validation) với inclusive_ms/exclusive_ms.
1. Kiến trúc mục tiêu (theo hướng đã thống nhất — không thiết kế lại)
Một request path có request-level LLM budget rõ ràng, gọi tuần tự có kiểm soát.
Một OOD policy duy nhất với precedence: planner OOD → per-intent OOD → retrieval score gate, và quy tắc giao với Web eligibility.
Relation contract thống nhất giữa API ↔ frontend (enum/label tiếng Việt, không lộ code nội bộ).
Backend citations[] là nguồn duy nhất cho UI; reconstruct chỉ là fallback.
Conversation state có cấu trúc (evidence/citation history) thay vì plain-text regex 2 dòng cuối.
KG/Graphiti bi-temporal là nguồn quan hệ duy nhất, lookup dedup theo key (so_hieu, dieu).
2. Bảng tổng hợp khoảng cách (hiện trạng audit → mục tiêu)
Khoảng cách	Bằng chứng	Mức
Không có LLM call budget theo request	audit §4 (kết luận "không có budget thống nhất")	Xác nhận (mặt cấu trúc)
Reranker 2 pass trong semantic flow (V1)	control flow verified; tác động latency	Xác nhận (control flow); chờ số liệu (tác động)
KG relation lookup thiếu guard dedup (V2)	pattern "populate but not checked" verified; tần suất runtime	Xác nhận (pattern); chờ số liệu (tần suất)
Relation mapping thiếu (V3)	chỉ AMENDS được map	Xác nhận
Frontend không dùng nhất quán backend citations (V4)	hai view-model citation	Xác nhận
Wizard draft không persist (V5)	React state only	Xác nhận
Conversation context plain-text, lossy (V6)	regex 2 dòng cuối	Xác nhận
Web fetch độc lập với summary gate (V7)	fetch trước gate	Xác nhận (hành vi), cần định nghĩa semantic mong muốn
Nhiều OOD gate độc lập (V8) + regex in-domain override planner OOD (V9)	4 cơ chế cùng tồn tại	Xác nhận
Graphiti có thể làm thay đổi OOD decision (S1)	hypothesis	Nghi ngờ — chờ số liệu
Web trigger ngoài ý muốn (S2) / ConflictResolver re-process (S3)	chưa kiểm payload thật	Nghi ngờ — chờ số liệu
Evidence ID collision (S5), persistence race (S4)	chưa có runtime reproduction	Nghi ngờ — chưa đủ dữ liệu
OOD threshold 0.10 chất lượng trên production	chưa đo	Chưa đủ dữ liệu
3. Hạng mục theo P0 / P1 / P2
P0 — Đúng đắn + dữ liệu ra quyết định (chạy trước)
P0-1. Xác minh 8 scenario chạy đúng luồng kỳ vọng (data gate cho P0-3/4/5, P2-3/4)

Vấn đề: cần xác định benchmark 8 scenario đã chạy có thực sự đi qua route/mục đích kỳ vọng hay không (clarification_resume phải resume thật, OOD phải bị chặn ở gate đúng, multi-intent phải per-intent).
Hướng xử lý: sử dụng kết quả benchmark đã có trong phiên làm việc, không mặc định chạy lại. Với từng scenario, chỉ đối chiếu các trường thực sự có trong output: route, gate chặn, planner_state resolved/pending, số LLM calls, latency tổng/theo stage, reranker, Neo4j, Graphiti và Web trigger. Nếu kết quả benchmark không chứa một metric thì ghi rõ metric đó chưa đủ dữ liệu; không suy diễn từ static audit hoặc expected call pattern.
Phạm vi: không sửa file và không chạy lại benchmark trong hạng mục này; chỉ phân tích kết quả đã có.
Nghiệm thu: bảng 8 scenario gồm các cột có dữ liệu thực tế, kèm cột `chưa đủ dữ liệu` cho metric bị thiếu. Scenario lệch luồng kỳ vọng phải được ghi riêng với bằng chứng runtime tương ứng.
P0-2. OOD policy duy nhất, precedence rõ (V8, V9 — xác nhận; Web current-status semantics được WP-1 chốt riêng)

Vấn đề: rule-based OOD, per-intent OOD, all-intents OOD và score gate (0.10) độc lập; regex in-domain có thể override planner OOD (V9). Cần làm rõ riêng các trường hợp: planner đánh dấu toàn request OOD; chỉ một số intent OOD trong multi-intent; exact anchor hợp lệ; semantic retrieval không đủ evidence; và quan hệ giữa Web eligibility với OOD gate.
Hướng xử lý đề xuất, cần xác nhận trước khi triển khai: (1) planner OOD toàn request dừng nhánh legal retrieval, nhưng chưa chốt có cho Web hay không; quyết định này cần dựa trên policy phạm vi Web và mục đích Web trong hệ thống; (2) multi-intent chỉ đánh dấu intent OOD là OOD, tiếp tục intent hợp lệ, trừ trường hợp toàn bộ intent OOD; (3) exact anchor đã verify được ưu tiên evidence trực tiếp và không bị score gate semantic chặn; (4) semantic không đủ evidence phải trả insufficient/clarification an toàn, không coi là success và không tự chuyển thành OOD nếu chưa có policy; (5) Web chỉ được eligible sau khi xác định OOD scope, không dùng Web evidence để phủ quyết planner OOD khi chưa có quyết định rõ. Cần xác nhận precedence cuối cùng giữa planner OOD, per-intent OOD, exact anchor, insufficient evidence và Web eligibility; không tự chốt phần chưa thống nhất. Regex in-domain chỉ là tín hiệu, không được âm thầm override planner OOD.
Phạm vi dự kiến: QueryDecomposer.py (OOD rules + regex override), LegalRetrieval.py (score gate và exact/semantic behavior), Orchestrator.py/WebSearchAgent.py (predicate Web nếu policy được xác nhận), test.
Nghiệm thu: test riêng cho planner OOD toàn request, mixed multi-intent, exact anchor hợp lệ, semantic thiếu evidence và Web eligibility; mỗi test kiểm tra route/gate/verdict thực tế. Các quyết định chưa được xác nhận phải có acceptance criterion tương ứng sau khi chốt policy.
P0-3. Guard dedup cho KG relation lookup (V2 — pattern xác nhận, tần suất chờ P0-1)

Vấn đề: _graph_relation_keys được populate nhưng không kiểm tra trước relations_of → cùng key (so_hieu, dieu) có thể gọi Neo4j lặp giữa các intent.
Hướng xử lý: tại đúng tầng (LegalRetrieval trước khi gọi self.kg.relations_of, hoặc trong KgAccess.relations_of với cache theo key+as_of_date) — chọn tầng sau khi P0-1 cho biết tần suất lặp thật. Chỉ thêm guard, không đổi kết quả dữ liệu (dedup không được bỏ sót quan hệ, kể cả khi as_of_date khác nhau phải là key khác nhau).
Phạm vi: LegalRetrieval.py hoặc KgAccess.py, không sửa Cypher/Neo4jClient.
Nghiệm thu: multi-intent trỏ cùng provision → counter neo4j_query (event có sẵn) giảm đúng bằng số lần lặp, output evidence/relation không đổi so với baseline; test regression 1 intent (không bị guard làm mất quan hệ).
P0-4. Quyết định reranker double-pass (V1 — control flow xác nhận, tác động chờ số liệu)

Vấn đề: semantic flow rerank ở _vector_hits rồi rerank lại pool đã merge Graphiti ở _final_rerank. Hai pass có vai trò khác nhau: pass đầu chọn/rút gọn vector candidate pool; pass sau xếp hạng lại pool đã được bổ sung Graphiti và áp dụng anchor pin/OOD scoring.
Hướng xử lý: chưa sửa code và không mặc định bỏ pass vì latency cao. Dùng benchmark hiện có để đo riêng latency từng pass nếu có, top-k đầu vào/đầu ra, evidence bị loại, overlap evidence và điểm/coverage cuối. Nếu benchmark hiện tại không có các trường này thì ghi rõ chưa đủ dữ liệu và cần phép thử bổ sung: chạy cùng tập query với (a) hai pass hiện tại, (b) chỉ pass đầu, (c) chỉ pass sau trên pool tương đương; so sánh top-k, evidence bị loại, anchor coverage, grounded answer/citation validation và latency. Chỉ đề xuất hợp nhất hoặc bỏ một pass khi có bằng chứng chất lượng retrieval không suy giảm; nếu chưa có bằng chứng thì giữ nguyên và chỉ ghi nhận latency.
Phạm vi (nếu có quyết định sửa): LegalRetrieval.py (điều chỉnh tham số/pipeline rerank), không đụng Reranker.py.
Nghiệm thu: báo cáo phân biệt latency từng pass, top-k/evidence bị loại, chất lượng retrieval và citation/grounding; thay đổi chỉ được chấp nhận khi chất lượng không suy giảm theo tiêu chí đã thống nhất và latency cải thiện được đo trực tiếp.
P0-5. Xác minh & chốt thứ tự OOD ↔ Graphiti (S1 — nghi ngờ)

Vấn đề: Graphiti có thể được gọi khi không có evidence (thành viên của _needs_relation) và kết quả merge trước OOD score gate.
Hướng xử lý: dùng P0-1 (trace graphiti_search trên scenario OOD không anchor / OOD có relation keyword / in-domain không evidence) xác nhận hay loại S1. Nếu xác nhận: gate Graphiti theo điều kiện (chỉ gọi khi có evidence hoặc intent hieu_luc/time_travel/so_sanh và đã qua planner-OOD), không dùng Graphiti output trong tính điểm OOD.
Phạm vi: LegalRetrieval.py (_needs_relation + đoạn gọi Graphiti trong _synthesize).
Nghiệm thu: trace OOD-without-evidence: graphiti_search = 0 hoặc không ảnh hưởng ood_gate; câu relation in-domain vẫn nhận được Graphiti context như cũ (regression).
Thứ tự P0: P0-2 song song (không phụ thuộc). P0-1 chạy đầu (hoặc song song P0-2), sau đó P0-3 → P0-4 → P0-5 lần lượt theo số liệu.

P1 — Contract correctness (độc lập, có thể chạy song song P0)
P1-1. Relation type contract đầy đủ (V3 — xác nhận)

Vấn đề: chỉ AMENDS được map tiếng Việt; GUIDES/MODIFIES/SUPPLEMENTS/code nội bộ có thể lộ ra UI.
Hướng xử lý: định nghĩa enum + label tiếng Việt một lần ở API, frontend chỉ nhận label; thêm fallback hiển thị an toàn ("Quan hệ pháp lý") thay vì raw code.
Phạm vi: api_server.py (relation mapping), frontend/src/types/chat.ts, App.tsx (display).
Nghiệm thu: synthetic response đủ 5+ relation types → UI không hiện internal code; contract test API↔frontend (response fixture).
P1-2. UI dùng citations[] backend làm nguồn chính (V4 — xác nhận)

Vấn đề: frontend lookup fixture hoặc reconstruct citation từ evidence → hai view-model khác nhau (highlight excerpt sai).
Hướng xử lý: openEvidence/CitationDrawer ưu tiên message.citations; chỉ reconstruct khi citations rỗng thật và đánh dấu rõ là reconstructed.
Phạm vi: App.tsx (openEvidence, CitationDrawer), không đổi contract API.
Nghiệm thu: response có cả citations và evidence trùng node → UI dùng citation backend (excerpt + highlight đúng); response không citations → fallback render không crash, đánh dấu "không có trích dẫn".
P1-3. Định danh evidence/citation không collision (S5 — nghi ngờ, S5 được kiểm tra bằng P1-1's fixture)

Vấn đề: cùng node_id có thể tồn tại ở cả primary và context; UI lookup theo ID không phân biệt loại.
Hướng xử lý: UI key = composite (type + node_id) hoặc backend namespace ID; chọn phương án ít thay đổi nhất: composite key phía UI trước, chỉ namespace ở API nếu S5 được xác nhận rộng trên dữ liệu thật.
Phạm vi: App.tsx (lookup/drawer), có thể api_server.py nếu chọn namespace.
Nghiệm thu: synthetic response cùng node_id ở primary + context → drawer mở đúng item theo loại; dedup hiện có (api_server) không bị phá.
P1-4. Structured conversation state (V6 — xác nhận)

Vấn đề: context chỉ là plain text; resolver đọc regex 2 dòng gần nhất; tham chiếu document/evidence các lượt trước không resolve được.
Hướng xử lý: song song (không thay thế ngay) plain text bằng structured conversation state. Backend là nơi chịu trách nhiệm tạo, chuẩn hóa và quản lý state dẫn xuất từ kết quả đã xác minh, gồm: schema/version, conversation/turn ID, document references đã resolve, evidence/citation IDs và metadata cần cho reference resolution; không đưa raw prompt/response hoặc dữ liệu frontend tự khai báo vào state có thẩm quyền pháp lý. Frontend chỉ lưu và gửi lại các trường opaque/state contract đã được backend cấp (schema_version, conversation state token/turn reference, document refs/evidence-citation IDs theo response), không tự bổ sung fact pháp lý. Backend ưu tiên structured state khi hợp lệ, kiểm tra version/schema và ownership theo conversation; nếu thiếu hoặc malformed thì degrade về plain-text regex path như client cũ, không 500 và không coi dữ liệu frontend gửi là nguồn pháp lý có thẩm quyền. Giữ các field plain-text hiện tại để tương thích.
Phạm vi: api_server.py (request/response fields + validation), Orchestrator.py (reference resolution), chatService.ts + types/chat.ts (persist/forward opaque state), không thay đổi nguồn dữ liệu pháp lý.
Nghiệm thu: hội thoại 3 lượt, lượt 3 tham chiếu evidence/document của lượt 1 → backend resolve đúng từ state đã cấp; client mới gửi đúng các trường schema/version; client cũ không gửi structured state → regex path chạy nguyên vẹn; state malformed/không đúng version bị bỏ qua an toàn và không được dùng để tạo kết luận pháp lý.
P1-5. Persist wizard draft (V5 — xác nhận)

Vấn đề: lựa chọn/index/custom text chỉ trong React state; reload giữa wizard mất.
Hướng xử lý: persist wizard draft (index, selectedOptionIds, customTexts) vào IndexedDB cùng session; restore khi reload; xóa khi wizard hoàn tất/phiếu đổi.
Phạm vi: App.tsx, db/conversations.ts.
Nghiệm thu: reload giữa wizard → trạng thái khôi phục đúng; hoàn tất wizard → draft bị dọn; draft cũ (phiếu khác) không restore nhầm.
Thứ tự P1: P1-1, P1-2, P1-5 độc lập — chạy song song. P1-3 sau P1-2 (drawer đã dùng citations, rồi mới sửa lookup key). P1-4 độc lập, cuối P1 (phạm vi API contract lớn hơn).

P2 — Giảm chi phí & overlap (phụ thuộc số liệu P0-1)
P2-1. Request-level LLM budget (kết luận audit §4 — xác nhận mặt cấu trúc)

Vấn đề: số call tăng tuyến tính theo số intent, số web source, số conflict payload; không có trần.
Hướng xử lý: thiết kế budget theo mục đích chứ không chỉ giới hạn tổng số LLM calls. Phân biệt nhóm: planning, synthesis (gồm unified/polish), gap-fill/coverage, Web summary, conflict resolution. Mỗi nhóm có trần riêng và được ưu tiên theo mức quan trọng của output (planner/route quyết định đúng luồng; synthesis là call bắt buộc để trả lời; gap-fill, Web summary, conflict là nhóm có thể degrade an toàn). Khi hết budget của một nhóm: gọi quan trọng không bị chặn, nhóm degrade được bỏ qua và phải trả về fallback an toàn kèm flag `budget_exhausted` trong metadata/runtime trace để người dùng và hệ thống biết bằng chứng có thể chưa đầy đủ; không được coi là trả lời thành công đầy đủ bằng chứng. Enforce tại tầng gọi (không thêm layer orchestration mới); mọi quyết định skip/dedupe được ghi vào runtime trace theo request_id.
Phạm vi: llm.py/Orchestrator.py/LegalRetrieval.py/WebSearchAgent.py/ConflictResolver.py (trần gọi theo purpose + trace field), không đổi prompt/model/provider.
Nghiệm thu: (1) worst-case số call/request theo từng purpose nằm trong budget (đo bằng runtime trace); (2) khi một nhóm chạm budget, output mang flag budget_exhausted và giữ behavior an toàn (không bịa, không trả thiếu bằng chứng mà không báo); (3) các call quan trọng (planner, route, synthesis) không bị chặn oan; (4) quality 8 scenario so trước/sau không thoái hóa ngoài định mức đã thống nhất.
Phụ thuộc: sau P0 (không tối ưu trước khi có số liệu — đúng nguyên tắc audit).
P2-2. Web fetch vs summary semantics (V7 — xác nhận hành vi)

Vấn đề: tắt WEB_SUMMARY_ENABLED không tắt network fetch/source extraction.
Hướng xử lý: định nghĩa flag rõ (chốt với user: fetch-only mode có ý nghĩa không?) rồi đối soát code — nếu semantic mong muốn là "tắt summary thì không fetch full-text" thì tách fetch gate; giữ nguyên hiện trạng nếu đó là hành vi có chủ ý.
Phạm vi: WebSearchAgent.py.
Nghiệm thu: behavior theo định nghĩa mới được kiểm bằng trace (web_run + fetch count), không LLM call khi summary tắt.
P2-3. Overlap WebSummary ↔ ConflictResolver (S3 — nghi ngờ)

Vấn đề: ConflictResolver có thể LLM-resolve lại nội dung web vừa được summarize (LLM tuần tự không cần thiết).
Hướng xử lý: chờ P0-1 kiểm tra payload thật (resolver nhận raw, summarized hay output synthesis); nếu trùng → truyền shared representation (summary một lần, conflict resolver dùng lại), không sửa logic resolve.
Phạm vi: Orchestrator.py (nơi dựng resolver_payloads), ConflictResolver.py.
Nghiệm thu: số LLM call nhánh conflict giảm đúng bằng phần trùng; verdict conflict không đổi trên set scenario.
P2-4. Persistence race (S4 — chưa đủ dữ liệu)

Vấn đề: 2 request đồng thời cùng session, response về sau có thể ghi context/planner state cũ lên IndexedDB.
Hướng xử lý: chạy scenario đồng thời (nằm ngoài baseline tuần tự hiện tại — đây là test, không phải benchmark tải); nếu xác nhận → thêm version/sequence trong session record, chỉ ghi khi version ≥ hiện có.
Phạm vi: db/conversations.ts, App.tsx.
Nghiệm thu: 2 request đồng thời → session cuối chứa đủ 2 message, context/planner state mới nhất, không ghi đè ngược.
P2-5. Schema/version validation cho plannerState & conversationContext

Vấn đề: state cũ/malformed từ IndexedDB không được validate; hành vi runtime chưa biết (audit UNKNOWN).
Hướng xử lý: version + validate khi nhận, malformed → degrade an toàn (reset state, không 500), log event state_validation.
Phạm vi: api_server.py/Orchestrator.py (validate), frontend gửi version.
Nghiệm thu: fuzz plannerState/conversationContext malformed → response 200, pipeline chạy lại từ đầu, không crash; runtime trace có event validation.

## WP — Web Search Policy Implementation Tasks (sau policy consolidation và W9 trace)

Các task dưới đây là **chưa triển khai**. Không đánh dấu completed nếu chưa có implementation và targeted tests tương ứng.

### WP-1. Current-status Web Verification Policy Enforcement

**Mục tiêu:** áp dụng `current_status` là `WEB_REQUIRED`; Internal KG là baseline, Web là bước verification bắt buộc. Gộp toàn bộ failure semantics của WP-8 vào cùng task.

**Phạm vi dự kiến:** Orchestrator.py, LegalRetrieval.py/QueryUnderstanding.py, WebSearchAgent.py và targeted tests. Không đổi model/provider/kiến trúc.

**Quy tắc:**
- Internal Retrieval vẫn chạy trước để cung cấp document/provision scope, relation và baseline evidence.
- Dù KG đã thỏa năm điều kiện hay còn thiếu, `current_status` vẫn phải tạo Web target để verify/update/cross-check.
- Web evidence chỉ nhập tập evidence sau các bước relevance/support/admissibility phù hợp; không mặc định mọi Web result là hợp lệ.
- Với `WEB_REQUIRED`: Web thất bại hoặc không có admissible evidence → fail closed, trả trạng thái chưa đủ căn cứ xác minh; không dùng KG cũ để khẳng định tình trạng hiện tại.
- Với `WEB_ELIGIBLE`: Web thất bại → vẫn có thể trả lời bằng Internal KG nếu evidence nội bộ đủ và hợp lệ; không được tuyên bố đã được Web xác minh.

**Nghiệm thu:**
1. Câu hỏi `current_status` luôn gọi Web sau Internal Retrieval, kể cả khi KG có baseline đủ.
2. Web unavailable/failed/no admissible evidence trong `WEB_REQUIRED` không cho phép kết luận "còn hiệu lực"; output là `UNKNOWN`/insufficient basis và trace ghi failure.
3. Query `WEB_ELIGIBLE` có Web failure vẫn trả lời được khi internal evidence đủ, đồng thời không gắn nhãn Web-confirmed.
4. Multi-intent áp dụng theo intent; current-status intent không làm thay đổi policy của intent khác.

**Dependency:** P0-1/P0-2; không phụ thuộc WP-4/WP-5. WP-1 là prerequisite cho WP-2.

### WP-2. Current-status Five-condition Verification Gate

**Mục tiêu:** sau khi đã thu thập Internal KG evidence và Web evidence hợp lệ, xử lý relevance/admissibility và reconciliation, đánh giá đủ năm điều kiện current-status.

**Luồng bắt buộc:**
1. Thu thập Internal KG baseline.
2. Thực thi Web vì `current_status` là `WEB_REQUIRED`.
3. Đánh giá relevance, support và admissibility của Web evidence; chỉ evidence hợp lệ mới được bổ sung.
4. Reconcile internal và Web evidence, relations và temporal data.
5. Sau reconciliation mới đánh giá năm điều kiện.

Không được kiểm tra KG thiếu dữ liệu rồi kết luận `UNKNOWN` trước khi Web có cơ hội bổ sung evidence. Sau reconciliation, thiếu bất kỳ điều kiện nào hoặc còn quan hệ pháp lý chưa giải quyết → `UNKNOWN`/insufficient basis. Gate phải phân biệt document-level và provision-level effectiveness; partial amendment không tự động làm mất hiệu lực toàn văn bản.

**Nghiệm thu:** đủ/thiếu từng điều kiện được kiểm tra sau reconciliation; missing `invalid_at` không suy ra còn hiệu lực; unresolved relation không được coi là current confirmation; document-level và provision-level verdict không bị trộn.

**Dependency:** WP-1; WP-3 và WP-4 phải cung cấp role/relevance/admissibility result trước khi gate chạy. P0-3 KG relation dedup nên hoàn thành trước WP-2; P0-5 chỉ là dependency nếu Graphiti relation evidence được dùng.

### WP-3. Evidence Role and Admissibility Contract

**Mục tiêu:** phân biệt intended use thay vì một trust score chung.

**Roles:** `DISCOVERY`, `SUPPORTING_EVIDENCE`, `LEGAL_CONFIRMATION`, `UNVERIFIED`. Giữ độc lập `relevance_status`, `support_status`, `admissibility_status`; không thêm scoring threshold ở task này.

**Nghiệm thu:** secondary source có thể discovery/supporting context nhưng không tự động legal confirmation; official source vẫn phải đúng document/provision/claim/temporal window; admissibility đánh giá theo intended use.

**Dependency:** WP-1; WP-3 là dependency của WP-4 và WP-2. P2-3 payload inspection cung cấp input nhưng không cần chờ optimization hoàn tất.

### WP-4. Web Summary and Relevance Gate

**Mục tiêu:** Summary + relevance assessment sau Fetch/Extract và trước ConflictResolver.

**Output tối thiểu ở mức policy:** summary, per-intent relevance/support/admissibility outcome, provenance/evidence references và rejection reason; schema cụ thể phụ thuộc WP-6 payload inspection.

**Nghiệm thu:** `IRRELEVANT` không vào Resolver như valid evidence; `UNCERTAIN` không auto-accept; Summary failure không coi evidence chưa đánh giá là admissible; nếu một LLM call thực hiện cả summary và filtering thì output phải tách nhiệm vụ.

**Dependency:** WP-3; P2-2 semantic decision về summary flag; P2-3 để kiểm tra overlap Summary/ConflictResolver. WP-4 phải hoàn thành trước WP-2 gate.

### WP-5. Independent Verification for `UNCERTAIN`

**Mục tiêu:** cho phép promotion có điều kiện sau independent verification, không chỉ gọi lại cùng LLM trên cùng input.

**Trạng thái:** chưa triển khai và chờ chốt verification methods được phép.

**Nghiệm thu dự kiến:** `UNCERTAIN` bị loại khỏi admissible evidence trước verification; promotion chỉ khi có thêm evidence hoặc phương pháp độc lập (canonical/official fetch, document anchor, content/version check, temporal relation check); vẫn không đủ căn cứ thì giữ `UNCERTAIN`/reject.

**Dependency:** WP-3 và WP-4; WP-2 nếu evidence dùng cho current-status. Phải được chốt independent verification rule trước khi code.

### WP-6. Web Evidence Identity — payload inspection trước schema

**Mục tiêu:** giữ provenance end-to-end nhưng **không chốt trước schema ID cố định**.

**Phase A — bắt buộc inspect payload thực tế (read-only):**
1. WebSearchAgent: xác định object/field định danh hiện có trên raw result, WebSource, extraction output.
2. Orchestrator: xác định điểm chuyển WebSource → SourceInfo/resolver payload và field bị mất/đổi tên.
3. Web Summary: xác định summary output, source/evidence references và khả năng giữ quan hệ derived-from.
4. ConflictResolver: xác định input/output evidence fields, accepted/rejected/uncertain representation.
5. Synthesis: xác định evidence/citation IDs thực sự được đưa vào prompt và final output.
6. Đối chiếu backward compatibility, object collision và các cấu trúc tương đương đã tồn tại; không tạo field/ID trùng lặp.

**Phase B — sau inspection:** chỉ khi có kết quả Phase A mới thiết kế evidence identity contract, chọn/điều chỉnh schema và cập nhật Plan. Schema mục tiêu phải hỗ trợ truy vết result/source/evidence và derived summary, nhưng tên field/ID strategy chưa được chốt trước inspection.

**Nghiệm thu:** có payload map và provenance-loss report; có quyết định schema dựa trên code thực tế; test tương thích chỉ được định nghĩa sau Phase A.

**Dependency:** WP-3/WP-4 ở mức contract; P1-2/P1-3 cho citation/UI compatibility; P2-3 cho resolver payload evidence; không được coi WP-6 completed chỉ vì đã đề xuất các tên ID.

### WP-7. Temporal-safe Web Cache Contract

**Mục tiêu:** cache đúng theo thời gian và context, chưa chốt TTL.

**Yêu cầu:** cache phải phân biệt query, intent, freshness mode, cutoff/as-of, document/provision anchor, domain/filter parameters và các tham số ảnh hưởng kết quả; evidence cache gắn source identity/content version/extraction policy.

`latest_publication` và `current_status` không dùng search/evidence cache cũ nếu không chứng minh temporal fitness. Cache hit/miss/bypass/layer phải trace được. Không chốt số giờ, TTL hoặc invalidation algorithm trong task này.

**Nghiệm thu:** test cache key/context collision và stale-cache bypass/fitness; không làm thay đổi legal result khi context khác nhau.

**Dependency:** WP-1 và WP-2 correctness; thực hiện sau correctness core và trước/hoặc cùng P2 optimization. Không phụ thuộc WP-5 nếu cache không lưu uncertain evidence.

### WP dependency/order sau khi bổ sung

```text
P0-1 → P0-2 → WP-1
P0-3 → WP-2 (sau WP-1)
WP-3 → WP-4
WP-3 + WP-4 → WP-2
WP-3 + WP-4 → WP-5
P2-3 payload inspection + P1-2/P1-3 → WP-6 Phase A
WP-6 Phase A → WP-6 Phase B/schema
WP-1 + WP-2 → WP-7
WP-2 → các tối ưu Web/cost tiếp theo
```

Các dependency P0/P1/P2 đã có trước đó vẫn giữ nguyên trừ điều chỉnh bắt buộc trên. Failure semantics trước đây thuộc WP-8 đã được gộp hoàn toàn vào WP-1 và không còn task WP-8 độc lập.

4. Điểm chưa đủ dữ liệu (không kết luận trước khi có số)
Cần gì	Từ đâu	Chặn hạng mục nào
Số LLM call, latency theo stage, count reranker/neo4j, web trigger + lý do, route thực của 8 scenario	Chạy scripts/benchmark_api.py (runner + instrumentation đã có)	P0-3, P0-4, P0-5, P2-1, P2-3, P2-4
Graphiti có được gọi khi no-evidence + ảnh hưởng OOD score không	trace graphiti_search trên P0-1 (scenario OOD)	P0-5
Evidence ID collision trên dữ liệu thật (cross-type)	P0-1 (response có cả primary + context)	P1-3 (phương án)
Payload thật của ConflictResolver	inspect payload trong trace P0-1 (scenario conflict)	P2-3
Chất lượng OOD threshold 0.10 trên production	ngoài phạm vi 2 đầu vào	Không chặn P0; ghi nhận riêng
