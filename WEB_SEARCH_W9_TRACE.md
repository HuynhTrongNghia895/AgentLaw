# AgentLaw — Read-only Trace Report: W9

## Scope and method

This is a read-only inspection. No source code, prompt, configuration, instrumentation, reproduction, benchmark, or runtime call was changed or executed. Inspected the existing WebSearchAgent, Orchestrator, LegalSourceExtractor, ConflictResolver, tracing implementation, benchmark scenario definitions, and historical evaluation artifacts.

## Case identity

The repository does not contain a historical artifact explicitly identified as `W9`, nor a transcript whose query/result identity can be mapped unambiguously to the handoff description “Web trả nội dung không liên quan như chăn nuôi hoặc điểm đại học”. The available historical diagnostic file `evaluation/results/trace_diagnostic_pA.json` contains S1, S5, S7, and S8, and was run with `use_web=False`; therefore it is not a Web trace for W9.

The artifact does show an unrelated-content symptom in an internal evidence answer: S7 contains a multi-intent question including “chạy đèn đỏ”, but that is not evidence of a Web failure. Another historical acceptance artifact contains “chăn nuôi” in an internal legal evidence text for a VAT provision; `web_sources` is empty there. Neither artifact proves the W9 Web path.

## Boundary-by-boundary result

| Boundary | Evidence found | Status |
|---|---|---|
| Raw Tavily Results | `WebSearchAgent.search()` receives `self._client.search(...)`, but no persisted raw response is stored. No W9 raw payload/log found. | **Not verifiable** |
| Filtered Results | Current code filters host, `aigiaoduc`, education title terms, and explicit document anchors. No W9 filtered-result record found. | **Not verifiable for W9**; current filter behavior is confirmed statically |
| Fetched Pages | `run()` fetches official-domain pages only; secondary sources remain snippet-only. No W9 fetch URL/status or redirect record found. | **Not verifiable** |
| Extracted Legal Evidence | `extract_legal_evidence()` is called for each source using full text for official pages or snippet for secondary pages. No W9 extraction payload found. | **Not verifiable** |
| WebSource / SourceInfo | `_synthesize()` maps every WebSource to a SourceInfo, including URL, title, content, authority, dates, extraction and verified relationships. No W9 object snapshot found. | **Not verifiable** |
| ConflictResolver payload | Per-intent payloads include `internal_sources`, `web_sources`, `web_block`, and verified resolution; single-intent path calls `resolver.resolve(...)`. No serialized W9 payload or resolver trace found. | **Not verifiable** |
| Synthesis input | Current code can pass Web content into resolver/synthesis. Existing trace records synthesis summary metadata, not the complete input membership. No W9 synthesis-input record found. | **Not verifiable** |
| Final answer | No final answer with a stable W9 request/trace ID found. | **Not verifiable** |

## What current code can establish (not W9 evidence)

1. Search uses Tavily with the allowlisted domains and `max_results=3`.
2. Search filtering is performed after the Tavily response, so raw-result contamination would be upstream of filtering; however, no raw W9 response exists to determine whether contamination entered there.
3. `WebSearchAgent.run()` has an in-memory query-keyed cache and performs fetch/extraction before the optional summary flag check. This explains a possible fetch-vs-summary behavior difference but does not establish W9 causality.
4. The current runtime trace records metadata events such as `web_decision`, `web`, and `web_run`; it intentionally does not persist full legal content or resolver payload contents. This creates a trace gap for membership proof through the W9 boundaries.
5. In `_synthesize()`, WebSource content is copied into Web blocks and SourceInfo objects. A source that survives search filtering can therefore reach resolver input unless a later, evidence-level admissibility mechanism excludes it. The current inspected path does not expose a complete W9 admissibility record.

## Root cause conclusion

**Root cause is not determined.** There is insufficient historical evidence to distinguish among:

- contamination already present in raw Tavily results;
- a filtering/domain/content-relevance failure;
- redirect or fetched-page mismatch;
- extraction producing unrelated evidence;
- source mapping or resolver payload propagation;
- synthesis selecting unrelated Web content.

Assigning the root cause to any one boundary would be speculation and would violate the read-only trace scope.

## Trace gaps

- No W9 request ID, query, timestamp, or historical transcript.
- Raw Tavily results are not persisted.
- Filter decisions and rejected-result reasons are not persisted per result.
- Fetch redirect/final URL and fetched-page identity are not part of the available W9 trace.
- Extraction output is not persisted in the historical artifacts.
- Resolver and synthesis input membership is not serialized in the available trace.
- No stable evidence/admissibility status exists in the current WebSource contract sufficient to prove why an item was accepted or rejected.

## Approval-required next steps

Before any code task, approval is required for one of these narrow options:

1. **Historical-only:** provide or identify the W9 log/artifact so the same boundaries can be traced without reproduction.
2. **Controlled observability:** approve minimal metadata-only instrumentation for the Web boundaries, with no legal-content dump, followed by one explicitly authorized reproduction of W9.
3. **Policy implementation:** approve a separate code task to implement the consolidated policy and evidence contract; this must not be inferred from this trace report.

No blacklist, quality gate, orchestration change, WebSearchAgent change, ConflictResolver change, or benchmark was performed here.
