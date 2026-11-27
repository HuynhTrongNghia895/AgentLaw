# AgentLaw — Unified Web Search Policy

**Status:** consolidated policy and code-alignment report. This document does not change runtime behavior.

## 1. Scope and ownership

AgentLaw supports Vietnamese enterprise and tax law. Web data is untrusted supporting input; internal Registry/Neo4j/Graphiti and verified legal evidence remain primary. Missing admissible evidence must fail closed.

Scope states are `IN_DOMAIN`, `OUT_OF_DOMAIN`, and `AMBIGUOUS`. OOD must not be converted into a legal answer through Web. Ambiguous scope or missing clarification is resolved before Web. Planner supplies semantic signals; Orchestrator owns the final Web decision. A regex or LLM signal must not silently override planner OOD.

## 2. Web decisions and precedence

Each intent has an independent decision: `WEB_REQUIRED`, `WEB_ELIGIBLE`, `WEB_NOT_NEEDED`, or `WEB_BLOCKED`.

Precedence:

1. `OUT_OF_DOMAIN` → `WEB_BLOCKED`.
2. `AMBIGUOUS` or required clarification → stop and clarify; do not use Web to guess.
3. `latest_publication` → `WEB_REQUIRED`, even with internal evidence.
4. `current_status` → `WEB_REQUIRED` at policy level. Web Search is a **necessary verification step** for current effective-status questions; it is not merely a fallback when internal evidence is missing. Internal KG provides the collected data and legal relationships as a baseline; Web Search verifies, updates, and cross-checks the current effective status. Whether the five conditions are already satisfied internally determines the reconciliation burden, not whether Web is called. The agent must not conclude a document is still effective based solely on KG attributes. It must cross-check amendment, replacement, and repeal documents and related legal relationships, and distinguish document-wide effectiveness from per-provision effectiveness, and issue date from effective date from the applicable time window of each provision. The five check conditions in §3.1 apply. If evidence is insufficient or Web cannot verify the current status, the agent must answer "insufficient basis to determine effectiveness" — it must not default to "document is still effective".
5. `historical_as_of` → prefer KG/internal evidence at the requested time; Web is `WEB_ELIGIBLE` only when internal evidence is missing or insufficient.
6. Ordinary query with missing, irrelevant, or incomplete internal coverage → `WEB_ELIGIBLE`.
7. Ordinary query with sufficient admissible internal evidence and no freshness requirement → `WEB_NOT_NEEDED`.

Internal retrieval runs before Web by default. Web runs only after reconciliation between the initial policy signal and actual internal evidence quality/coverage. Multi-intent decisions, evidence coverage, and gap filling are per intent; OOD intents are excluded while valid intents continue.

## 3. Temporal and legal validation

Publication/issue date and effective date are distinct. `invalid_at` missing means `UNKNOWN`, not still effective. Amend/repeal/replace of one provision does not invalidate an entire document automatically. Conflict resolution does not select the newest publication by date alone: it checks same document/provision, `AMENDS`/`REPLACES`/`REPEALS`, and temporal applicability.

`latest_publication` requires genuinely current publication evidence, not merely the newest date in an untrusted snippet. `current_status` requires a demonstrated effective window and valid query cutoff. `historical_as_of` is evaluated at the requested time.

### 3.1 Current-status verification conditions

Before asserting that a document or provision is currently effective, all five of the following conditions must be satisfied:

1. **Time reference** — There is a defined time point for which effectiveness is being determined (query cutoff or explicit "as of" date).
2. **Document scope** — The scope of related documents is sufficient: all documents that may have amended, replaced, or repealed the target provision are identified.
3. **Relationship verification** — Amendment, replacement, and repeal relationships have been verified (via KG or verified Web evidence), not merely asserted from unverified source snippets.
4. **Provision window** — The applicable time window of the specific provision in question has been determined (issue date, effective date, and any `invalid_at`).
5. **No unresolved relationships** — No related legal relationship (pending amendment, pending repeal, conflicting document) remains unresolved.

If any condition cannot be satisfied, the agent must return "insufficient basis to determine effectiveness" — it must not default to "the document is still effective". A missing `invalid_at` in the KG does not satisfy condition 5; it means the status is `UNKNOWN`.

Note on `current_status`: satisfying all five conditions internally does **not** waive the Web call. It defines the reconciliation baseline that Web verification is compared against. Web remains `WEB_REQUIRED` regardless (§2 item 4). Internal evidence answers "what does the KG already hold"; Web answers "is that still true now".

Document-level vs provision-level effectiveness:

- A document may be partially amended (some provisions repealed, some retained) while the document as a whole remains in force.
- An amendment to one provision does not invalidate the entire document.
- Issue date, effective date, and the applicable time window are distinct for each provision and must not be conflated.

## 4. Evidence lifecycle and contract

Lifecycle: `Source → Document → Evidence → Claim Support`.

Minimum Web evidence contract:

| Field | Meaning |
|---|---|
| `intent_id` | Owning intent |
| `source_url` | Provenance URL |
| `source_role` | `DISCOVERY`, `SUPPORTING_EVIDENCE`, `LEGAL_CONFIRMATION`, or `UNVERIFIED` |
| `authority_tier` | `official`, `secondary`, or `unknown` |
| `extraction_status` | Extraction outcome |
| `support_status` | Supports the intent/claim or not |
| `temporal_status` | Temporally applicable or `UNKNOWN` |
| `admissibility_status` | Allowed downstream or rejected |
| `reject_reason` | Stable rejection code |
| `relevance_status` | `RELEVANT`, `IRRELEVANT`, or `UNCERTAIN` (§6.3) |
| `relevance_reason` | Short reason when `IRRELEVANT` or `UNCERTAIN` |
| `publication_date` / `effective_date` / `invalid_at` | Only when verified |

Evidence ID fields (`result_id`, `source_id`, `evidence_id`) are defined in §7.

Secondary sources never become official merely because their domain is allowlisted. Quality is assessed at evidence/claim level. Only admissible evidence enters ConflictResolver and synthesis. Official relation extraction may be marked verified only when document identity, full text, exact quote, effective date, and affected provision satisfy the existing extractor conditions.

## 5. Domain validation and Evidence validation

### 5.1 Current domain hierarchy (verified in code)

The allowlisted domain set and authority-tier classification are defined in `WebSearchAgent`:

| Domain | Authority tier | Role in pipeline |
|---|---|---|
| `vbpl.vn` | `official` | Allowed for search; full-text fetch permitted; can produce verified legal evidence |
| `chinhphu.vn` | `official` | Allowed for search; full-text fetch permitted; can produce verified legal evidence |
| `thuvienphapluat.vn` | `secondary` | Allowed for search; snippet-only (no full-text fetch); evidence is candidate, not verified |

`WebSearchAgent._official_domain()` returns `True` only for hosts matching `vbpl.vn` or `chinhphu.vn`. `WebSearchAgent._domain_allowed()` returns `True` for any of the three allowlisted domains. In `run()`, only sources with `authority_tier == "official"` undergo full-text fetch; secondary sources are marked `secondary_snippet_only` and their evidence extraction operates on the search snippet, not full text.

### 5.2 Limitations of domain classification

Domain classification determines **source credibility tier**. It does not determine:

- Whether the content on a reliable domain is relevant to the question.
- Whether the content on a reliable domain is accurate for the claim being made.
- Whether a secondary source can be treated as official confirmation of legal status.

A page on an official domain that is a navigation sidebar, an unrelated document, or a DDoS apology is still a page on a reliable domain — domain credibility does not substitute for content-level relevance or accuracy checks.

### 5.3 Domain validation vs Evidence validation

Domain validation and evidence validation are two independent steps:

- **Domain validation**: Is the source from an allowlisted domain? What is its authority tier? This is a gate applied at search and fetch time.
- **Evidence validation**: Is the specific content relevant to the intent? Does it support the claim? Can it be admitted as legal evidence? This is assessed per evidence item, per intent.

Four distinct concepts must be separated in any evidence assessment:

| Concept | Definition |
|---|---|
| Source credibility | Trustworthiness of the source, derived from domain tier |
| Relevance | Whether the content is topically related to the specific intent |
| Support | Whether the content actually supports the claim being made |
| Legal admissibility | Whether the evidence meets the conditions to be used as a legal basis |

A source can be highly credible (official domain) but contain irrelevant content. Content can be relevant but not actually support the claim. Content can support a claim but still be inadmissible as legal evidence if it is a secondary source without full-text verification. These four assessments are independent; passing one does not imply passing another.

Secondary sources (including `thuvienphapluat.vn`) are never automatically treated as official confirmation of legal status. Their evidence is `UNVERIFIED` until corroborated by an official source or verified extraction.

## 6. Web Summary and Relevance Filtering

### 6.1 Position in pipeline

Web Summary + Relevance Filtering is the standard processing step when Web evidence exists. It runs after Fetch + Extract and before ConflictResolver.

### 6.2 Verified current behavior

The runtime flag `WEB_SUMMARY_ENABLED` (default `false`) controls only the LLM summarization call in `WebSearchAgent.summarize()`. When set to `false`, search, fetch, and extraction still run; only the LLM summary step is skipped. The extracted evidence is passed directly to ConflictResolver without a summary/relevance-filtering pass.

This is the **verified current behavior**. The policy in §6.3 describes the **desired policy**, which is not yet implemented. No runtime flag change or migration is implied by this document.

### 6.3 Desired policy

When Web evidence exists, the Web Summary + Relevance Filtering step must:

- Synthesize the extracted content.
- Assess relevance per intent.
- Detect evidence that is irrelevant or does not support the claim.
- Preserve provenance and evidence ID.
- Produce structured output for ConflictResolver.

Relevance classification per evidence item:

| Status | Meaning | Downstream behavior |
|---|---|---|
| `RELEVANT` | Content is topically related to the intent and supports the claim | May proceed to ConflictResolver as admissible evidence |
| `IRRELEVANT` | Content is not related to the intent or does not support any claim | Must not proceed as valid evidence; must be rejected with `reject_reason` |
| `UNCERTAIN` | Relevance cannot be determined from available content | Must not be auto-accepted; must be flagged and excluded from admissible evidence unless verified by a separate step |

`IRRELEVANT` evidence must not be passed to ConflictResolver as valid evidence. `UNCERTAIN` evidence must not be auto-accepted; it requires explicit verification.

Summary and relevance filtering may be performed in a single LLM call, but the results of each task (summary text, relevance classification, support assessment) must be distinguishable in the output.

The LLM must not:

- Decide legal effectiveness.
- Determine document authenticity.
- Determine legal admissibility.

These decisions remain with the evidence-level admissibility rules and the ConflictResolver.

If the summary step fails (LLM error, timeout), evidence that has not been assessed must not be treated as having passed the check. Failed assessment → `UNCERTAIN` or `unverified`, not `RELEVANT`.

## 7. Evidence ID and Traceability

Each piece of Web evidence must carry a stable identity chain across the full pipeline:

`Web Search → Fetch → Extract → Web Summary → ConflictResolver → Synthesis`

Minimum ID and metadata fields:

| Field | Scope |
|---|---|
| `request_id` | Unique per API request |
| `intent_id` | Owning intent (single-intent: `intent-1` or empty; multi-intent: `intent-1`, `intent-2`, …) |
| `result_id` | Identifies the raw Web search result (Tavily item before filtering) |
| `source_id` | Identifies the WebSource after filtering (URL + authority tier) |
| `evidence_id` | Identifies the extracted evidence item (stable hash or sequential ID) |
| `relevance_status` | `RELEVANT`, `IRRELEVANT`, or `UNCERTAIN` |
| `relevance_reason` | Short reason when `IRRELEVANT` or `UNCERTAIN` |
| `admissibility_status` | Whether the evidence was admitted to ConflictResolver / Synthesis |

The ID chain must allow:

- Determining which evidence was kept, rejected, or passed downstream.
- Tracing the source of each evidence item back to the original search result.
- Identifying which evidence items actually appear in the final answer.
- Diagnosing incorrect answers by locating which boundary introduced the error.

Full content is not required in the trace; IDs and metadata are sufficient. This is a design requirement for traceability; it does not mandate immediate instrumentation.

## 8. Cache semantics

Three distinct conceptual layers are required:

1. Search-result cache: query/result metadata; must not silently satisfy freshness-sensitive requests.
2. Fetched-page cache: page content keyed by source identity and freshness/version semantics.
3. Extracted-evidence cache: parsed evidence keyed by source content/version and extraction policy.

`latest_publication` bypasses stale search-result cache. Cache hit/miss/bypass and layer must be traceable. Exact TTL, invalidation, and key semantics remain open (§11, item 2).

## 9. Trace contract

Trace is metadata-first: no secrets, prompts, full legal text, or unbounded page content. At minimum it records `request_id`, scope and per-intent Web decision, internal evidence count, Web status (`ok`, `no_result`, `unavailable`, `failed`), cache state, filtering/fetch/extraction outcomes, reject reasons, `relevance_status` and `relevance_reason` per evidence item, `resolver_input_count`, `synthesis_input_count`, and final verified/provisional/clarification/fail-closed status.

The trace should reconstruct: `Raw Results → Filtered Results → Fetched Pages → Extracted Evidence → WebSource/SourceInfo → ConflictResolver Payload → Synthesis Input → Final Answer`.

Evidence ID fields from §7 are part of the trace contract: each boundary event must carry the IDs of the evidence items it processed.

## 10. Decisions closed

- Web is domain-restricted and untrusted.
- Internal retrieval precedes Web by default.
- Planner does not own the final Web decision; Orchestrator applies policy.
- OOD is not silently overridden by Web or regex.
- Decisions and coverage are per intent.
- `latest_publication` requires Web.
- Provenance survives downstream processing.
- Only admissible evidence enters ConflictResolver/synthesis.
- Missing `invalid_at` is `UNKNOWN`.
- Trace is metadata-first and excludes secrets/full legal content.
- Required-Web failure is fail-closed/unverified.
- Web Search is a necessary verification step for `current_status` questions, not merely a gap-fill fallback (§2 item 4, §3.1).
- `WEB_SUMMARY_ENABLED=false` disables only the LLM summary; search, fetch, and extraction still run (§6.2 — verified current behavior).
- Domain validation and evidence validation are independent steps (§5.3).
- `IRRELEVANT` evidence must not proceed as valid evidence; `UNCERTAIN` must not be auto-accepted (§6.3).
- LLM does not decide legal effectiveness, document authenticity, or legal admissibility (§6.3).

## 11. Open decisions

1. The enum choice for `current_status`: whether it is always `WEB_REQUIRED` when the five check conditions (§3.1) cannot be fully satisfied by internal evidence, or may remain `WEB_ELIGIBLE` when internal evidence partially satisfies them. This requires product-owner approval.
2. Exact TTL/invalidation/key semantics for the three cache layers (§8).
3. Exact claim/evidence admissibility thresholds (§4, §5.3).
4. Runtime/API migration plan for the complete evidence ID and relevance contract fields (§4, §7, §9).
5. Behavior for unavailable Web under `WEB_ELIGIBLE` versus `WEB_REQUIRED` (§5).
6. Exact historical W9 log identity and whether controlled reproduction may ever be authorized.
7. Whether the `UNCERTAIN` relevance status can be promoted to `RELEVANT` through a secondary verification step, or must always be excluded from admissible evidence (§6.3).

## 12. Current implementation observed (no changes made)

### 12.1 Domain hierarchy

`WebSearchAgent._official_domain()` classifies `vbpl.vn` and `chinhphu.vn` as `official`; `thuvienphapluat.vn` as `secondary`. `WebSearchAgent._domain_allowed()` accepts all three. In `run()`, only `official`-tier sources undergo full-text fetch; `secondary` sources are marked `secondary_snippet_only` and their extraction operates on the search snippet.

### 12.2 Web pipeline

- `WebSearchAgent.search()` applies allowlisted-domain, document-anchor, and narrow title/content filters; it creates `WebSource` with authority tier.
- `WebSearchAgent.run()` has one in-memory case-folded query cache, fetches official pages, extracts evidence, and optionally summarizes. It does not have three separate cache layers (§8).
- `WEB_SUMMARY_ENABLED` (default `false`) controls only the LLM summary call; search, fetch, and extraction are not gated by this flag (§6.2).

### 12.3 Orchestrator and resolver

- `Orchestrator._web_targets()` derives eligibility from temporal intent, relation wording, empty internal execution, or missing evidence; it does not expose the consolidated decision enum (§2).
- `_run_web()` uses a thread pool for eligible targets; it does not expose a distinct reconciliation phase.
- `_synthesize()` maps WebSource into SourceInfo and resolver payloads, but current objects do not carry the full evidence ID or relevance fields from §4 and §7.
- Existing tracing records `web_decision`, `web`, and `web_run` metadata, but not the per-evidence ID chain required by §7 or §9.

These are alignment findings, not approved code changes.
