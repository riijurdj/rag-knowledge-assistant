# ADR-001: Ingestion identity and collection strategy

**Date:** 2026-10-19
**Status:** Accepted

## Context

`ingest_document()` reads one fixed file (`data/api_troubleshooting.txt`), so uploaded documents are never indexed or searchable. Its chunk IDs, `{source}_chunk_{index}`, also break in three ways:

- Two different files with the same name overwrite each other's chunks.
- The same file uploaded under a new name is stored twice.
- An edited document that becomes shorter leaves its old chunks behind, and they can still be retrieved and cited.

Ingestion needs a reliable way to identify documents and chunks, and a clear place to store them, before the code is refactored.

## Decisions

### A. Chunk ID scheme
Use `{doc_hash}:{chunk_index}`, where `doc_hash` is the first 12 hex characters of the SHA-256 of the normalised full text.

### B. Re-uploading a source name with changed content
Delete every chunk with that `source`, then ingest the revised document (status `"replaced"`).

### C. Duplicate content under a different source name
Return `status="duplicate"` and identify the original source in `duplicate_of`. Nothing is embedded or stored.

### D. Collection strategy
Use a separate `uploaded_documents_local` collection for uploads. It uses the same embedding model (`nomic-embed-text`) as the queries that search it.

## Trade-offs accepted

### A
- **Any edit changes every chunk ID.** The hash covers the whole document, so editing one paragraph produces a new `doc_hash`, and every chunk gets a new ID and is re-embedded, including the chunks that didn't change. This is acceptable for short HR policies. A hash per chunk would avoid it, but then chunk IDs would no longer say which document they belong to.
- **Truncated hash.** 12 hex characters is 48 bits. The hash identifies a whole document, and `chunk_index` separates chunks within it, so the size of a document doesn't matter. The risk is two different documents sharing a hash, which becomes likely only at around 16 million documents (the birthday bound). That is negligible at this scale.

### B
- **No version history.** The old version is deleted, so if a user wanted to keep both versions (for example, the 2025 and 2026 leave policy), the old one is lost.
- **Not atomic.** If the old chunks are deleted and embedding then fails, the document disappears from the collection. Mitigation: embed the new chunks first, and delete and write only after embedding succeeds.

### C
- **Only the first name is stored.** If two files have identical content and both names matter, the second isn't recorded, and sources will only ever show the first filename.
- **The status is `"duplicate"`, not `"unchanged"`.** `"unchanged"` means the *same* source name with the same hash.

### D
- **Retrieval must be pointed at the right collection.** `retrieve_context()` currently queries only the troubleshooting collection, so it has to be changed to query `uploaded_documents_local` (Day 2).
- **One query can't search both collections.** Searching across both means two queries and merging results.
- **Two collections to manage.** Each needs its own reset and monitoring.
- **Same embedding model required.** Vectors from different models can't be compared, so both collections and all queries must use `nomic-embed-text`.

## Revisit when

- Users need **version history** or an audit trail of older policy versions (decision B).
- Edits to large documents become common enough that **re-embedding everything** is too slow or costly (decision A). Move to per-chunk hashing.
- The corpus grows to **millions of documents**, where a 12-character hash could collide (decision A).
- Different documents need to be **shown under several names** (decision C).
- **Multiple customers or departments** share the system, or documents need **per-document access control**. Collections or metadata filters would then be organised by tenant (decision D).
- The embedding model changes. All vectors would need to be rebuilt in a new collection.
- **Metadata-only updates.** `ingest_document()` identifies "unchanged" purely by content hash. If a document's text is unchanged but its metadata (`doc_type`, `department`) should change, the function currently returns `status="unchanged"` and leaves the OLD metadata in place - it never re-embeds, so it never gets a chance to write new metadata either. The Day 6 workaround is to delete and re-ingest the document to force new metadata in. The preferred long-term fix: when content is unchanged but incoming metadata differs from what's stored, update the existing chunks' metadata in place (a Chroma `update()`/`upsert()` of just the metadata fields) without re-embedding - this avoids wasted embedding calls while still keeping metadata current. Not implemented now; only recorded here as a known gap, to be fixed if it starts causing a real problem rather than speculatively.

---

# ADR-002: Upload handling and retrieval scope

**Date:** 2026-10-20
**Status:** Accepted

## Context

Day 1 made ingestion safe and content-addressed, but retrieval still only ever searched the original troubleshooting collection - an uploaded document was indexed but never retrievable. The application has since grown into a FastAPI backend (`src/api.py`, `src/rag_service.py`) behind a multipage Streamlit UI (`pages/1_Ask.py`, `pages/2_Documents.py`): uploads and deletions happen on the Documents page, questions and source selection happen on the Ask page, and the two communicate only through the indexed state in Chroma - not through shared Streamlit session state. Five decisions were needed to make that split safe.

## Decisions

### A. UI deduplication
Indexing is **button-gated**: `pages/2_Documents.py` only calls `POST /documents` inside `if st.button("Upload and index selected files")`, so an unrelated rerun of the page (switching tabs, an autosave, a widget interaction elsewhere) can never silently re-trigger ingestion the way an unconditional per-rerun loop would. On top of that, Day 1's storage-level idempotency (`ingested`/`unchanged`/`replaced`/`duplicate`) means even a deliberate repeat click or a genuine duplicate file produces a clear status message rather than a second entry in Chroma. There is no separate client-side session-state hash cache - the button gate plus storage idempotency together were judged sufficient, since the two protect against different failure modes (accidental re-trigger vs. real duplicate data) and both are already in place.

### B. Selected-source retrieval
`pages/1_Ask.py` binds a `st.multiselect("Search in", ...)` to `st.session_state.selected_sources` and sends it as `sources` in the `POST /ask` body. `api.py` passes it to `rag_service.ask(question, sources=sources)`, which calls `answer_question(question, target_collection=uploaded_collection, sources=sources)`. `retrieve_context()` builds `where={"source": {"$in": sources}}` whenever `sources is not None`, so retrieval is restricted to exactly the ticked documents - verified end to end by the acceptance harness's scope case (`ACC-SCOPE1`).

### C. Uploader-removal behavior
Unticking a document in the Ask page's multiselect only changes `st.session_state.selected_sources` - it never calls any delete endpoint. Deletion is a separate, explicit, two-step action that exists only on the Documents page: a "Delete" button followed by "Confirm deletion", calling `DELETE /documents/{source}` -> `rag_service.delete_document()` -> `uploaded_collection.delete(where={"source": source})`. The Ask page additionally prunes `selected_sources` of any filename no longer present in `available_sources`, so a document deleted elsewhere (on the Documents page) doesn't linger as a stale, unselectable entry - but that pruning only ever reacts to a deletion that already happened; it never causes one.

### D. Collection selection
`retrieve_context()`/`answer_question()` default `target_collection` to `uploaded_collection` when not given - uploads are the application's primary, day-to-day collection now. Legacy callers that still need the original troubleshooting collection pass it explicitly: `run_interactive_session()` and `evaluate_rag.py` both call with `target_collection=collection`. `rag_service.ask()`/`ingest_upload()` also pass `target_collection=uploaded_collection` explicitly (redundant with the default, kept for readability at the call site). Both collections use the same embedding model (`nomic-embed-text`), required by ADR-001 Decision D - a collection default only changes WHICH documents are searched, never which model embeds the query.

### E. Empty selection
Handled at two layers, deliberately redundant:
- **Pipeline level:** `retrieve_context()` tests `sources is not None`, not plain truthiness, so `sources=[]` builds `where={"source": {"$in": []}}` (matches nothing) rather than being treated the same as `sources=None` (no restriction, searches everything). An empty `$in` list cannot silently become an unrestricted query.
- **UI level:** `pages/1_Ask.py`'s submit handler checks `if not selected_sources:` *before* calling the API at all, and short-circuits with an error-flagged assistant message ("No documents are selected...") - so the empty-selection case is normally caught before it ever reaches the network. The pipeline-level guard exists for any caller that reaches `retrieve_context()` directly (a different UI, a script, a future API client) without going through this specific check.

## Trade-offs accepted

### A
No protection against ingesting the same file twice in rapid double-clicks before the first request completes - a client-side in-flight guard (disable the button while a request is pending) isn't implemented. Low risk at current scale/usage, and storage idempotency still makes the second request return `"unchanged"`/`"replaced"` rather than corrupt data.

### B
Retrieval scope is per-request (`sources` sent fresh with every question), not a server-side "session scope" - if two browser tabs select different documents, each gets its own scoped answers correctly, but there is no shared, persistent "my selection" across page loads; a refresh resets to "everything available" (see Decision E's UI default).

### C
Because removal-from-selection never deletes data, a document a user thought they "removed" (by unticking it) is still fully indexed and still consumes storage and still appears again by default the next time the page loads. Deletion requires a second, more deliberate page and a confirmation step - annoying for someone who actually wants to delete, but it protects against an accidental tick/untick ever destroying indexed data.

### D
Two collections still need independent monitoring and reset (same trade-off ADR-001 already accepted). A caller that forgets to pass `target_collection=collection` for troubleshooting-document work will silently search `uploaded_collection` instead and get an empty or wrong-collection result - there is no runtime assertion catching a missing explicit collection for a legacy caller.

### E
The `$in: []` filter approach depends on Chroma treating an empty `$in` list as "match nothing" rather than erroring or matching everything - this was verified against the acceptance harness and the current Chroma version, but isn't guaranteed by any formal contract if the library's filter semantics change in a future upgrade.

## Revisit when

- **Concurrent uploads** become common enough that the lack of an in-flight/disabled-button guard (Decision A) causes real double-submissions, not just a theoretical race.
- **Cross-session or persistent retrieval scope** is wanted (Decision B) - for example, remembering a user's document selection across page reloads or devices, which would need real session/user identity, not just `st.session_state`.
- **Soft delete or an undo window** is wanted for Decision C, instead of the current immediate, confirmed-but-irreversible delete.
- **Per-tenant or per-department collections** are introduced (extends ADR-001 Decision D's revisit note) - Decision D's "one default collection" would need to become "one default collection per tenant."
- Chroma's empty-`$in` behavior changes in a future version (Decision E) - would need an explicit unit test pinned to that behavior, not just reliance on observed acceptance-test results.

---

# ADR-005: Retrieval mode (dense vs. BM25 vs. fusion)

**Date:** 2026-10-26 (opened and evaluated same day, Day 6 Block 3)
**Status:** Accepted - dense retrieval confirmed as the default, based on measured results

## Context

Retrieval today is pure dense (embedding-similarity) search via `nomic-embed-text` + Chroma. Dense retrieval is strong for paraphrased/semantic queries but can under-perform on exact-term lookups - identifiers, codes, acronyms, and form names (`SEC-POL-014`, `EXP-07`, "Form 16", "LOP", "MFA", "VPN") are exactly the kind of literal tokens a keyword method like BM25 is built for, and which an embedding model may blur together with semantically-similar-but-wrong text.

## Options evaluated

1. **Dense only (current default).**
2. **BM25 only** (`rank_bm25`'s `BM25Okapi`, built fresh per query from the same chunks dense search would see for the active filter).
3. **Reciprocal Rank Fusion (RRF).** `score = Σ 1/(60 + rank)` across the dense and BM25 rankings.
4. **Alpha-weighted fusion**, at α ∈ {0.3, 0.5, 0.7} (α = dense weight), both score families min-max normalized per-query before blending (dense distance negated first, since Chroma's `l2` space is lower-is-better and normalization assumes higher-is-better).

## Evaluation dataset and limitations

`data/retrieval_eval_cases.json`: **24 cases** (12 exact-term, 12 paraphrase), run against all **9** `data/test_corpus/` documents (an `it_security_policy.md`/`payroll_faq.txt`/`code_of_conduct.md`/`health_benefits.md`/`expense_codes.txt`/`onboarding_guide.md` expansion on top of the original 3). All 24 cases were valid (0 invalid - every `expected_source` matched an ingested document). Metric: Hit@3 and MRR, computed from real retrieval calls via `src/eval_retrieval.py`, executed 2026-10-26.

**Limitation, stated plainly:** 24 queries (12 per split) is a small evaluation set. One query flipping from a miss to a hit moves that split's Hit@3 by ~0.083 (one twelfth). Differences smaller than that are noise, not signal, at this sample size.

## Measured results (real execution, not estimated)

| Mode | Exact Hit@3 | Paraphrase Hit@3 | Overall Hit@3 | Exact MRR | Paraphrase MRR | Overall MRR |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 1.000 | 1.000 | 1.000 | 1.000 | 0.875 | 0.938 |
| BM25 | 1.000 | 0.750 | 0.875 | 0.958 | 0.528 | 0.743 |
| RRF | 1.000 | 0.917 | 0.958 | 1.000 | 0.875 | 0.938 |
| Alpha 0.3 | 1.000 | 0.833 | 0.917 | 1.000 | 0.653 | 0.826 |
| Alpha 0.5 | 1.000 | 1.000 | 1.000 | 1.000 | 0.861 | 0.931 |
| Alpha 0.7 | 1.000 | 1.000 | 1.000 | 1.000 | 0.958 | 0.979 |

Full per-query results: `logs/retrieval_eval_2026-10-26.json`.

## Exact-term vs. paraphrase analysis

- **Every mode hits 1.000 on exact-term Hit@3.** The exact-term questions in this dataset are still naturally-phrased sentences around an identifier (e.g. "What does SEC-POL-014 require regarding multi-factor authentication?"), not bare-code lookups - dense embedding already captures the surrounding context well enough that this split does not discriminate between modes at the Hit@3 level. This is a property of THIS dataset, not proof that dense retrieval would win on a harder, code-only query style.
- **Paraphrase Hit@3 is where modes actually separate.** BM25 alone drops to 0.750 (the expected weakness - no literal keyword overlap means little for BM25 to match on). Dense alone is already at 1.000. RRF (0.917) and Alpha 0.3 (0.833) sit between dense and BM25, as expected for fusion weighted toward/against the weaker method on this split. Alpha 0.5 and Alpha 0.7 reach 1.000, matching dense.
- **MRR tells a finer-grained story than Hit@3 where Hit@3 is saturated.** Since dense/Alpha-0.5/Alpha-0.7 all hit 1.000 Hit@3 on every split, MRR (which also rewards a rank-1 hit over a rank-3 hit) is the only metric with room to differentiate them. Alpha 0.7's overall MRR (0.979) is marginally higher than dense's (0.938) - a ~0.041 gap, within roughly one case's worth of noise at this sample size (see Limitations above).

## Best-performing configuration, and whether the advantage is meaningful

**Alpha 0.7 posts the best overall MRR (0.979) and ties dense on Hit@3 (1.000 across the board).** However:
- The MRR gap over dense (0.041 overall, 0.083 on the paraphrase split specifically) is within this evaluation's own stated noise floor (~0.083 per flipped case).
- Dense retrieval **already achieves a perfect 1.000 Hit@3** on every split - there is no Hit@3 headroom for any mode to improve on here, meaning this 24-case dataset may simply not be hard enough to cleanly separate the fusion modes from dense on the metric that matters most (whether the right document is in the top 3 at all).
- Per Rule 9 (don't pick a winner on overall Hit@3 alone if it costs exact-term or paraphrase performance) and Rule 5/Phase 7 (retain dense as default when evidence is inconclusive): **this result is directional, not conclusive.**

## Decision

**Dense retrieval remains the default**, unchanged. The evaluated alternatives did not produce a result clearly and robustly better than dense at this sample size - BM25 alone is measurably worse (expected, and not a candidate default on its own), and the fusion modes' apparent edge over dense is within this dataset's noise floor. Switching the default on a within-noise MRR difference, when dense already has zero Hit@3 room to lose, is not justified by this evidence.

**What is now available, not yet changed:** `retrieval_mode` is a real, working opt-in parameter (`answer_question(..., retrieval_mode="rrf"|"bm25"|"alpha", alpha=...)`, and a collapsed-by-default "Advanced: retrieval strategy" control on the Ask page) - available for direct comparison or future use without being the default.

## Trade-offs accepted

- BM25 index is rebuilt fresh on every query (not cached) - negligible cost at this corpus's size (dozens of chunks), would need revisiting at a much larger corpus.
- Per-query min-max normalization (alpha fusion) has no fixed, known range for either input - defensible but not a universal calibration; documented in `hybrid_retrieval.py`'s own docstring.
- Non-dense modes return a ranking score, not a true distance, in the same return-structure slot dense distances occupy - `rag_service.evidence_strength_label()` explicitly returns `"not_applicable"` rather than running L2-calibrated thresholds on a number they were never designed for.

## What additional evidence is needed before revisiting this default

1. A larger and/or harder evaluation set - specifically, exact-term queries that are BARE codes/identifiers with minimal surrounding natural language (to actually stress-test whether dense retrieval's current 1.000 exact-term Hit@3 holds up, or was an artifact of this dataset's phrasing).
2. Latency measurements for BM25/RRF/alpha modes at realistic corpus sizes (not measured in this task - Hit@3/MRR only).
3. A query log from real usage, once available, to know whether real users' questions skew toward the paraphrase style (where fusion modes showed their only real-looking edge) or the exact-term style (where every mode already ties).

## Revisit when

The additional evidence above exists, or the corpus grows large enough that BM25's per-query rebuild cost becomes measurable.

---

# ADR-006: Retrieval filters (department, document type, date)

**Date:** 2026-10-26 (prepared; not implemented)
**Status:** Proposed - not yet implemented

## Context

`ingest_document()` already accepts a `metadata` dict and stores `doc_type`/`department` (defaulting both to `"unknown"`) on every chunk (ADR-001's `ingest_document`, Step 1.5 of Day 1). Day 6 introduces `data/doc_metadata.json`, assigning real `department`/`doc_type` values to all 9 corpus documents - but that metadata is **not yet loaded into Chroma or used to filter retrieval**. This entry records the intended design so the Day 6 implementation session has a target, without claiming any of it works yet.

## Planned filters

- **Department filtering:** restrict retrieval to one or more of `HR` / `IT` / `Finance` / `Legal`, via a Chroma `where` clause on the `department` field (same `$in` pattern already used for `source` filtering - see ADR-002 Decision B/E).
- **Document-type filtering:** restrict to `policy` / `faq` / `guide`, same mechanism.
- **Uploaded-after date filtering:** restrict to chunks whose `uploaded_at` (already stored as an ISO-8601 string per ADR-001) is on or after a given date - needs a Chroma range operator (`$gte`) on a string-sortable ISO-8601 value, or a numeric timestamp field added alongside it if string comparison proves unreliable across Chroma versions.

## How metadata would enter ingestion

`ingest_upload()`/`ingest_document()` already accept a `metadata` dict parameter today; the gap is only that nothing currently passes real values into it from the UI or API for uploaded documents. The planned path: `data/doc_metadata.json` (or an equivalent UI input on the Documents page) supplies `department`/`doc_type` at upload time, passed straight through to the existing `metadata` parameter - no change to `ingest_document()`'s signature is anticipated.

## Unknown department/type handling

Chunks whose metadata was never set keep the existing `"unknown"` default (ADR-001). The open design question for Day 6: should a department/type filter **exclude** `"unknown"` chunks by default (safer - never surfaces unclassified content under a specific department's filter), or should `"unknown"` be **included in every filter** (more permissive - nothing becomes invisible just because it wasn't classified)? Not decided here.

## Decision

**Not yet made; not yet implemented.** This entry exists purely to prepare the ground for the Day 6 implementation session.

## Revisit when

The Day 6 metadata-filtering implementation actually lands and can be tested against the acceptance/evaluation suites.

---

# ADR-007: Cross-encoder reranking

**Date:** 2026-10-27 (opened and evaluated same day, Day 7 Block 2)
**Status:** Accepted - reranking implemented but **rejected as a default**, based on measured results; kept available as an explicit opt-in

## Context

Retrieval today (ADR-005) is dense by default, with BM25/RRF/alpha fusion available as opt-in modes. All of these are **bi-encoder-style, single-stage** retrieval: the question and every candidate are scored independently (or via a keyword/fusion score), never read together. A **cross-encoder** reads the question and ONE candidate together in a single forward pass, which is substantially more accurate per-pair, but costs one model call per candidate - affordable only as a **second stage** reranking a small candidate list a cheap first-stage retriever already narrowed down, never as a replacement for first-stage retrieval over the whole corpus.

## Options evaluated

1. **No reranking (status quo).**
2. **Cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`), 10 candidates** - retrieve 10 via the existing dense default, rerank, keep top 3.
3. **Cross-encoder reranking, 20 candidates** - same, with a larger candidate pool.

## Success criterion (declared before interpreting results, Phase 2)

- Overall Hit@3 improves by **≥ 5 percentage points**.
- Steady-state **p95 latency increases by < 300 ms**.
- The existing acceptance suite continues to pass.

Declared as a decision rule, not a guaranteed outcome - the measured results below are reported honestly even where reranking fails the criterion.

## Evaluation dataset and limitations

Same 24-case dataset as ADR-005 (`data/retrieval_eval_cases.json`, 12 exact-term + 12 paraphrase, all 9 `data/test_corpus/` documents). Retrieval-only evaluation (no generation), timed via `time.perf_counter()` around each `retrieve()` call - covers question embedding + base dense retrieval + (when enabled) cross-encoder inference. The first reranking call per configuration is measured and reported separately as **cold start** (forcing a fresh model load per configuration, since the model is a process-wide singleton and would otherwise show a falsely-fast second measurement); the remaining 24 calls form the **steady-state** p50/p95. **Limitation, stated plainly:** 24 steady-state samples is a small base for a p95 estimate - treat it as indicative, not a tight statistical bound. Hardware: CPU-only inference (no GPU) on the author's local machine - these latency numbers are hardware-specific and would be materially different on different hardware.

## Measured results (real execution, 2026-10-27)

| Configuration | Hit@3 exact | Hit@3 paraphrase | Overall Hit@3 | MRR | p50 (ms) | p95 (ms) | Cold start (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (no rerank) | 1.000 | 1.000 | 1.000 | 0.938 | 15.0 | 24.0 | n/a |
| Rerank, 10 candidates | 1.000 | 1.000 | 1.000 | 0.958 | 109.3 | 1137.3 | 21,930 |
| Rerank, 20 candidates | 1.000 | 1.000 | 1.000 | 0.958 | 558.5 | 3872.1 | 20,326 |

Full per-query results: `logs/reranking_eval_2026-10-27.json`.

## Success criterion evaluation

| Configuration | Hit@3 change | Meets ≥5pp? | p95 change | Meets <300ms? | Overall |
|---|---:|---|---:|---|---|
| Rerank, 10 candidates | +0.0 pp | **No** | +1113.3 ms | **No** | **CRITERION NOT MET** |
| Rerank, 20 candidates | +0.0 pp | **No** | +3848.1 ms | **No** | **CRITERION NOT MET** |

Both configurations miss **both halves** of the criterion, not just one - this is not a marginal or ambiguous result.

## Exact-term vs. paraphrase analysis

No split-level difference to report: baseline already sits at the Hit@3 ceiling (1.000) on **both** splits, so reranking has no room to improve Hit@3 on either - the only movement is in MRR (0.938 → 0.958, a 0.020 gain, driven by reranking occasionally promoting an already-retrieved relevant chunk to a higher rank within the top 3). This mirrors ADR-005's own finding: this 24-case dataset's exact-term questions are natural-language sentences around an identifier, not bare codes, so dense retrieval alone already handles them well - there was no accuracy gap here for reranking to close.

## Cold start vs. steady state

Cold start (~20-22 seconds) is overwhelmingly the dominant cost of enabling reranking at all in a given process - it dwarfs the per-query steady-state cost by two orders of magnitude. This is the in-process cost of instantiating the PyTorch cross-encoder model (the model weights were already cached locally from earlier manual testing in this session - this is not a network download cost, it is genuine model-loading/initialization time on CPU). A production deployment would pay this cost once per process start (or per worker, under multiple workers), not per request - still a meaningful operational cost (e.g., for a cold Lambda/serverless invocation, or an autoscaled replica starting up), separate from and in addition to the per-request steady-state cost measured above.

## Decision

**Reject enabling reranking by default for the current implementation.** The measured evidence is not ambiguous: reranking produced **zero Hit@3 improvement** (baseline was already at a 1.000 ceiling on this dataset) while adding **roughly 1.1 to 3.9 seconds of p95 latency** per query (CPU inference, 10 and 20 candidates respectively) - both far outside the declared 300ms budget. The only measured benefit is a small MRR gain (+0.020), achieved at a latency cost roughly 45-160x the declared tolerance. This is not a case of "inconclusive, so keep the default" - the evidence actively argues against enabling it here.

**Reranking remains available as an explicit, disabled-by-default opt-in** (`retrieve(..., rerank=True, candidates=10|20)`, threaded through `retrieve_context()`/`answer_question()`) - the implementation itself is sound and tested (Phase 3/5's 41 passing tests across `check_reranker.py` and `check_hybrid_retrieval.py`), kept for future re-evaluation rather than removed, since the rejection is about THIS corpus/hardware/dataset's measured trade-off, not a claim that cross-encoder reranking is never useful.

## Trade-offs accepted

- The implementation adds a dependency (`sentence-transformers`, which pulls in PyTorch) that is now installed regardless of whether reranking is ever enabled - acceptable since it's already a common ML dependency and lazy model loading means it costs nothing at runtime unless `rerank=True` is actually passed.
- Model-loading cost was measured on CPU only; GPU inference would very likely close most or all of the latency gap, but GPU inference was not available to test in this environment - recorded as missing evidence below, not assumed.
- The evaluation set's Hit@3 ceiling effect (every baseline-capable mode already at 1.000) means this specific experiment cannot distinguish "reranking doesn't help" from "this dataset is too easy to show whether reranking helps" - both produce the same measured Hit@3 result.

## What additional evidence would change this decision

1. **A harder evaluation set** where baseline dense/hybrid retrieval does NOT already achieve ceiling Hit@3 - this is the single most important missing piece. The current 24-case set cannot prove reranking is useless; it can only show it isn't needed on these 24 specific questions.
2. **GPU-accelerated inference latency numbers** - CPU cold-start (~20s) and per-query cost here may not reflect a production deployment with GPU access.
3. **A production query-volume estimate** - if cold start is paid once per long-lived worker process (not per request), the amortized cost looks very different than this experiment's per-run measurement suggests.

## Revisit when

A harder/larger evaluation set exists that shows baseline retrieval failing to hit the correct document in the top 3 for a meaningful fraction of queries, AND/OR GPU inference latency has been measured.

# ADR-008: Automatic Document Classification

**Status:** Accepted

## Context

Uploaded documents previously relied on manually supplied metadata or filename-based defaults from `data/doc_metadata.json`.

This approach was insufficient for automatically classifying newly uploaded documents.

The application needs to identify:
- Department: HR, IT, Finance, Legal, unknown
- Document type: policy, faq, guide, unknown

The classification process should not prevent document ingestion when the LLM is unavailable or produces invalid output.

## Decision

Use the existing local Ollama infrastructure and `llama3.2:3b` to classify uploaded documents.

### 1. Structured output

Use Pydantic with Literal types to constrain department and document-type values.

Use Ollama's `/api/chat` endpoint with JSON schema through the `format` parameter.

### 2. Classification input

Pass approximately the first 2,000 characters of extracted document text.

### 3. Prompt design

Use few-shot examples representing different departments and document types.

### 4. Metadata precedence

Apply the following precedence:

1. Explicit user-provided metadata.
2. Classifier-generated metadata.
3. unknown.

User-provided values always take precedence over model predictions.

### 5. Failure handling

If classification fails:
- Log the error.
- Assign unknown to fields requiring classification.
- Continue document ingestion.

Classification failure must not independently block an upload.

### 6. Evaluation

Use `data/doc_metadata.json` exclusively as evaluation ground truth.

Evaluate department accuracy, document-type accuracy and exact-match accuracy across the nine-document corpus.

## Evaluation Results

| Metric | Baseline | Few-shot prompt |
|---|---:|---:|
| Department accuracy | 6/9 (66.67%) | 9/9 (100%) |
| Document-type accuracy | 8/9 (88.89%) | 8/9 (88.89%) |
| Exact-match accuracy | 6/9 (66.67%) | 8/9 (88.89%) |

The remaining classification error in the improved evaluation was `expense_codes.txt`, where the department was correct but the document type was predicted as policy instead of guide.

These results represent performance on the current nine-document evaluation corpus, not a production accuracy guarantee.

## Consequences

### Positive
- New uploads can receive automatic metadata.
- Explicit user selections remain authoritative.
- Structured output reduces invalid classification labels.
- Classification failures do not independently block ingestion.
- Existing Ollama client, model configuration and retry infrastructure are reused.
- Metadata filtering can use automatically generated classifications.

### Trade-offs
- Classification adds LLM latency to uploads with missing metadata.
- Model predictions can still be incorrect.
- A small evaluation corpus cannot establish generalisation.
- Human review may still be necessary for uncertain classifications.

## Future Improvements
- Evaluate on a larger, unseen document corpus.
- Introduce confidence-based human review if reliable confidence signals become available.
- Monitor classification accuracy over time.
- Consider prompt improvements based on actual misclassifications.