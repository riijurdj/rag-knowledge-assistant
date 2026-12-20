# LLD Diagrams: Retrieval + Ask Flow

Day 13 (LLD Session 15 - UML) applied to this project's actual code, not a
hypothetical design. Every class, method, field, and relationship below was
read directly from `src/retrievers.py`, `src/hybrid_retrieval.py`,
`src/rag_pipeline_e2e.py`, `src/rag_service.py`, `src/api.py`, and
`pages/1_Ask.py` - nothing here is invented. Where the real code differs
from a "textbook" expected architecture, that difference is called out
explicitly instead of papered over.

---

## 1. Class Diagram

### 1.1 What's real vs. what's a diagram convenience

Two things worth stating up front, because a literal reading of the roadmap
would suggest classes that don't exist:

- **There is no `RagService` class.** `src/rag_service.py` is a module of
  free functions (`ask()`, `ingest_upload()`, `list_documents()`,
  `list_documents_detailed()`, `delete_document()`) plus two dataclasses
  (`AskResult`, `IngestResult`) and two small classification helpers
  (`evidence_strength()`, `evidence_strength_label()`). Below, `rag_service`
  is drawn as a `<<module>>` box (a UML convenience for grouping free
  functions), not a class - this *is* the real equivalent the task asked me
  to locate if "RagService" didn't exist under that name.
- **`IngestResult` exists twice, as two separate classes.**
  `rag_pipeline_e2e.ingest_document()` returns its own `@dataclass
  IngestResult` (source, doc_hash, status, chunk_count, duplicate_of,
  metadata_updated). `rag_service.ingest_upload()` then builds its *own*,
  separately-defined `IngestResult` dataclass with the identical field
  names, copying values field-by-field from the pipeline's result - it does
  **not** import or reuse the pipeline's class. This is a real, if minor,
  duplication in the codebase, not a diagramming simplification. They are
  shown below as `PipelineIngestResult` and `IngestResult` (Mermaid needs
  distinct identifiers); the rename is cosmetic, the duplication is real.

```mermaid
classDiagram
    direction LR

    class Retriever {
        <<Protocol>>
        +search(question, where, n_results) list~dict~
    }

    class DenseRetriever {
        -target_collection
        +search(question, where, n_results) list~dict~
    }

    class BM25Retriever {
        -target_collection
        +search(question, where, n_results) list~dict~
    }

    class FusionRetriever {
        -dense : Retriever
        -bm25 : Retriever
        -fusion_mode : str
        -alpha : float
        +search(question, where, n_results) list~dict~
    }

    Retriever <|.. DenseRetriever : realises
    Retriever <|.. BM25Retriever : realises
    Retriever <|.. FusionRetriever : realises
    FusionRetriever o-- Retriever : dense, bm25 (injected)

    class hybrid_retrieval {
        <<module>>
        +retrieve(question, target_collection, mode, ...) list~dict~
        +dense_search(question, target_collection, where, n_results) list~dict~
        +bm25_search(question, target_collection, where, n_results) list~dict~
        +rrf_fuse(dense_results, bm25_results, n_results) list~dict~
        +alpha_fuse(dense_results, bm25_results, alpha, n_results) list~dict~
    }

    hybrid_retrieval ..> DenseRetriever : constructs (lazy import)
    hybrid_retrieval ..> BM25Retriever : constructs (lazy import)
    hybrid_retrieval ..> FusionRetriever : constructs (lazy import)
    DenseRetriever ..> hybrid_retrieval : calls dense_search()
    BM25Retriever ..> hybrid_retrieval : calls bm25_search()
    FusionRetriever ..> hybrid_retrieval : calls rrf_fuse()/alpha_fuse()

    class rag_pipeline_e2e {
        <<module>>
        +retrieve_context(question, target_collection, ...) tuple
        +answer_question(question, target_collection, ...) tuple
        +generate_answer(question, context) str
        +embed_texts(texts) list
        +ingest_document(text, filename, metadata, target_collection) PipelineIngestResult
    }

    rag_pipeline_e2e ..> DenseRetriever : constructs (default dense path, lazy import)
    rag_pipeline_e2e ..> hybrid_retrieval : delegates (non-dense modes / rerank=True)

    class PipelineIngestResult {
        <<dataclass>>
        +source : str
        +doc_hash : str
        +status : str
        +chunk_count : int
        +duplicate_of : str
        +metadata_updated : bool
    }
    rag_pipeline_e2e ..> PipelineIngestResult : returns

    class PipelineError {
        <<Exception>>
    }
    class EmptyDocumentError {
        <<Exception>>
    }
    class NoDocumentsError {
        <<Exception>>
    }
    PipelineError <|-- EmptyDocumentError
    PipelineError <|-- NoDocumentsError
    rag_pipeline_e2e ..> PipelineError : raises
    rag_pipeline_e2e ..> EmptyDocumentError : raises
    rag_pipeline_e2e ..> NoDocumentsError : raises

    class rag_service {
        <<module>>
        +ask(question, sources, department, ...) AskResult
        +ingest_upload(filename, file_bytes, department, doc_type) IngestResult
        +list_documents() list~str~
        +delete_document(source) bool
    }

    rag_service ..> rag_pipeline_e2e : calls answer_question(), ingest_document()
    rag_service ..> PipelineIngestResult : reads fields from

    class AskResult {
        <<dataclass>>
        +answer : str
        +refused : bool
        +evidence_strength : str
        +sources : list~SourceItem~
    }

    class SourceItem {
        <<dataclass>>
        +source : str
        +chunk_index : int
        +snippet : str
        +distance : float
    }

    AskResult *-- SourceItem : built and owned by ask()

    class IngestResult {
        <<dataclass>>
        +source : str
        +doc_hash : str
        +status : str
        +chunk_count : int
        +duplicate_of : str
        +metadata_updated : bool
    }

    rag_service ..> AskResult : returns
    rag_service ..> IngestResult : returns

    class api {
        <<module>>
        +ask(request AskRequest) AskResponse
        +upload_document(file, department, doc_type) DocumentOut
    }

    api ..> rag_service : calls ask(), ingest_upload()
    api ..> AskResult : reads fields from

    class AskRequest {
        <<pydantic BaseModel>>
        +question : str
        +sources : list~str~
        +department : str
        +doc_types : list~str~
        +uploaded_after_ts : float
        +retrieval_mode : str
        +alpha : float
    }

    class AskResponse {
        <<pydantic BaseModel>>
        +answer : str
        +refused : bool
        +evidence_strength : str
        +sources : list~SourceOut~
    }

    class SourceOut {
        <<pydantic BaseModel>>
        +source : str
        +chunk_index : int
        +snippet : str
        +distance : float
        +similarity : float
    }

    AskResponse *-- SourceOut : built and owned by ask()
    api ..> AskRequest : consumes
    api ..> PipelineError : registers exception_handler
    api ..> EmptyDocumentError : registers exception_handler
    api ..> NoDocumentsError : registers exception_handler
```

### 1.2 Reading this diagram

- **`Retriever` is realised, not inherited.** `DenseRetriever`,
  `BM25Retriever`, and `FusionRetriever` have no `class X(Retriever):` in the
  code - `Retriever` is a `typing.Protocol`, satisfied structurally. The
  dashed `<|..` (realisation) line is the correct notation here, never a
  solid `<|--` inheritance line, because there genuinely is no declared
  is-a relationship in the source.
- **`FusionRetriever` aggregates `Retriever`, it does not compose it.**
  `FusionRetriever.__init__(self, dense, bm25, ...)` receives already-built
  retriever objects through constructor injection; it never constructs them
  itself. Composition (`*--`) would imply `FusionRetriever` owns its
  collaborators' entire lifecycle (creates and destroys them); here the
  caller (`hybrid_retrieval.retrieve()`, or a test) decides what gets
  injected - including a `FakeRetriever` the production code has never heard
  of - so aggregation (`o--`) is the accurate relationship.
- **`AskResult *-- SourceItem` and `AskResponse *-- SourceOut` are genuine
  composition**, not aggregation: `rag_service.ask()` and `api.ask()` each
  build their `SourceItem`/`SourceOut` list inline, from scratch, every
  call. Those items have no identity or existence outside that one
  `AskResult`/`AskResponse` - the textbook case for a filled-diamond
  composition.
- **Module boxes (`<<module>>`) are a diagramming device**, used because
  `hybrid_retrieval.py`, `rag_pipeline_e2e.py`, `rag_service.py`, and
  `api.py` are procedural modules of free functions, not classes. Their
  "methods" in the diagram are actually that module's top-level functions.
- **Two unrelated `IngestResult` classes exist.** The dependency arrow from
  `rag_service` to `PipelineIngestResult` represents `ingest_upload()`
  reading `result.source`, `result.doc_hash`, etc. off the pipeline's
  object to build its *own*, separate `IngestResult` - there is no shared
  type, no inheritance, and no import of one `IngestResult` by the other.

---

## 2. Sequence Diagram - `POST /ask`

```mermaid
sequenceDiagram
    actor User
    participant UI as pages/1_Ask.py
    participant API as api.ask()
    participant Svc as rag_service.ask()
    participant AQ as answer_question()
    participant RC as retrieve_context()
    participant DR as DenseRetriever.search()
    participant HR as hybrid_retrieval.dense_search()
    participant Ollama
    participant Chroma
    participant GA as generate_answer()

    User->>UI: types a question, clicks Ask
    UI->>API: POST /ask (AskRequest JSON)
    API->>Svc: rag_service.ask(question, sources, department, doc_types, uploaded_after_ts, retrieval_mode, alpha)
    Svc->>AQ: answer_question(question, target_collection=uploaded_collection, retrieval_mode, alpha, sources, department, doc_types, uploaded_after_ts)
    AQ->>RC: retrieve_context(question, target_collection, sources, department, doc_types, uploaded_after_ts, retrieval_mode, alpha)

    alt retrieval_mode == "dense" and rerank == False (the default path taken by /ask)
        RC->>DR: DenseRetriever(target).search(question, where, n_results=3)
        DR->>HR: dense_search(question, target_collection, where, n_results)
        HR->>Ollama: POST /api/embed (embed the question)
        Ollama-->>HR: question embedding
        HR->>Chroma: target_collection.query(query_embeddings, n_results, where)
        Chroma-->>HR: ids, documents, metadatas, distances
        HR-->>DR: list[dict] (id, source, chunk_index, text, metadata, rank, distance)
        DR-->>RC: same list[dict]
    else Ollama is unreachable (embedding call exhausts retries)
        HR->>Ollama: POST /api/embed
        Ollama--xHR: connection/5xx error (repeated, MAX_RETRIES=3)
        HR--xRC: raises PipelineError
        RC--xAQ: propagates PipelineError
        AQ--xSvc: propagates PipelineError
        Svc--xAPI: propagates PipelineError
        API--xUI: FastAPI's PipelineError exception_handler returns HTTP 503 {"error": {"type": "PipelineError", "message": "..."}}
        UI-->>User: "The API request failed" / connection error message
    end

    RC-->>AQ: context string, retrieved_ids, retrieved_texts, retrieved_metadatas, retrieved_distances
    AQ->>GA: generate_answer(question, context)
    GA->>Ollama: POST /api/chat (stream=True, system+user messages)
    Ollama-->>GA: streamed NDJSON chunks
    GA-->>AQ: answer (str)
    AQ-->>Svc: answer, retrieved_ids, retrieved_texts, retrieved_metadatas, retrieved_distances

    Svc->>Svc: build SourceItem list (source, chunk_index, snippet, distance)
    Svc->>Svc: looks_like_refusal(answer) -> refused: bool
    Svc->>Svc: evidence_strength_label(retrieval_mode, distances) -> "high"/"medium"/"low"
    Svc-->>API: AskResult(answer, sources, refused, evidence_strength)

    API->>API: build SourceOut list (+ similarity = 1 - distance/2, dense mode only)
    API-->>UI: AskResponse(answer, refused, evidence_strength, sources) as JSON
    UI-->>User: renders answer, evidence-strength badge, sources/evidence
```

### 2.1 Discrepancies vs. the expected roadmap flow

The task described the flow as `answer_question → retriever → Chroma →
generate_answer`. Two real details don't match that simplified shape, and
are represented above instead of smoothed over:

1. **`answer_question()` never talks to a retriever directly.** It calls
   `retrieve_context()`, which is the function that decides *which*
   retriever to use and builds the final context string. The actual chain
   is `answer_question → retrieve_context → DenseRetriever.search() →
   hybrid_retrieval.dense_search() → Chroma`, one layer deeper than the
   roadmap's phrasing suggested.
2. **Reranking is not reachable from `POST /ask` at all.** `rag_service.ask()`
   has no `rerank` parameter, and `AskRequest` has no `rerank` field - so
   there is no code path from the UI or the API that can ever set
   `rerank=True`. Reranking exists and is tested (`src/reranker.py`,
   `check_reranker.py`), and is reachable through `hybrid_retrieval.retrieve()`
   or `retrieve_context()` called directly (e.g. from `eval_retrieval.py`),
   but it is architecturally unreachable from the request path this
   sequence diagram documents. The `alt` branch above reflects the
   dense-only, non-reranked path that `/ask` actually executes by default,
   per ADR-005 and ADR-007.

---

## Ingestion Job State Diagram

Not built yet. The ingestion-job state machine does not exist in the
codebase as of Day 13 - document ingestion today (`ingest_document()` /
`rag_service.ingest_upload()`) is a single synchronous call that returns a
`status` string (`"ingested"` / `"unchanged"` / `"replaced"` /
`"duplicate"`), not a tracked job with its own lifecycle or state
transitions. This section is a placeholder only: the actual state diagram
will be added on Day 14, once the ingestion-job state machine itself is
designed and implemented. No job states are guessed or invented here ahead
of that work.

---

## 3. Verification Notes

**Mermaid syntax:** both diagrams use fenced ` ```mermaid ` blocks with
standard `classDiagram` / `sequenceDiagram` syntax (`<|..` realisation,
`<|--` inheritance, `o--` aggregation, `*--` composition, `..>` dependency
for the class diagram; `participant`, `actor`, `alt`/`else`/`end`, `->>`,
`-->>`, `--x` for the sequence diagram's failure branch) - no custom or
invalid syntax introduced.

**Every class/method/field was checked against the repository** while
writing this file: `src/retrievers.py` (Retriever, DenseRetriever,
BM25Retriever, FusionRetriever), `src/hybrid_retrieval.py` (retrieve,
dense_search, bm25_search, rrf_fuse, alpha_fuse), `src/rag_pipeline_e2e.py`
(retrieve_context, answer_question, generate_answer, embed_texts,
ingest_document, PipelineError, EmptyDocumentError, NoDocumentsError,
IngestResult), `src/rag_service.py` (ask, ingest_upload, list_documents,
delete_document, AskResult, SourceItem, IngestResult,
evidence_strength_label), `src/api.py` (the `/ask` and `/documents`
endpoints, AskRequest, AskResponse, SourceOut, DocumentOut, the four
registered exception handlers), and `pages/1_Ask.py` (the httpx client,
`ask_question()`, `render_sources()`, `render_evidence_strength()`).

**Missing or renamed components, stated plainly:**
- `RagService` (class) does not exist - see section 1.1. The real
  equivalent is the `rag_service` module's free functions.
- `IngestResult` exists as two separate classes in two modules, not one
  shared class - see section 1.1.
- `rerank`/reranking has no path from `/ask` - see section 2.1.
- `NoDocumentsError` was added to the diagram even though it wasn't in the
  requested class list, because it's a direct sibling of
  `EmptyDocumentError` (both subclass `PipelineError`, both have a
  registered FastAPI exception handler) and omitting it would have made the
  exception hierarchy look incomplete rather than accurate.
