# Project Bible: Business Knowledge Assistant (RAG)

**Project:** Business Knowledge Assistant (RAG over company documents) in `fde-phase1-rag/`
**Covers:** everything built so far, from Phase 1 through Phase 2 Day 2 (as of Oct 20, 2026)
**How to read it:** three zoom levels plus a defence guide.
- **Part A:** the whole system, at architecture level.
- **Part B:** the concepts and *why* it's built this way.
- **Part C:** *how* each important function works, line by line.
- **Part D:** trace exercises.
- **Part E:** known gaps.
- **Part F:** a one-page recall sheet for interviews.
- **Part G:** every design decision, with alternatives, advantages, trade-offs and how to defend it.
- **Part H:** the order things run in each code file: which function is called first, what it does, and what's called next.

> **Study tip:** don't read Part C straight through. Pick one function, read its walkthrough, then close this file and rebuild the function from memory in a scratch file (the Trace + Rebuild method). Compare, and note what you missed.

---

## Contents

- [0. The whole project on one page](#0-the-whole-project-on-one-page)
- [Part A: Architecture](#part-a-architecture)
- [Part B: Concepts and decisions](#part-b-concepts-and-decisions)
- [Part C: Code walkthroughs](#part-c-code-walkthroughs)
- [Part D: Trace exercises](#part-d-trace-exercises)
- [Part E: Known gaps and what's next](#part-e-known-gaps-and-whats-next)
- [Part F: Interview recall sheet](#part-f-interview-recall-sheet)
- [Part G: Every decision, defended](#part-g-every-decision-defended)
- [Part H: Code flow, file by file](#part-h-code-flow-file-by-file)

---

## 0. The whole project on one page

### 0.1 Mind map of everything we've used

```mermaid
%%{init: {"theme": "base", "themeVariables": {"cScale0": "#1f4e79", "cScale1": "#9a3412", "cScale2": "#166534", "cScale3": "#6b21a8", "cScale4": "#0f766e", "cScale5": "#9d174d", "cScale6": "#374151", "cScale7": "#1e40af", "cScale8": "#854d0e", "cScale9": "#3f6212", "cScale10": "#7c2d12", "cScale11": "#334155", "cScaleLabel0": "#ffffff", "cScaleLabel1": "#ffffff", "cScaleLabel2": "#ffffff", "cScaleLabel3": "#ffffff", "cScaleLabel4": "#ffffff", "cScaleLabel5": "#ffffff", "cScaleLabel6": "#ffffff", "cScaleLabel7": "#ffffff", "cScaleLabel8": "#ffffff", "cScaleLabel9": "#ffffff", "cScaleLabel10": "#ffffff", "cScaleLabel11": "#ffffff"}}}%%
mindmap
  root((Business Knowledge Assistant))
    Ingestion pipeline
      Extract text from TXT MD PDF
      Chunk with recursive splitter
      Content hash and chunk IDs
      Embed with nomic-embed-text
      Store in Chroma with metadata
      Idempotency rules ADR-001
    Query pipeline
      Embed the question
      Vector search top 3
      Build context with chunk IDs
      Grounded system prompt
      Stream answer from llama3.2
      Refuse when context is insufficient
    Storage
      Chroma PersistentClient
      HNSW vector index
      Two collections
      Metadata filters
    Reliability
      Fail fast at startup
      Retries with backoff and jitter
      Error classification
      PipelineError for users
      App log and error log
    Interfaces
      CLI loop
      Streamlit chat UI
      Session state and reruns
      Evidence expander
    Quality
      Evaluation script
      Idempotency checks
      Acceptance harness
      Context budget module
    Foundations from Phase 1
      Embeddings and vectors
      Cosine similarity
      Brute force vs indexed search
      Temperature and determinism
```

### 0.2 How the files evolved

Each Phase 1 script was a learning step, and the final pipeline combines all of them.

```mermaid
flowchart LR
    A["llm_client.py<br/>embeddings + cosine<br/>(Gemini)"] --> B["basic_rag_pipeline.py<br/>brute-force top-k + grounded prompt<br/>(Gemini)"]
    B --> C["chroma_retrieval.py<br/>vector DB + metadata filters<br/>(Gemini)"]
    C --> D["document_chunking.py<br/>real file → chunks → Chroma<br/>(Gemini)"]
    D --> E["verify_chroma.py<br/>check persisted data + upsert"]
    D --> F["rag_pipeline_e2e.py<br/>full pipeline, retries, logging,<br/>streaming (now local Ollama)"]
    F --> G["context_budget.py<br/>fit chunks into a size budget"]
    F --> H["evaluate_rag.py<br/>evidence + refusal checks"]
    F --> I["app.py<br/>Streamlit UI"]
    F --> J["Day 1: idempotent ingestion<br/>ADR-001"]
    J --> K["check_ingestion_idempotency.py"]
    J --> L["Day 2: run_acceptance.py<br/>+ HR test corpus"]
```

### 0.3 File map

| File | Role | Status |
|---|---|---|
| `src/llm_client.py` | Phase 1 lesson: what embeddings are, cosine similarity by hand (Gemini) | Learning script |
| `src/basic_rag_pipeline.py` | Phase 1 lesson: the smallest complete RAG loop (Gemini, brute-force search) | Learning script |
| `src/chroma_retrieval.py` | Phase 1 lesson: a vector database and `where` metadata filters | Learning script |
| `src/document_chunking.py` | Phase 1 lesson: chunking a real file and storing chunks in Chroma | Learning script |
| `src/verify_chroma.py` | Phase 1 lesson: reading back persisted data, upsert idempotency | Learning script |
| `src/rag_pipeline_e2e.py` | **The production pipeline**: ingestion + retrieval + generation, fully local | Core |
| `src/context_budget.py` | Selects as many chunks as fit a character budget (not wired in yet) | Utility |
| `src/evaluate_rag.py` | Diagnostic evaluation: was the right evidence retrieved, was a refusal given | Quality |
| `src/check_ingestion_idempotency.py` | Day 1: the 5 ingestion behaviours tested against a throwaway collection | Quality |
| `src/run_acceptance.py` | Day 2: end-to-end acceptance on the HR corpus (needs Day 2 code to run) | Quality |
| `app.py` | Streamlit chat UI over the pipeline | Interface |
| `docs/adr.md` | Architecture decision records (ADR-001 so far) | Docs |
| `data/api_troubleshooting.txt` | The original knowledge-base document | Data |
| `data/test_corpus/` | 3 HR policy files for acceptance testing | Data |
| `data/*.json` | Evaluation and acceptance cases | Data |
| `src/chroma_data/` | Chroma's on-disk database (SQLite + index folders) | Generated |
| `logs/` | App log, error log, evaluation and acceptance results | Generated |

---

# Part A: Architecture

## A1. The two pipelines

Every RAG system has two separate flows. **Ingestion** runs when a document arrives; **querying** runs on every question. They meet only in the vector store.

```mermaid
flowchart TB
    subgraph ING["INGESTION (once per document version)"]
        direction LR
        I1["Document<br/>TXT / MD / PDF"] --> I2["Extract text"]
        I2 --> I3["Validate +<br/>compute doc_hash"]
        I3 --> I4{"Duplicate?<br/>Unchanged?"}
        I4 -- "yes" --> I9["Return status,<br/>no embedding"]
        I4 -- "no" --> I5["Split into<br/>500-char chunks"]
        I5 --> I6["Embed chunks<br/>(nomic-embed-text)"]
        I6 --> I7["Delete old version<br/>(if any)"]
        I7 --> I8["Upsert chunks +<br/>metadata"]
    end

    subgraph STORE["VECTOR STORE (Chroma, on disk)"]
        S1[("api_troubleshooting_chunks_local")]
        S2[("uploaded_documents_local")]
    end

    subgraph QRY["QUERY (every question)"]
        direction LR
        Q1["Question"] --> Q2["Embed question<br/>(same model!)"]
        Q2 --> Q3["Nearest-neighbour<br/>search, top 3"]
        Q3 --> Q4["Build context<br/>[Chunk ID] + text"]
        Q4 --> Q5["Grounded prompt<br/>+ llama3.2:3b"]
        Q5 --> Q6["Streamed answer<br/>+ evidence"]
    end

    I8 --> STORE
    STORE --> Q3
```

**The one rule that links them:** the question must be embedded with **the same model** that embedded the chunks. Vectors from different models live in different "coordinate systems", so comparing them gives meaningless numbers. That's why switching from Gemini to Ollama required a **new collection** (`api_troubleshooting_chunks_local`).

## A2. Component diagram

```mermaid
flowchart LR
    subgraph CALLERS["Entry points"]
        CLI["CLI<br/>run_interactive_session()"]
        UI["Streamlit<br/>app.py"]
        EV["evaluate_rag.py"]
        CHK["check_ingestion_<br/>idempotency.py"]
        ACC["run_acceptance.py"]
    end

    subgraph CORE["src/rag_pipeline_e2e.py"]
        ING["ingest_document()<br/>ingest_default_document()"]
        RET["retrieve_context()"]
        GEN["generate_answer()"]
        ORC["answer_question()"]
        EMB["embed_texts()"]
        RTY["call_with_retries()"]
    end

    subgraph EXT["External services (local)"]
        OLL["Ollama :11434<br/>/api/embed · /api/chat"]
        CHR[("Chroma<br/>src/chroma_data/")]
    end

    LOGS[["logs/<br/>app log · error log"]]

    CLI --> ING & ORC
    UI --> ING & ORC
    EV --> ING & ORC
    CHK --> ING
    ACC --> ING & ORC
    ORC --> RET --> EMB
    ORC --> GEN
    ING --> EMB
    EMB --> RTY --> OLL
    GEN --> RTY
    ING --> CHR
    RET --> CHR
    CORE -.-> LOGS
```

**Key point:** every entry point (CLI, UI, evaluation, tests) calls **the same core functions**. Nothing reimplements retrieval or generation. That's why a test of the core is a test of the product.

## A3. Where the data lives

| What | Where | Notes |
|---|---|---|
| Vectors, chunk text, metadata | `src/chroma_data/chroma.sqlite3` + one folder per index segment (the UUID-named folders) | `PersistentClient` = survives restarts |
| Collections today | `api_troubleshooting_chunks_local` (19 chunks), `uploaded_documents_local` (0, until Day 2 is wired), plus two old Gemini-era collections: `technical_documents` (10) and `api_troubleshooting_chunks` (19) | The Gemini ones are 3072-dimensional and can't be mixed with the 768-dimensional local ones |
| Step-by-step run narrative | `logs/rag_pipeline_e2e_app.log` | "What happened, in order" |
| Failures with stack traces | `logs/rag_pipeline_e2e_errors.log` | "Why it failed, exactly where" |
| Evaluation results | `logs/rag_evaluation_results.json`, `logs/acceptance_<date>.json` | JSON, rewritten after every case |

## A4. What happens at startup (import-time side effects)

`rag_pipeline_e2e.py` does real work **when it's imported**, not just when you call a function. That matters for both the CLI and Streamlit.

```mermaid
sequenceDiagram
    participant Caller as CLI / app.py / test
    participant Mod as rag_pipeline_e2e (import)
    participant Ollama
    participant Chroma

    Caller->>Mod: import rag_pipeline_e2e
    Mod->>Mod: create httpx client (timeout 60s)
    Mod->>Mod: set up app logger + error logger
    Mod->>Ollama: GET /api/tags (is it running?)
    alt Ollama unreachable
        Mod-->>Caller: print friendly message, sys.exit(1)
    else reachable
        Mod->>Chroma: PersistentClient(src/chroma_data)
        Mod->>Chroma: get_or_create_collection(troubleshooting)
        Mod->>Chroma: get_or_create_collection(uploads)
        Mod-->>Caller: module ready (functions + clients)
    end
```

- **Fail fast:** a broken environment is caught at startup with a clear message, not halfway through answering a question.
- **Streamlit wrinkle:** `sys.exit()` would kill the whole web server, so `app.py` wraps the import in `try/except SystemExit` and shows an error on the page instead.
- **One client per process:** Python caches imported modules in `sys.modules`, so the Chroma client and collections are created **once per process** and reused on every Streamlit rerun.

## A5. Current state vs the Day 2 target

```mermaid
flowchart LR
    subgraph NOW["Today (end of Day 1)"]
        U1["Streamlit upload"] --> X1["extract text"] --> N1["saved in session_state<br/>(never indexed)"]
        D1["api_troubleshooting.txt"] --> IG1["ingest_default_document()"] --> C1[("troubleshooting<br/>collection")]
        Q1["question"] --> R1["retrieve_context()"] --> C1
    end
    subgraph TARGET["After Day 2"]
        U2["Streamlit upload"] --> X2["text_extraction.extract_text()"] --> IG2["ingest_document()"] --> C2[("uploads<br/>collection")]
        Q2["question + selected sources"] --> R2["retrieve_context(question,<br/>uploaded_collection, sources)"] --> C2
    end
```

Day 1 made ingestion **correct and reusable**. Day 2 makes uploads **searchable** and lets retrieval search **only the files you choose**.

---

# Part B: Concepts and Decisions

## B1. Concept map

```mermaid
%%{init: {"theme": "base", "themeVariables": {"cScale0": "#1f4e79", "cScale1": "#9a3412", "cScale2": "#166534", "cScale3": "#6b21a8", "cScale4": "#0f766e", "cScale5": "#9d174d", "cScale6": "#374151", "cScale7": "#1e40af", "cScale8": "#854d0e", "cScale9": "#3f6212", "cScale10": "#7c2d12", "cScale11": "#334155", "cScaleLabel0": "#ffffff", "cScaleLabel1": "#ffffff", "cScaleLabel2": "#ffffff", "cScaleLabel3": "#ffffff", "cScaleLabel4": "#ffffff", "cScaleLabel5": "#ffffff", "cScaleLabel6": "#ffffff", "cScaleLabel7": "#ffffff", "cScaleLabel8": "#ffffff", "cScaleLabel9": "#ffffff", "cScaleLabel10": "#ffffff", "cScaleLabel11": "#ffffff"}}}%%
mindmap
  root((Concepts used))
    Representing meaning
      Embedding vector
      768 dimensions locally
      Same model for docs and queries
    Measuring closeness
      Cosine similarity
      Distance vs similarity
      Chroma default squared L2
    Finding neighbours fast
      Brute force scan
      ANN index HNSW
      Top k
      Metadata pre-filter
    Preparing documents
      Chunking
      Chunk size 500
      Overlap 50
      Separator priority
      Metadata per chunk
    Generating answers
      System prompt grounding
      Refusal rule
      Temperature 0.2
      Streaming NDJSON
      Context budget
    Making it safe to repeat
      Idempotency
      Deterministic IDs
      Content hash
      Upsert vs replace
      Orphan chunks
    Making it robust
      Fail fast
      Transient vs permanent errors
      Exponential backoff with jitter
      User message vs log detail
    Proving it works
      Evidence coverage
      Refusal detection
      Real collection tests
      Acceptance verdicts
    UI runtime
      Streamlit rerun model
      Session state
      cache_resource
```

## B2. Each concept explained

### Embeddings
An **embedding** is a list of numbers (a vector) that represents the *meaning* of a piece of text. Texts with similar meanings get vectors that point in similar directions, even if they share no words. "The API is slow" and "high server latency" end up close together.
- **Locally:** `nomic-embed-text` produces **768** numbers per text. Gemini's `gemini-embedding-2` produced 3072.
- **Why it matters:** this is what lets retrieval match *meaning* instead of keywords.

### Cosine similarity, distance and what Chroma reports
- **Cosine similarity** measures the **angle** between two vectors and ignores their length: `cos = (A·B) / (|A|·|B|)`. 1 means the same direction (same meaning), 0 means unrelated.
- **Distance** is the opposite way round: **lower = more similar**.
- **Chroma's default distance is squared L2** (straight-line distance, squared), because the collections were created without setting `hnsw:space`. Ollama's `/api/embed` returns unit-length vectors, and for those `squared_L2 = 2 − 2·cos`. So ranking by L2 gives the same order as ranking by cosine, and a distance of 0.4 corresponds to a cosine of 0.8. (Checked on Oct 20: a `nomic-embed-text` vector has 768 dimensions and a norm of exactly 1.0, and the collection's space is `l2`.)
- **Gotcha:** the evidence panel shows *distance*, not similarity. Don't call it "confidence".

### Brute force vs indexed search (ANN)
- Phase 1's `basic_rag_pipeline.py` compared the query against **every** document in a Python loop. That's **O(N)**: fine for 10 documents, far too slow for millions.
- Chroma builds an **HNSW** index (a graph that lets search hop toward nearby vectors). It's **approximate** nearest neighbour (ANN): extremely fast, with a small chance of missing the true closest match. You'll study this in depth on Mon Oct 26.
- Your collection's actual settings, read from Chroma: `space='l2'`, `max_neighbors=16` (HNSW's `M`, the links per node), `ef_construction=100` and `ef_search=100` (how widely it searches while building and while querying). Higher `ef_search` gives better recall but slower queries.

### Top-k
Only the **k most similar chunks** (k = 3 here) go into the prompt. More chunks give more coverage but cost more tokens and add more noise; fewer give precision but risk missing the answer.
- ⚠️ Top-k **always returns k results**, even when nothing in the store is relevant. "Closest" doesn't mean "correct", which is why the prompt has a refusal rule.

### Metadata and `where` filters
Each chunk carries metadata (`source`, `doc_hash`, `chunk_index`, and so on). `where` limits the candidate set **before** similarity ranking.
- Operators used: `$eq` (implicit), `$in`, `$ne`, `$and`.
- **Gotcha** (from `chroma_retrieval.py`): `$ne` means "the field exists **and** isn't equal". Records without the field don't match at all.
- **Gotcha** (Day 1): metadata **values** must be `str`, `int`, `float` or `bool`. No `None` values and no `datetime` objects.

### Chunking
Long documents are split into **chunks**, so each vector represents one specific passage and retrieval can point to *the paragraph* that matters.
- `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50, separators=["\n\n", "\n", ". ", " "])`.
- **Separator priority:** split on paragraphs first, then lines, then sentences, then words. This keeps chunks meaningful instead of cutting mid-sentence.
- **Overlap of 50:** neighbouring chunks share 50 characters, so an idea that crosses a boundary isn't lost.
- **Trade-off:** smaller chunks are more precise but carry less context; larger chunks carry more context but are less precise and cost more tokens.

### Grounding, hallucination and refusal
- An LLM predicts likely text. It "doesn't know what it doesn't know", so without evidence it can confidently invent an answer. (`llama3.2:3b` once invented a wrong expansion of "RAG".)
- **Grounding:** the system prompt forces the model to answer **only from the supplied context** and to say so when that isn't enough.
- **Refusal:** saying "the available information is insufficient" is the correct behaviour for out-of-scope questions, not a failure.

### Temperature
Controls randomness. **0.2** = mostly deterministic, little improvisation. Low temperature suits factual Q&A; high temperature suits creative writing. Even at a low temperature, outputs can vary between runs (non-determinism).

### Streaming (NDJSON)
Ollama's `/api/chat` with `stream=True` returns **one JSON object per line** (NDJSON), each carrying a small piece of the answer, ending with `done=True`. The user sees text appear immediately instead of waiting 6–8 seconds for nothing. Streaming doesn't make total latency shorter; it makes **perceived latency** better.

### Context budget
`context_budget.py` answers a question retrieval ignores: *do these k chunks actually fit within my size limit?* It measures each chunk **exactly as it will appear** in the prompt, including the `[Chunk ID: …]` wrapper and the separator.

### Idempotency, deterministic IDs and content hashing (Day 1)
- **Idempotent:** doing something many times has the same effect as doing it once. Retries are only safe on idempotent operations.
- **Deterministic ID:** the ID is computed from the input, so the same input always maps to the same record.
- **Content hash:** `sha256(normalised text)[:12]`. Same content → same hash; any edit → a new hash. Git identifies files and commits the same way.
- **Upsert vs replace:** upsert only overwrites the IDs you send. Updating a document needs **replace** (remove the old version, then insert), or **orphan chunks** from the old version stay searchable.

### Fail fast, error classification and retries
- **Fail fast:** check the environment (is Ollama running?) at startup.
- **Classify errors:**
  - **Transient** (connection errors, timeouts, 5xx) might succeed if you wait and try again, so retry them.
  - **Permanent** (404 model not pulled, other 4xx, unknown errors) will fail the same way every time, so fail immediately.
- **Exponential backoff with jitter:** wait about 1 s, then about 2 s, plus a random 0–0.5 s. The random part stops many clients retrying in lockstep (a "thundering herd").
- **Two audiences:** users get a short `PipelineError` message; developers get the full stack trace in the error log.

### Evaluation vs acceptance
- `evaluate_rag.py` is **diagnostic**. Did retrieval surface the expected phrases? Did the answer contain refusal language? It deliberately says `REVIEW` instead of `PASS` for answerable questions, because matching phrases can't prove an answer is correct.
- `run_acceptance.py` is **decisive**. It gives a firm PASS or FAIL per case, adding *which file* was cited and checking that excluded files never leak into the results.

### Streamlit runtime
- **Rerun model:** every interaction reruns the **whole script** from top to bottom.
- **`st.session_state`:** a per-browser-session dictionary that survives reruns (but not a page refresh).
- **`st.cache_resource`:** **one shared result for the whole server process**, used for expensive setup (here, ingesting the default document once).

## B3. Decision log: what we chose, and why

> This table is the quick summary. **Part G** covers each decision in full: context, alternatives, advantages, trade-offs, when to revisit it, and a model interview answer.

| # | Decision | Alternatives | Why this choice | Trade-off accepted |
|---|---|---|---|---|
| 1 | Run fully **local with Ollama** (`nomic-embed-text` + `llama3.2:3b`) | Gemini API (Phase 1) | No API key, no cost, no internet, data stays on the machine | A 3B model is weaker (more hallucination risk) and slower (6–8 s per answer) |
| 2 | **New collection** for local embeddings | Overwrite the Gemini collection | Vectors from different models can't be compared; keeping both avoids silent garbage | Old collections take disk space |
| 3 | **Recursive splitter**, 500 characters / 50 overlap | Fixed-size cuts; semantic chunking | Respects paragraph and sentence boundaries; simple and predictable | 500 characters can split a long policy clause across two chunks |
| 4 | **Top-3** retrieval | Top-5, top-10 | Small model, small context; less noise | Can miss an answer spread across 4+ chunks |
| 5 | **Temperature 0.2** | Default (around 0.8) | Factual Q&A needs consistency | Slightly stiffer wording |
| 6 | **Strict grounding prompt** with 9 rules | A one-line "use the context" | Makes refusing and separating partial answers explicit | Longer prompt (more tokens) |
| 7 | **Streaming** generation | Wait for the full response | The UI looks alive; better perceived latency | More complex code (NDJSON parsing; label printed outside the retry) |
| 8 | **3 retries, backoff + jitter**; 404 and 4xx not retried | No retries; infinite retries | Recovers from cold model loads, and bounded so failures surface within seconds | Worst case about 3 × 60 s timeout before failing |
| 9 | **Two log files** (app narrative + error traces), non-propagating loggers | `print`, or one combined log | Read *what happened* separately from *why it failed*; no library noise | Two files to look at |
| 10 | **Fail-fast Ollama check at import** | Discover the problem on the first call | A clear message at startup | Import has side effects, so `app.py` must catch `SystemExit` |
| 11 | **Context budget: whole chunks, stop at the first chunk that doesn't fit** | Truncate chunks; skip ahead to smaller ones | Never puts a less relevant chunk ahead of a more relevant one; never feeds half a chunk | May leave unused budget |
| 12 | **ADR-001 A:** IDs `{doc_hash}:{chunk_index}` | `{source}_chunk_{i}`; a hash per chunk | Content identity independent of filename, with per-document provenance | Any edit re-embeds every chunk |
| 13 | **ADR-001 B:** replace on changed content | Keep every version | No stale policy stays searchable | No version history |
| 14 | **ADR-001 C:** same content under another name → `duplicate` | Store it twice | No duplicate retrieval results | Only the first filename is recorded |
| 15 | **ADR-001 D:** separate `uploaded_documents_local` collection | One collection + an `origin` filter | Isolation; easy reset | Retrieval must point at the right collection |
| 16 | **Embed before delete** | Delete, then embed | If embedding fails, the old version stays intact | A short window where both versions exist (between delete and upsert) |
| 17 | **`target_collection` parameter** | A hard-coded global collection | Tests use a throwaway collection, which is dependency injection in miniature | One more argument |
| 18 | **`ingest_default_document()` wrapper** | Keep the old fixed-file function | Generic core, thin wrappers for each caller | One more function |
| 19 | **Default ingestion cached** with `st.cache_resource` | Ingest on every rerun | Runs once per server process | A changed file on disk isn't re-ingested until restart |
| 20 | **Tests hit real Chroma + real Ollama** | Mocks | Idempotency is a storage behaviour, so only the real store proves it | Slower; needs Ollama running |
| 21 | **Results saved after every case**, dated acceptance files | Save once at the end | A crash halfway keeps earlier results; daily files don't overwrite each other | More file writes |

## B4. The main logics, as one picture each

**Ingestion decision tree (ADR-001)**

```mermaid
flowchart TD
    S["ingest_document(text, source)"] --> V{"text empty<br/>after strip?"}
    V -- yes --> E["raise PipelineError"]
    V -- no --> H["doc_hash = sha256(normalised)[:12]"]
    H --> D{"same doc_hash stored<br/>under ANOTHER source?"}
    D -- yes --> DUP["return duplicate<br/>(duplicate_of = original)"]
    D -- no --> X{"chunks exist<br/>for this source?"}
    X -- "yes, all with this hash" --> UNC["return unchanged<br/>(no embedding call)"]
    X -- "yes, other or no hash" --> REP["status = replaced"]
    X -- no --> NEW["status = ingested"]
    REP --> SP["split → metadata → ids"]
    NEW --> SP
    SP --> EM["embed all chunks"]
    EM --> DEL{"old chunks?"}
    DEL -- yes --> RM["delete old ids"] --> UP["upsert new chunks"]
    DEL -- no --> UP
    UP --> R["return IngestResult"]
```

**Retry policy (`call_with_retries`)**

```mermaid
flowchart TD
    A["attempt = 1..3: call func()"] --> OK{"success?"}
    OK -- yes --> RET["return result"]
    OK -- no --> T{"error type"}
    T -- "TransportError<br/>(connection/timeout)" --> W["log, remember error"]
    T -- "HTTP 5xx" --> W
    T -- "HTTP 404" --> F1["raise PipelineError:<br/>model not pulled"]
    T -- "other 4xx" --> F2["raise PipelineError:<br/>request rejected"]
    T -- "anything else" --> F3["raise PipelineError:<br/>unexpected"]
    W --> L{"attempts left?"}
    L -- yes --> S["sleep 1·2^(n−1) + rand(0, 0.5) s"] --> A
    L -- no --> F4["raise PipelineError:<br/>failed after 3 attempts"]
```

**Query path (`answer_question`)**

```mermaid
sequenceDiagram
    participant U as User / UI
    participant AQ as answer_question
    participant RC as retrieve_context
    participant E as embed_texts
    participant C as Chroma
    participant G as generate_answer
    participant O as Ollama chat

    U->>AQ: question
    AQ->>RC: question
    RC->>E: [question]
    E-->>RC: query vector (768)
    RC->>C: query(vector, n_results=3)
    C-->>RC: ids, texts, metadatas, distances
    RC-->>AQ: context string + evidence
    AQ->>G: question, context
    G->>O: system rules + context + question (stream)
    O-->>G: NDJSON pieces ... done
    G-->>AQ: full answer
    AQ-->>U: answer + ids, texts, metadatas, distances
```

---

# Part C: Code Walkthroughs

Each walkthrough follows the same pattern: **purpose → signature → steps (with the key lines) → why → edge cases**.

## C1. `cosine_similarity(A, B)` (`llm_client.py`, `basic_rag_pipeline.py`)

**Purpose:** score how similar two embeddings are.

```python
result_dot = np.dot(A, B)          # how much the vectors point the same way
magnitudeA = np.linalg.norm(A)     # length of A
magnitudeB = np.linalg.norm(B)     # length of B
product = magnitudeA * magnitudeB
if product == 0:
    return 0.0                     # zero vector: avoid dividing by zero
return result_dot / product
```

**Worked example:** A = (1, 0), B = (1, 1). Dot product = 1, |A| = 1, |B| = √2, so cos = 1/√2 ≈ **0.707**. With C = (0, 1), A·C = 0, so cos = **0** (unrelated).

**Why the zero check?** A vector of all zeros has no direction. Dividing by 0 would crash or produce `nan`.

## C2. Brute-force retrieval (`basic_rag_pipeline.py`)

**Purpose:** the smallest complete RAG loop, so you can see every moving part.

1. Embed all 10 documents in **one batched call** (`contents=document_texts`), rather than 10 network calls.
2. Embed the query with **the same model**.
3. Loop over every document and store `document["similarity"] = cosine_similarity(query, doc)`.
4. `sorted(documents, key=lambda d: d["similarity"], reverse=True)[:3]` gives the top 3.
5. Join them into a `context` string, then call the model with a **system instruction** (answer only from context, or say it's insufficient) at temperature 0.2.
6. Log the query, retrieved IDs and answer. This is the first audit trail.

**Lesson:** step 3 is O(N). Chroma replaces steps 3–4 with an indexed search.

## C3. Chroma basics (`chroma_retrieval.py`, `document_chunking.py`, `verify_chroma.py`)

- **`PersistentClient(path=...)`** writes to disk, so data survives runs (an in-memory client would lose everything).
- **`get_or_create_collection(name)`** is itself idempotent: there's no error if the collection already exists.
- **Parallel lists:** `upsert(ids=[...], documents=[...], embeddings=[...], metadatas=[...])`. Element `i` of every list must describe the **same** chunk. Building all four lists from one list of records keeps them aligned.
- **`query()` vs `get()`:**
  - `query(query_embeddings=..., n_results=k, where=...)` runs a **similarity search**.
  - `get(ids=... or where=..., include=[...])` is a **plain lookup**, with no ranking.
- **Results are nested lists**, for example `results["ids"][0]`. `[0]` is there because `query()` accepts a *batch* of query vectors, and returns one list of results per query.
- **`verify_chroma.py`'s idempotency check:** read every record, upsert the exact same records, and confirm `count()` is unchanged. Upsert matches by ID, so nothing is duplicated.

## C4. The splitter, step by step

`RecursiveCharacterTextSplitter` with `separators=["\n\n", "\n", ". ", " "]`:
1. Split the text on `"\n\n"` (paragraphs).
2. Merge neighbouring pieces back together while they fit within **500** characters, carrying the last **50** characters forward as overlap.
3. Any single piece still longer than 500 is split again with the **next** separator (`"\n"`, then `". "`, then `" "`).

The result is chunks of at most about 500 characters that break at the most natural boundary available. `api_troubleshooting.txt` (about 7.5 KB) produces **19 chunks**.

## C5. `call_with_retries(func, description)` (`rag_pipeline_e2e.py`)

**Purpose:** one reusable retry policy for every Ollama call.

**Signature idea:** it takes a **function with no arguments** (`func`) instead of the request details. Any call can be wrapped: embedding, streaming chat, anything else.

**Steps:**
1. `for attempt in range(1, MAX_RETRIES + 1)` gives 3 attempts.
2. `return func()` on success.
3. `except httpx.TransportError`: connection or timeout, so it's **transient**. Log it and remember it.
4. `except httpx.HTTPStatusError`: read `status_code`.
   - `404`: the model isn't pulled. Raise `PipelineError` with a fix ("run `ollama pull`").
   - `>= 500`: transient. Log it and remember it.
   - Other 4xx: the request is wrong, so retrying won't help. Raise.
5. `except Exception`: unknown, so **don't retry something you don't understand**. Raise.
6. If attempts remain, `sleep(1.0 * 2**(attempt-1) + random.uniform(0, 0.5))`, which is about 1–1.5 s, then 2–2.5 s.
7. After the loop: raise `PipelineError("... failed after 3 attempts ...") from last_error`.

**Why `raise ... from e`?** It keeps the original exception attached as the cause, so the stack trace in the error log shows the real root cause.

## C6. `embed_texts(texts)`

```python
def make_request():
    response = http_client.post("/api/embed", json={"model": EMBEDDING_MODEL, "input": texts})
    response.raise_for_status()          # turns 4xx/5xx into HTTPStatusError
    return response.json()["embeddings"]
return call_with_retries(make_request, "Embedding")
```

- **Why an inner function?** `call_with_retries` needs something it can call **again** on each retry. The inner function "closes over" `texts` (it's a closure), so each retry resends the same request.
- **Batching:** Ollama's `/api/embed` accepts a list and returns one vector per input, **in the same order**.
- `raise_for_status()` matters: without it, an HTTP error response would be treated as success.

## C7. `compute_doc_hash(text)` (Day 1)

```python
normalized = text.replace("\r\n", "\n").strip()
return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]
```

- **Normalise first:** Windows line endings and surrounding whitespace mustn't change the hash.
- **`encode("utf-8")`:** hashing works on bytes, not on Python strings.
- **`[:12]`:** 48 bits. A collision between two *different* documents only becomes likely at around 16 million documents.

## C8. `IngestResult` (Day 1)

A `@dataclass` with `source`, `doc_hash`, `status`, `chunk_count` and `duplicate_of: str | None = None`.
**Why not just return a string?** Callers (CLI, UI, tests) need several facts: what happened, how many chunks, and which file it duplicated. A typed result keeps that structured, so nobody parses log text.

## C9. `ingest_document(text, source_name, metadata=None, target_collection=None)` (Day 1)

**Purpose:** ingest *any* text under *any* name, safely and repeatably.

| Step | Code idea | Why |
|---|---|---|
| 1. Validate | `if not text or not text.strip(): raise PipelineError(...)` | Fail fast; empty text can't produce chunks |
| 2. Pick the collection | `target_collection if target_collection is not None else uploaded_collection` | Decision D. `is not None` rather than `or`, because a collection object could be "falsy" |
| 3. Hash | `doc_hash = compute_doc_hash(text)` | Content identity |
| 4. Duplicate check | `get(where={"doc_hash": doc_hash})` → any source **≠** this one → return `duplicate` | Decision C. The same source with the same hash is the *unchanged* case, not a duplicate |
| 5. Existing version | `get(where={"source": source_name})` → `existing_hashes == {doc_hash}` → return `unchanged` | Idempotency, and **no embedding call** |
| 6. Status | Old chunks with another hash, or with **no** hash (pre-ADR records) → `replaced`; otherwise `ingested` | Old-format chunks get migrated automatically |
| 7. Split + metadata | 7 fields, `uploaded_at` as an ISO string, `"unknown"` defaults | Chroma only accepts primitive metadata values |
| 8. IDs | `f"{doc_hash}:{i}"` | Decision A |
| 9. **Embed first** | `embed_texts(chunks)` + a count check | If embedding fails, nothing has been deleted yet |
| 10. Delete old | `target.delete(ids=existing_ids)` | Exactly the version we decided to replace. New IDs can't clash, because the hash prefix differs |
| 11. Store | `target.upsert(ids, documents, embeddings, metadatas)` | Aligned parallel lists |
| 12. Report | Log + `return IngestResult(...)` | Callers know what happened |

**Edge cases handled:**
- The same file uploaded twice returns `unchanged`.
- An edited file returns `replaced` and leaves no orphan chunks.
- A renamed copy returns `duplicate`.
- Whitespace-only input raises an error.
- Old `{source}_chunk_{i}` records are replaced on their first re-ingest. This already happened: on Oct 19 the troubleshooting document's 19 old chunks were migrated, and every run since logs `unchanged`.
- An Ollama outage during embedding leaves the old version intact.

**Known limitation:** the steps "read, then delete, then write" aren't one atomic transaction. Two simultaneous uploads of the same file could interleave. That's the topic of LLD Session 20 (concurrency).

## C10. `ingest_default_document()`

Reads `DOCUMENT_PATH` and calls `ingest_document(text, DOCUMENT_PATH.name, target_collection=collection)`.
**Why pass `collection` explicitly?** `retrieve_context()` searches the troubleshooting collection, so this document must stay there and not go to the uploads default.

## C11. `retrieve_context(question)`

1. `query_embedding = embed_texts([question])[0]`: a list in, then the first (only) vector out.
2. `collection.query(query_embeddings=[query_embedding], n_results=3, include=["documents", "metadatas", "distances"])`.
3. Unpack `results["ids"][0]`, `["documents"][0]`, `["metadatas"][0]` and `["distances"][0]` (the first query's results).
4. Build the context: `"\n\n".join(f"[Chunk ID: {id}]\n{text}" ...)`. The ID tag keeps evidence traceable even after it's flattened into one string.
5. Return the context **and** all four evidence lists, so callers can show and evaluate the evidence.

**Today it searches only `collection`.** Day 2 adds `target_collection` and `sources` (`where={"source": {"$in": sources}}`).

## C12. `generate_answer(question, context)`

1. **System instruction (9 rules):** use only the context; don't invent; cover every relevant cause; keep warnings; say what's unknown when the context is partial; refuse when it's insufficient; no outside knowledge; be concise.
2. **User message:** `Context:` and `User Question:` as **separate labelled sections**, so the evidence and the question stay distinct.
3. **Messages:** `[{"role": "system", ...}, {"role": "user", ...}]`.
4. **Stream:** `http_client.stream("POST", "/api/chat", json={..., "stream": True, "options": {"temperature": 0.2}})`. Then, for each non-empty line: `json.loads(line)["message"]["content"]` → print it and keep it. Return `"".join(pieces)`.
5. **`print("Assistant: ")` runs once, outside the retry.** `call_with_retries` re-runs `run_stream` on each retry; printing the label inside it would repeat the label.

## C13. `answer_question(question)`

The **orchestrator**: `retrieve_context` → `generate_answer` → return the answer plus the evidence.
**Why a separate function?** Each piece has one job (single-responsibility principle): retrieval doesn't know about generation, and generation doesn't know where the context came from. Each can be tested or swapped on its own.

## C14. `run_interactive_session()` (CLI)

1. Print the models and document.
2. **Ingest once, before the loop** (`ingest_default_document()`). An ingestion failure is **fatal** (`sys.exit(1)`), because there's nothing to answer from.
3. Loop: read the input → skip blanks → `exit`/`quit` ends the session → `answer_question()`.
4. A question failing is **not fatal**: show a friendly message and keep the session going.
5. Log the question, retrieved IDs and answer for every interaction.

## C15. `build_context_with_budget(chunks, max_context_chars=1500)` (`context_budget.py`)

**Algorithm (greedy prefix):**
```text
context = ""
for chunk in chunks (most relevant first):
    candidate = chunk formatted   if context is empty
                context + "\n\n" + chunk formatted   otherwise
    if len(candidate) > budget: stop          # never skip ahead
    context = candidate; keep chunk
```

**Worked example** (4 chunks of 400 characters, budget 1500): each formatted chunk is `"[Chunk ID: doc_1]\n"` (18 characters) + 400 = 418.
- 1 chunk = 418
- 2 = 418 + 2 + 418 = 838
- 3 = 1258
- 4 = 1678, which is over 1500, so **3 chunks** are kept, totalling 1258 characters.

**Why stop instead of skipping ahead?** Skipping to a smaller, later chunk would put a *less relevant* chunk in place of a more relevant one that didn't fit.
**Status:** not called by the pipeline yet. `retrieve_context()` builds its context directly.

## C16. `evaluate_rag.py`

**`evaluate_case()`:**
1. **Evidence coverage:** normalise all retrieved text into one block; count how many `expected_evidence` phrases appear. Coverage = found / expected.
2. **Refusal detection:** substring search for a fixed list of phrases ("insufficient information", "context does not contain", and so on). It's a simple text match, not a model judging meaning.
3. **Status, checked in priority order:**
   - empty answer → `FAIL`
   - refusal expected: refusal detected → `PASS`, otherwise `REVIEW`
   - refusal not expected but detected → `REVIEW`
   - otherwise → `REVIEW`, even with full coverage, because phrase matching can't prove correctness
4. Return **every intermediate signal**, so a reviewer can see *why* a case got its status.

**`run_evaluation()`:** load and validate the cases → **ingest once** → run each case through the real `answer_question()` → treat a pipeline failure as `INFRASTRUCTURE_ERROR` (not a wrong answer) → **save after every case** → print a summary.

## C17. `check_ingestion_idempotency.py` (Day 1)

- Runs the **real** `ingest_document()` against a **throwaway** collection, with real Ollama calls. Mocks couldn't prove a storage behaviour.
- Checks: ingested → unchanged (and **no new embedding log line**, counted in the app log) → replaced (no chunks with the old hash) → duplicate → whitespace raises an error.
- Each check is in its own `try/except`, so one failure doesn't hide the others. The collection is deleted in `finally`, so reruns always start clean.

## C18. `run_acceptance.py` (Day 2 harness)

1. Extract and ingest the 3 corpus files into `uploaded_documents_local`.
2. For each of the 9 cases, call `answer_question(question, target_collection=uploaded_collection, sources=case["sources"])`.
3. **`check_sources()`:** was `expected_source` among the retrieved `source` values? Did any source **outside** the allowed list leak in?
4. **`determine_acceptance_status()`, in order:**
   - ambiguous → `OBSERVE`
   - expected source missing → `FAIL`
   - leak → `FAIL`
   - refusal expected → `PASS` if a refusal was detected
   - answerable → `PASS` only with full evidence coverage
5. Save to `logs/acceptance_<date>.json` after every case.

**It can't run until Day 2's code exists** (`text_extraction.py` and the new `answer_question` parameters). That failure is deliberate: it marks the integration point.

## C19. `app.py` (Streamlit)

| Part | Logic | Why |
|---|---|---|
| Import guard | `try: from rag_pipeline_e2e import ...` / `except SystemExit:` / `except Exception:` → set the functions to `None` and store an error message | The pipeline's fail-fast `sys.exit` mustn't kill the web server. A later rerun retries the import |
| Default ingestion | `@st.cache_resource def ensure_document_ingested(): ingest_default_document()` | Once per server process, not per rerun or per user |
| Extractors | `EXTRACTORS = {"txt": ..., "md": ..., "pdf": ...}` + `get_file_extension()` | A **lookup table** instead of an if/else chain: adding a file type means adding one entry. (Moves to `text_extraction.py` on Day 2) |
| Upload loop | For each file: empty? unsupported type? extraction raises? no text? → a clear message each time; otherwise keep `{filename, text}` | Validate at the boundary; one bad file never breaks the page |
| Chat history | `st.session_state.messages` list; every rerun redraws it | Survives reruns |
| One answer per question | `st.chat_input()` returns the text only on the rerun where the user pressed Enter | Old answers are redrawn, never regenerated |
| Answer flow | Show the user message first → spinner → `answer_question()` → on `PipelineError`, an error message, otherwise the answer + evidence → **append to history once** | The user's message stays visible even if generation fails; no duplicate turns |
| Evidence | An expander with chunk ID + distance + text | Debugging view (Friday turns it into a stakeholder-friendly sources panel) |
| Known limitation | Only the **current** question goes to the pipeline; earlier turns aren't sent | Follow-ups like "what about *it*?" won't resolve yet |

---

# Part D: Trace Exercises

Do these with the VS Code debugger (put a breakpoint on the first line of the function) or with `print`s. Write your **prediction first**, then run it.

| # | Run | Predict before running | What to watch |
|---|---|---|---|
| 1 | CLI, ask "Why is my API slow?" | Which 3 chunk IDs come back? Which `return` in `call_with_retries` fires? | `results["distances"][0]`: are they in ascending order? |
| 2 | `check_ingestion_idempotency.py` | For check 2, which line of `ingest_document()` returns? | That `existing_hashes == {doc_hash}` is true and `embed_texts` is never reached |
| 3 | Stop Ollama, then run the CLI | Where does it stop: at import, or on the first question? | The friendly message, and the full trace in `logs/rag_pipeline_e2e_errors.log` |
| 4 | `python src/context_budget.py` | Which chunk IDs are selected at a budget of 1500? 1000? | The `break` |
| 5 | In a Python shell: `compute_doc_hash("Hi\r\n")` vs `compute_doc_hash("Hi")` | Same or different? | `normalized` before hashing |

**Rebuild drill (pick one a day):** close the file and write `ingest_document()`'s decision tree from B4 as code. Next: `call_with_retries()`. Next: `build_context_with_budget()`.

---

# Part E: Known Gaps and What's Next

| Gap | Effect | When it's addressed |
|---|---|---|
| Uploads aren't searchable yet (retrieval only reads the troubleshooting collection) | Uploaded files can't answer questions | Day 2 (today) |
| Extraction lives in `app.py` | Scripts can't reuse it without running the UI | Day 2 |
| The evidence panel shows chunk IDs + distance, not file names or a plain-language confidence | Stakeholders can't tell where an answer came from | Day 2 (source name), Fri Oct 23 (sources panel + evidence-strength label) |
| `context_budget.py` isn't wired into the pipeline | Context size isn't controlled | Optional; revisit with token budgets in Phase 4 |
| Answers take 6–8 s on the 3B model | Misses the p95 < 5 s target | Streaming in the UI; model choice (later) |
| No conversation memory | Follow-up questions don't resolve | Phase 3 (agent memory) |
| Ingestion isn't atomic under concurrency | Rare races with simultaneous uploads | LLD Session 20 (Nov 2) |
| Refusal detection is phrase matching | Unusual refusals can be missed | Phase 4 (RAGAS / LLM-as-judge) |
| Old Gemini-era collections are still on disk | Disk clutter only | Any time (`delete_collection`) |

---

# Part F: Interview Recall Sheet

Say each one out loud in under 30 seconds.

| Topic | One-line answer |
|---|---|
| RAG in one sentence | Retrieve the most relevant passages for a question, then make the model answer **only** from them, and refuse when they aren't enough. |
| Why chunk | One vector per *passage*, so retrieval can point to the paragraph that matters. Size trades precision for context. |
| Why the same embedding model | Different models put vectors in different spaces, so cross-model similarity is meaningless. |
| Cosine vs distance | Cosine: higher = more similar. Distance: lower = more similar. Chroma defaults to squared L2, which ranks the same as cosine for unit-length vectors. |
| Brute force vs ANN | O(N) scan vs an index (HNSW) that's approximate but very fast at scale. |
| Why top-k isn't enough | It always returns k results, even irrelevant ones, so you need grounding rules and refusal. |
| Hallucination | The model predicts plausible text and doesn't know what it doesn't know. Grounding + refusal + showing sources reduce it. |
| Temperature 0.2 | Low randomness for factual answers. |
| Streaming | Better perceived latency; total time is unchanged. |
| Idempotent ingestion | Same content → same IDs → no duplicates; unchanged content isn't re-embedded. |
| Upsert vs replace | Upsert leaves orphan chunks when a document shrinks; replace deletes the old version first. |
| Embed before delete | A failed embedding leaves the old version intact; delete-then-insert isn't atomic. |
| Retry policy | Retry transient errors (timeouts, 5xx) with exponential backoff + jitter; never retry 4xx or unknown errors. |
| Fail fast | Check dependencies at startup and give a clear message, not an obscure failure later. |
| Two logs | A narrative log for *what happened*, an error log with stack traces for *why*. |
| Evaluation honesty | Phrase matching checks retrieval and refusal; it doesn't prove an answer is correct, so it says REVIEW. |
| Streamlit reruns | The whole script reruns on every interaction. `session_state` survives reruns; `cache_resource` is shared by the whole process. |
| Dependency injection here | The `target_collection` parameter lets tests swap in a throwaway collection. |

---

# Part G: Every Decision, Defended

Every important choice made while building this pipeline, written so you can **defend it**: what the situation was, what you chose, what else you considered, why you chose it, what it gains, what it costs, and when you'd change your mind.

## G0. How to defend any decision (use this shape every time)

```mermaid
flowchart LR
    A["1. Context<br/>what problem, what constraints"] --> B["2. Options<br/>2–3 real alternatives"]
    B --> C["3. Criteria<br/>what mattered most here"]
    C --> D["4. Choice<br/>and why it wins on those criteria"]
    D --> E["5. Trade-off<br/>what you knowingly gave up"]
    E --> F["6. Revisit signal<br/>the number or event that changes it"]
```

**Rules for defending a decision in an interview:**
1. **Never say "it's the best".** Say "it was the best fit for *these* constraints".
2. **Name the trade-off before they do.** Raising the downside yourself shows judgement; hiding it looks like you didn't know.
3. **Give a revisit signal.** "I'd switch to X when Y happens" proves the decision wasn't dogma.
4. **Separate "chosen" from "accepted default".** Some settings (for example Chroma's L2 distance) weren't actively chosen. Say so, then explain why the default is acceptable. That's more credible than pretending everything was deliberate.

**The constraints behind almost every decision here:**

| Constraint | Effect on the decisions |
|---|---|
| A **PoC for a live demo**, not a production system | Simplicity and speed of change beat scale |
| **One developer, a laptop, no budget** | Local, free, no infrastructure to run |
| **Company documents** (HR policies) | Privacy matters; wrong answers are costly |
| **A small corpus** (hundreds of docs, about 200 MB of vectors at 10k employees) | No need for sharding or a managed vector DB yet |
| **Learning project** for interviews | Prefer explicit, understandable code over frameworks that hide the mechanics |

## G1. Decision index

```mermaid
flowchart TB
    subgraph M["Models and platform"]
        D1["D1 Local Ollama"]
        D2["D2 nomic-embed-text"]
        D3["D3 llama3.2:3b"]
        D4["D4 New collection per<br/>embedding model"]
    end
    subgraph S["Storage"]
        D5["D5 Chroma"]
        D6["D6 Persistent local disk"]
        D7["D7 L2 distance (default)"]
        D8["D8 Separate uploads<br/>collection"]
    end
    subgraph I["Ingestion"]
        D9["D9 Recursive splitter<br/>500 / 50"]
        D10["D10 Metadata schema"]
        D11["D11 Content-hash IDs"]
        D12["D12 Replace on change"]
        D13["D13 Duplicate detection"]
        D14["D14 Embed before delete"]
        D15["D15 Batch embedding"]
        D16["D16 Ingest default doc<br/>once at startup"]
    end
    subgraph R["Retrieval and generation"]
        D17["D17 Top-3, dense only"]
        D18["D18 Chunk ID tags<br/>in context"]
        D19["D19 Strict grounding prompt"]
        D20["D20 Temperature 0.2"]
        D21["D21 Streaming"]
        D22["D22 Context budget rules"]
    end
    subgraph RL["Reliability"]
        D23["D23 Fail fast at import"]
        D24["D24 Retry policy"]
        D25["D25 PipelineError vs logs"]
        D26["D26 Two dedicated loggers"]
        D27["D27 Shared HTTP client<br/>+ 60 s timeout"]
    end
    subgraph C["Code structure"]
        D28["D28 One core module<br/>for all entry points"]
        D29["D29 target_collection<br/>injection"]
        D30["D30 Thin wrapper for<br/>default document"]
        D31["D31 IngestResult dataclass"]
    end
    subgraph U["UI"]
        D32["D32 Streamlit"]
        D33["D33 SystemExit guard"]
        D34["D34 Session-state chat"]
        D35["D35 Extractor lookup table<br/>+ pypdf"]
    end
    subgraph Q["Quality"]
        D36["D36 Honest diagnostic eval"]
        D37["D37 Real dependencies<br/>in tests"]
        D38["D38 Strict acceptance<br/>verdicts"]
        D39["D39 Save after every case"]
    end
```

| ID | Decision | One-line defence |
|---|---|---|
| D1 | Run locally on Ollama | Free, private, no keys or network, good enough for a PoC |
| D2 | `nomic-embed-text` for embeddings | Small, fast, local, strong retrieval quality for its size |
| D3 | `llama3.2:3b` for generation | Runs on a laptop; grounding compensates for its weaker reasoning |
| D4 | New collection when the embedding model changes | Vectors from different models can't be compared |
| D5 | Chroma as the vector store | Zero setup, persistence, metadata filters, the roadmap's prototyping choice |
| D6 | Persistent client on local disk | Survives restarts without running a server |
| D7 | L2 distance (accepted default) | Same ranking as cosine for unit-length vectors |
| D8 | Separate collection for uploads | Isolation and easy reset |
| D9 | Recursive splitter, 500 chars / 50 overlap | Natural boundaries, paragraph-sized chunks |
| D10 | 7-field chunk metadata | Traceability, filtering, versioning |
| D11 | `{doc_hash}:{chunk_index}` IDs | Content identity: no duplicates, no name clashes |
| D12 | Replace a document on changed content | No stale policy stays searchable |
| D13 | Same content under a new name → `duplicate` | No duplicate evidence in answers |
| D14 | Embed before deleting the old version | A failure never loses the document |
| D15 | One embedding call per document | Far fewer round trips |
| D16 | Ingest the default document once at startup | Not per question, not per rerun |
| D17 | Top-3 dense retrieval, no reranker yet | Fits a small model's context; reranking is planned |
| D18 | `[Chunk ID: …]` tags in the context | Every piece of evidence stays traceable |
| D19 | Strict 9-rule grounding prompt | Turns "don't know" into a required behaviour |
| D20 | Temperature 0.2 | Consistent factual answers |
| D21 | Streaming generation | Better perceived latency |
| D22 | Whole chunks only, stop at the first that doesn't fit | Never trade relevance for size |
| D23 | Fail fast at import | Clear error at startup, not mid-question |
| D24 | 3 retries, exponential backoff + jitter, classified errors | Recover from blips; fail quickly on real errors |
| D25 | Short user messages, full detail in logs | Two audiences, two channels |
| D26 | Two dedicated, non-propagating loggers | Narrative vs diagnosis, no library noise |
| D27 | One shared HTTP client with a 60 s timeout | Connection reuse; cold model loads don't fail |
| D28 | One core module used by every entry point | What you test is what you ship |
| D29 | `target_collection` parameter | Testable without touching real data |
| D30 | `ingest_default_document()` wrapper | Generic core, specific callers |
| D31 | `IngestResult` dataclass | Structured outcome instead of parsing logs |
| D32 | Streamlit for the UI | A demo-ready UI in hours, in Python |
| D33 | Catch `SystemExit` around the pipeline import | One failed dependency mustn't kill the server |
| D34 | Chat history in session state, appended once | Survives reruns; no duplicate turns |
| D35 | Extractor lookup table + pypdf | Easy to extend; pure Python |
| D36 | Evaluation says `REVIEW`, not `PASS`, for answers | Honest about what phrase matching can prove |
| D37 | Tests use real Chroma and Ollama | Storage behaviour can't be proven with mocks |
| D38 | Firm PASS/FAIL acceptance verdicts with source checks | A demo needs a yes/no answer |
| D39 | Save results after every case | A crash never loses earlier results |

---

## G2. Models and platform

### D1. Run everything locally with Ollama

**Context:** Phase 1 used Google's Gemini API for embeddings and generation. That needed an API key, an internet connection and network workarounds in the old client code, and a PoC over company HR documents raises the question of where the data goes.

**Decision:** run both models locally through Ollama's HTTP API on `localhost:11434`.

**Alternatives considered:**

| Option | Why not, for now |
|---|---|
| Keep Gemini (or OpenAI / Anthropic) | Needs a key and network, costs per token, and sends company documents to a third party |
| Run models in-process (for example, Hugging Face `transformers`) | More code and memory management, and slow on a laptop without tuning |
| A managed GPU endpoint | Infrastructure and cost far beyond a PoC |

**Why this choice:** the deciding criteria were **privacy, cost and zero setup**. Ollama gives a simple local HTTP API, handles model download and quantisation, and works offline.

**Advantages**
- No API key, no per-token cost, no rate limits or quota.
- Documents never leave the machine, which is a strong story for an HR or legal customer.
- Works offline; no network flakiness during a live demo.
- The HTTP API is close to hosted APIs, so swapping later is cheap.

**Trade-offs**
- Local models are much smaller than hosted frontier models, so answers are weaker and more likely to hallucinate.
- Speed depends on the laptop: 6–8 s per answer was measured.
- Ollama has to be running; the app can't start without it (handled by D23).
- One machine means no horizontal scaling.

**Mitigations:** strict grounding (D19), refusal, sources shown with every answer, and streaming (D21).

**Revisit when:** answer quality or latency fails the acceptance bar, many users need it at once, or the customer allows a hosted model (for example, through a private cloud deployment).

> **Interviewer:** "Why not just use GPT or Claude? They're far better."
> **You:** "For a PoC on HR documents, the binding constraints were privacy, zero cost and no setup. Local Ollama met all three. The cost is answer quality and speed, which I offset with strict grounding and visible sources. Because Ollama's API looks like a hosted API, moving to a hosted model is a configuration change, not a rewrite, once the customer approves sending data out."

### D2. `nomic-embed-text` as the embedding model

**Context:** after moving to local models, the pipeline needed a local embedding model.

**Decision:** `nomic-embed-text`: 768-dimensional, unit-length vectors, about 274 MB.

**Alternatives considered:**

| Option | Why not, for now |
|---|---|
| `gemini-embedding-2` (3072 dimensions) | Hosted; see D1 |
| `all-MiniLM-L6-v2` (384 dimensions) | Smaller and faster, but weaker retrieval quality, and needs `sentence-transformers` in-process |
| `mxbai-embed-large` / `bge-large` (1024 dimensions) | Better quality, but larger and slower on a laptop |

**Why this choice:** a good balance of **retrieval quality, size and speed**, available directly in Ollama, so one runtime serves both models.

**Advantages**
- Runs locally through the same Ollama API as generation.
- 768 dimensions keeps storage small: about 205 MB of raw vectors for 67k chunks.
- Unit-length output, so L2 and cosine rank results the same way (D7).

**Trade-offs**
- Not the strongest model on retrieval benchmarks.
- **Gap to know about:** nomic's model card recommends **task prefixes** (`search_document:` for chunks, `search_query:` for questions). The pipeline doesn't use them yet, so retrieval quality may be leaving something on the table.
- Changing the model later means re-embedding everything (D4).

**Revisit when:** the retrieval hit rate in evaluation is too low (Sat Oct 24's hybrid search work measures this), or documents are multilingual.

> **Interviewer:** "How did you pick the embedding model?"
> **You:** "Three criteria: it had to run locally in the same runtime as generation, be small enough for a laptop, and retrieve well on English policy text. nomic-embed-text met all three at 768 dimensions. I know one improvement I haven't made yet, the task prefixes the model was trained with, and I'd measure hit rate before and after adding them."

### D3. `llama3.2:3b` as the generation model

**Context:** the generator only has to *rephrase retrieved evidence*, not reason from scratch.

**Decision:** `llama3.2:3b` at temperature 0.2.

**Alternatives considered:**

| Option | Why not, for now |
|---|---|
| `llama3.1:8b` / `qwen2.5:7b` | Better answers, but 2–3× slower on a laptop |
| `llama3.2:1b` | Faster, but follows instructions noticeably worse |
| A hosted model | See D1 |

**Why this choice:** in RAG, **retrieval does the knowledge work** and the generator mostly summarises the evidence. A 3B model is the smallest that follows grounding instructions reasonably well while staying responsive.

**Advantages:** fast enough for a demo, small memory footprint, runs on any recent laptop.

**Trade-offs**
- More likely to ignore instructions or hallucinate: in testing, without context, it invented a wrong expansion of "RAG".
- Weak at multi-step reasoning across chunks.
- Still 6–8 s per answer, which misses a p95 < 5 s target.

**Mitigations:** a strict prompt (D19), low temperature (D20), refusal checks in evaluation (D36), and visible sources so users can verify.

**Revisit when:** the acceptance run shows wrong answers *despite* correct retrieval. That proves the generator, not retrieval, is the weak link.

> **Interviewer:** "Isn't 3B too small?"
> **You:** "For open-ended reasoning, yes. Here the model only rewrites retrieved evidence under strict rules, so retrieval quality matters more than model size. I'd only upgrade the model if evaluation showed correct chunks retrieved but wrong answers generated. That's the signal the generator is the bottleneck."

### D4. A new collection whenever the embedding model changes

**Context:** moving from Gemini (3072 dimensions) to nomic (768) left an existing collection full of Gemini vectors.

**Decision:** create a new collection (`api_troubleshooting_chunks_local`) and re-embed, leaving the old one untouched.

**Alternatives considered:** overwrite the old collection in place (risky if anything still uses it); keep one collection and add a "model" field (one query could still compare across models).

**Why:** vectors from different models live in **different coordinate spaces**. Comparing them gives meaningless scores, and Chroma doesn't record which model produced a vector, so it can't warn you.

**Advantages:** no silent garbage results, and the old data stays available for comparison or rollback.

**Trade-offs:** re-embedding cost and time; extra disk space; the collection name now carries meaning (`_local`).

**Revisit when:** model changes become routine. Then store the model name and version as collection metadata and check it at startup.

> **Interviewer:** "What happens if someone queries with a different embedding model?"
> **You:** "Nothing crashes, and that's the danger. The similarity scores just become meaningless and retrieval quietly returns poor chunks. That's why each model gets its own collection, and why I'd add a startup check that the collection's recorded model matches the query model."

---

## G3. Storage

### D5. Chroma as the vector store

**Context:** after brute-force search in Phase 1, the pipeline needed a real vector store with persistence and metadata filtering.

**Decision:** Chroma.

**Alternatives considered:**

| Option | Strength | Why not, for now |
|---|---|---|
| FAISS | Very fast; the industry-standard ANN library | A library, not a database: no metadata filters, persistence is up to you |
| pgvector (Postgres) | Real transactions, SQL joins and filters, one database for everything | Needs Postgres running; more setup for a PoC |
| Pinecone / Weaviate | Managed, scalable, built-in hybrid search | Cloud, accounts, cost, data leaves the machine |

**Why this choice:** **zero setup** (`pip install`), local persistence, metadata `where` filters, and an HNSW index built in. It's also the roadmap's recommended prototyping store.

**Advantages:** runs in-process, persists to disk, filters by metadata, and has a simple API (`upsert`, `query`, `get`, `delete`).

**Trade-offs**
- No multi-document transactions (D14 works around this).
- A single node: not built for very large scale or high write concurrency.
- Fewer operational features (backups, access control) than a managed service or Postgres.

**Revisit when:** you need transactional consistency with other business data (move to pgvector), multi-tenant scale or managed operations (Pinecone/Weaviate), or millions of vectors with heavy traffic.

> **Interviewer:** "Why Chroma and not pgvector?"
> **You:** "For a single-developer PoC, setup time dominated, and Chroma is zero-setup with persistence and filters. If this went to production next to an existing Postgres, I'd strongly consider pgvector: one database, real transactions, so my delete-then-insert becomes atomic, and SQL-level access control."

### D6. Persistent client on local disk

**Decision:** `chromadb.PersistentClient(path="src/chroma_data")`.

**Alternatives:** an in-memory client (loses everything on exit, so everything is re-embedded every run); a Chroma server (client-server mode, an extra process to run).

**Advantages:** data survives restarts, so documents are embedded once, not on every launch. No extra process.

**Trade-offs:** only usable by processes on this machine; the database files must not be edited by two processes carelessly at once; data lives inside `src/` (fine for a PoC, untidy in production).

**Revisit when:** more than one service needs the same store, or it's deployed (Phase 4), which means running Chroma as a server or moving to a managed store.

> **Interviewer:** "What if the app restarts?"
> **You:** "Vectors are persisted to disk, so a restart re-opens the same collections. Ingestion is idempotent, so the startup ingestion returns `unchanged` and makes zero embedding calls."

### D7. L2 distance (an accepted default, not a deliberate choice)

**Context:** collections were created without specifying a distance metric, so Chroma used its default: squared L2.

**Decision:** keep it, after checking it's safe.

**Why it's acceptable:** `nomic-embed-text` vectors are unit length (checked: norm = 1.0). For unit vectors, `squared L2 = 2 − 2·cos`. So **L2 ranks results in exactly the same order as cosine**: a distance of 0.4 is a cosine of 0.8.

**Advantages:** no migration needed; the ranking is correct.

**Trade-offs:** distances are less intuitive to read than cosine similarity (lower is better, range 0–4), which matters when showing "evidence strength" to users (Friday). If a future model doesn't produce unit vectors, L2 and cosine would diverge.

**Revisit when:** you switch to a model with non-normalised vectors, or you create a new collection anyway. Then set `{"hnsw:space": "cosine"}` explicitly.

> **Interviewer:** "Your store uses L2. Shouldn't text similarity use cosine?"
> **You:** "It was Chroma's default, and I verified it's harmless here. The embeddings are unit length, and for unit vectors squared L2 equals 2 minus 2 times cosine, so the ranking is identical. For the next collection I'd set cosine explicitly so it doesn't depend on that property."

### D8. A separate collection for uploaded documents (ADR-001 D)

**Decision:** uploads go to `uploaded_documents_local`; the troubleshooting document stays in its own collection.

**Alternatives:** one shared collection plus an `origin` metadata filter.

**Why:** HR answers must never pull in API troubleshooting text. Separate collections make that **structurally impossible**, rather than relying on every query remembering a filter.

**Advantages:** isolation; the uploads can be reset with one `delete_collection` without touching the seed data; clear ownership.

**Trade-offs:** retrieval must target the right collection (Day 2's work); a single query can't search both; two collections to manage.

**Revisit when:** users need to search across both corpora, or there are many tenants. Then consider one collection per tenant, or one collection with mandatory tenant filters.

> **Interviewer:** "Why not one collection with a filter?"
> **You:** "A filter only works if every query remembers it. One forgotten filter leaks the wrong documents. Separate collections make the isolation structural. The cost is that cross-corpus search needs two queries and a merge, which we don't need yet."

---

## G4. Ingestion

### D9. Recursive character splitter, 500 characters with 50 overlap

**Context:** whole documents are too coarse to retrieve (one vector can't point at a paragraph), and too large for a small model's prompt.

**Decision:** LangChain's `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50, separators=["\n\n", "\n", ". ", " "])`.

**Alternatives considered:**

| Option | Why not, for now |
|---|---|
| Fixed-size cuts every N characters | Cuts mid-sentence and mid-word |
| Semantic chunking (split where meaning shifts, using embeddings) | Better boundaries, but an extra embedding pass and more tuning |
| Document-aware chunking (by headings or sections) | Best for structured documents, but needs format-specific parsing |
| Token-based sizes | More precise for model limits, but needs a tokenizer; characters are a fine approximation at this size |

**Why 500 / 50:** 500 characters is about 110 tokens, roughly a policy paragraph. Three chunks fit easily into a small model's prompt. 50 characters of overlap (10%) keeps a sentence that crosses a boundary readable in both chunks.

**Advantages:** respects paragraph and sentence boundaries; predictable; one line to configure; the same splitter is reused everywhere.

**Trade-offs**
- A long rule (an eligibility clause with exceptions) can be split across two chunks, and with top-3 retrieval the second half might be missed.
- The overlap duplicates about 10% of text, so slightly more storage and embedding.
- Character counts ignore document structure: a table or list can be split awkwardly.

**Revisit when:** evaluation shows answers missing half of a rule. Try larger chunks, heading-aware splitting, or retrieving neighbouring chunks.

> **Interviewer:** "How did you choose chunk size?"
> **You:** "It's a precision–context trade-off. Smaller chunks match questions precisely but lose surrounding context; larger ones keep context but dilute the match and cost more tokens. 500 characters is about one policy paragraph, and the 10% overlap protects sentences on a boundary. I'd tune it against evaluation hit rate rather than guess."

### D10. Seven-field metadata on every chunk

**Decision:** `source`, `doc_hash`, `chunk_index`, `total_chunks`, `uploaded_at` (ISO string), `doc_type`, `department` (default `"unknown"`).

**Why each field:**

| Field | Used for |
|---|---|
| `source` | Citing the file; filtering by selected documents; finding a document's chunks to replace |
| `doc_hash` | Duplicate and unchanged detection |
| `chunk_index` / `total_chunks` | Ordering, "chunk 3 of 7", fetching neighbouring chunks later |
| `uploaded_at` | Freshness, audit, date filters |
| `doc_type` / `department` | Metadata filtering (Sat Oct 24) and access control later (Phase 3) |

**Why strings and `"unknown"` defaults:** Chroma only accepts `str`, `int`, `float` or `bool` values: no `None`, no `datetime`.

**Advantages:** every answer is traceable; enables filtering and versioning without schema changes later.

**Trade-offs:** metadata is copied onto every chunk (small storage overhead); `doc_type` and `department` are placeholders until Wednesday's classifier fills them; ISO strings compare correctly only if every value has the same format and time zone.

> **Interviewer:** "Why store department on each chunk?"
> **You:** "Because filtering happens at chunk level, before similarity ranking. It's the hook for both scoped search and, later, access control: a Sales user's query can exclude HR chunks at the database level instead of trusting the prompt."

### D11. IDs as `{doc_hash}:{chunk_index}` (ADR-001 A)

**Context:** the old IDs, `{source}_chunk_{i}`, broke in three ways: files with the same name overwrote each other, renamed files were stored twice, and shrunk documents left orphan chunks behind.

**Decision:** `doc_hash = sha256(normalised text)[:12]`, and each chunk's ID is `f"{doc_hash}:{chunk_index}"`.

**Alternatives:** keep filename-based IDs; random UUIDs (never idempotent); a hash per chunk (identical paragraphs in two policies would collapse into one record and lose their source).

**Why:** the ID comes from the **content**, so the same content always gets the same ID, regardless of the filename.

**Advantages:** idempotent re-ingestion; filenames can't collide; every chunk is traceable to exactly one document version.

**Trade-offs**
- **Any edit changes every chunk ID**, so an edited document is fully re-embedded, even unchanged paragraphs.
- 48-bit truncation: collisions become likely only around 16 million documents.
- Normalisation (line endings, surrounding whitespace) is part of the contract: change it, and every hash changes.

**Revisit when:** large documents are edited often (move to per-chunk hashing with a document version map), or the corpus reaches millions of documents (use the full hash).

> **Interviewer:** "Why not UUIDs?"
> **You:** "A UUID is new on every run, so re-ingesting the same file would create duplicates. That's the opposite of idempotent. A content hash means the same input always maps to the same records. The price is that any edit gives a new hash, so the whole document is re-embedded, which is fine for short policies."

### D12. Replace the whole document when its content changes (ADR-001 B)

**Decision:** same source name with a different hash → remove all of that source's old chunks and store the new version (`replaced`).

**Alternatives:** keep every version (with a version field); upsert only (leaves orphans).

**Why:** for HR policies, an **outdated answer is worse than no answer**. The old leave policy must stop being searchable the moment the new one arrives.

**Advantages:** no stale chunks; the store always reflects the latest version.

**Trade-offs:** no history or audit trail of earlier versions; delete-then-insert isn't atomic (D14 reduces the risk).

**Revisit when:** compliance needs version history. Keep versions with an `is_current` flag, and filter on it.

> **Interviewer:** "What if someone needs last year's policy?"
> **You:** "Then 'replace' is the wrong rule. I'd keep every version with an `is_current` flag and filter on it by default. For a PoC answering 'what's the policy now', replacing guarantees nobody gets an outdated answer, and I wrote down that version history is the trigger to change it."

### D13. Same content under a different name is a `duplicate` (ADR-001 C)

**Decision:** if the hash already exists under another source, store nothing and return `duplicate` with `duplicate_of`.

**Alternatives:** store both copies (duplicate chunks fill the top-3 with the same text); overwrite (with A1's IDs, the second upload would silently relabel the first document's chunks).

**Why:** duplicate chunks waste the limited top-3 slots on identical evidence, and silent relabelling would be confusing.

**Advantages:** cleaner retrieval; the user gets a clear message ("same content as `leave.pdf`").

**Trade-offs:** only the first filename is recorded. If both names matter (two departments publishing the same document), the second isn't visible.

**Revisit when:** users need to see every name a document is published under. Then store a list of aliases.

> **Interviewer:** "A user uploads the same file under a new name. What happens?"
> **You:** "The hash matches an existing document under another name, so nothing is embedded or stored, and the UI says it's a duplicate of the original. Storing it twice would fill the top-3 results with identical text."

### D14. Embed the new version *before* deleting the old one

**Context:** Chroma has no transaction covering "delete old + insert new". If the old chunks are deleted and embedding then fails (Ollama down), the document disappears.

**Decision:** split and embed first; delete old chunks and upsert new ones only after embedding succeeds.

**Alternatives:** delete then embed (data loss on failure); write the new version first, then delete the old one (both versions briefly searchable, and this needs non-clashing IDs, which A1 provides).

**Advantages:** the slow, failure-prone step (the network call) happens while nothing has changed yet. An outage leaves the old version fully intact. Tested: a simulated outage kept every old chunk.

**Trade-offs:** a small window remains between delete and upsert (both are fast local operations); it isn't a true transaction; concurrent uploads of the same file can still interleave (LLD Session 20).

**Revisit when:** you move to a store with transactions (pgvector), or concurrent writers appear. Then use locking or versioned writes.

> **Interviewer:** "What if Ollama dies mid-update?"
> **You:** "I ordered the steps so that can't lose data. The embedding call, the slow part that can fail, runs before anything is deleted. If it fails, the old version is untouched. The remaining delete and upsert are fast local operations. A real transaction would need a store like Postgres."

### D15. One embedding call per document (batching)

**Decision:** send all of a document's chunks to `/api/embed` in one request.

**Alternatives:** one request per chunk.

**Advantages:** far fewer HTTP round trips; Ollama returns vectors in the same order as the inputs; one retry wrapper covers the whole document.

**Trade-offs:** a very large document makes one large request (memory, timeout); if it fails, the whole batch is retried.

**Revisit when:** documents get large. Then batch in groups of N chunks.

> **Interviewer:** "How would this scale to a 500-page manual?"
> **You:** "I'd batch in fixed-size groups, say 64 chunks, so each request is bounded, and I'd move ingestion into a background worker with a queue. That's the async design from HLD Session 6."

### D16. Ingest the default document once at startup

**Decision:** the CLI ingests before its question loop; Streamlit uses `@st.cache_resource` to ingest once per server process.

**Alternatives:** ingest on every question (slow, pointless); ingest on every Streamlit rerun (wasteful).

**Advantages:** the document is ready before the first question; thanks to idempotency, a restart costs two lookups and no embedding.

**Trade-offs:** in Streamlit, a document changed on disk while the server runs isn't re-ingested until restart.

> **Interviewer:** "Why not ingest on demand?"
> **You:** "The document doesn't change between questions, so re-embedding per question only adds latency. Ingestion runs once at startup, and because it's idempotent, a restart is nearly free."

---

## G5. Retrieval and generation

### D17. Top-3 dense retrieval, no reranking or keyword search yet

**Decision:** `n_results=3` from the vector index only.

**Alternatives:** top-5 or top-10; hybrid BM25 + dense search; retrieve 20 and rerank with a cross-encoder.

**Why for now:** about 330 tokens of evidence suits a small model's limited context window and attention. More chunks add noise the 3B model handles poorly. The upgrades are deliberately scheduled (hybrid search Sat Oct 24, reranking Sun Oct 25) so their effect can be **measured** against this baseline.

**Advantages:** low latency, small prompt, a simple baseline to compare against.

**Trade-offs**
- Answers spread across 4+ chunks get missed.
- Dense search is weaker on exact terms (policy codes, form names, acronyms).
- Top-k always returns 3 results, even irrelevant ones.

**Revisit when:** evaluation shows missed evidence, or exact-term questions fail. That's exactly what the hybrid and reranking sessions measure.

> **Interviewer:** "Why only 3 chunks?"
> **You:** "It's a precision–recall trade-off tuned to a small model: more chunks raise recall but add noise and tokens. I kept 3 as a measured baseline, and the next steps, hybrid search and a cross-encoder reranker, are evaluated against it rather than assumed to help."

### D18. Tag every chunk with `[Chunk ID: …]` in the context

**Decision:** build the context as `[Chunk ID: <id>]\n<text>`, joined by blank lines.

**Alternatives:** plain concatenated text; numbered snippets.

**Advantages:** evidence stays traceable after it's flattened into one string; the model can cite chunk IDs; `context_budget.py` measures exactly this format.

**Trade-offs:** a few extra tokens per chunk; chunk IDs (hashes) mean nothing to users, so the UI must translate them to filenames (Day 2 and Friday).

> **Interviewer:** "How does your answer trace back to its source?"
> **You:** "Every chunk enters the prompt with its ID, and the pipeline returns the IDs, texts, metadata and distances alongside the answer. The UI shows the file and chunk each answer came from."

### D19. A strict, nine-rule grounding prompt

**Decision:** a system prompt that requires: only the supplied context; no invented facts; cover every relevant cause; keep warnings; separate what's supported from what's unknown; say when information is insufficient; no outside knowledge; concise and structured. The question and context go in separate labelled sections of the user message.

**Alternatives:** a one-line "use the context"; few-shot examples; a fine-tuned model.

**Why:** small models drift into general knowledge. Making refusal and partial answers **explicit rules** turns "I don't know" into a required behaviour instead of a lucky one.

**Advantages:** fewer hallucinations; consistent refusals that evaluation can detect; partial answers are labelled as partial.

**Trade-offs:** a longer prompt (about 250 tokens per question); a prompt isn't a guarantee (small models still slip occasionally); over-strict wording can cause refusals when evidence is phrased differently from the question.

**Mitigations:** refusal detection in evaluation; visible sources for users to check.

**Revisit when:** acceptance shows refusals on answerable questions (too strict) or invented details (too loose).

> **Interviewer:** "How do you stop hallucinations?"
> **You:** "You can't fully stop them; you reduce and expose them. Retrieval supplies evidence, the prompt makes 'answer only from it, otherwise say it's insufficient' a hard rule, temperature is low, and every answer shows its sources so a user can check. Evaluation then measures refusal behaviour on questions that have no answer."

### D20. Temperature 0.2

**Decision:** `"options": {"temperature": 0.2}`.

**Alternatives:** the model default (around 0.8); 0.

**Why:** factual Q&A wants the most likely wording, not variety. Slightly above 0 avoids the occasional stiff or repetitive output some models produce at exactly 0.

**Advantages:** consistent answers; less improvisation.

**Trade-offs:** still not fully deterministic (outputs vary between runs); slightly flatter writing.

> **Interviewer:** "Why not temperature 0 for full determinism?"
> **You:** "Even at 0, model serving isn't perfectly deterministic, so tests must allow some variation anyway. 0.2 keeps answers focused while avoiding degenerate repetition. What matters more is that evaluation tolerates variation, which is why it checks evidence and refusal, not exact wording."

### D21. Streaming generation

**Decision:** `stream: true` on `/api/chat`, reading NDJSON lines and printing each piece as it arrives.

**Alternatives:** wait for the full response.

**Advantages:** the user sees output within moments instead of a frozen screen for 6–8 s; better perceived latency.

**Trade-offs**
- Total time is unchanged.
- More complex code: line parsing, and the "Assistant:" label printed outside the retry so it isn't repeated.
- A retry after partial output can repeat text.
- **Streamlit doesn't show the stream yet**: the pipeline prints to the terminal, and the UI shows a spinner instead.

**Revisit when:** wiring streaming through to the UI. That means a generator that yields pieces, plus `st.write_stream`.

> **Interviewer:** "Your answers take 7 seconds. Isn't that too slow?"
> **You:** "Total latency is mostly generation time on a local 3B model. Streaming fixes perceived latency: the first words arrive almost immediately. To cut real latency I'd use a faster or hosted model, generate shorter answers, or show the retrieved sources first while the answer streams."

### D22. Context budget: whole chunks only, stop at the first one that doesn't fit

**Decision (in `context_budget.py`):** add chunks in relevance order; measure each one exactly as formatted; never truncate a chunk; stop at the first chunk that would exceed the budget.

**Alternatives:** truncate the last chunk to fit; skip a large chunk and take a smaller, later one.

**Why:** a truncated chunk can cut a rule in half; skipping ahead would put a **less relevant** chunk in place of a more relevant one.

**Advantages:** relevance order is always respected; no half-evidence; the measurement is exact (wrapper and separators included).

**Trade-offs:** budget can go unused; characters are only a proxy for tokens; **not wired into the pipeline yet**.

> **Interviewer:** "What if retrieved chunks exceed the context window?"
> **You:** "I built a budgeter that keeps whole chunks in relevance order and stops at the first one that doesn't fit. Truncating could cut a policy clause in half, and skipping ahead would favour a less relevant chunk. In production I'd budget in tokens, not characters."

---

## G6. Reliability

### D23. Fail fast at import if Ollama isn't reachable

**Decision:** `GET /api/tags` when the module loads; on failure, print a clear message, log the details and `sys.exit(1)`.

**Alternatives:** discover the problem on the first question.

**Advantages:** misconfiguration is caught immediately, with an actionable message ("open the Ollama app, or run `ollama serve`").

**Trade-offs:** importing the module has side effects (a network call, possibly exiting), which forced the `SystemExit` guard in Streamlit (D33) and makes the module harder to test in isolation.

**Revisit when:** the code is restructured into a service (Day 3, FastAPI). Then move the check into an explicit startup or health check (`/health`) instead of import time.

> **Interviewer:** "Isn't calling `sys.exit` in an imported module bad practice?"
> **You:** "It is a trade-off. It gives a clear failure for the CLI, but it made the module awkward to import in Streamlit, where I had to catch `SystemExit`. In the FastAPI version I'm moving it into an explicit startup check and a `/health` endpoint, which is the cleaner design."

### D24. Retry policy: 3 attempts, exponential backoff with jitter, classified errors

**Decision:** retry connection errors, timeouts and 5xx responses up to 3 times, waiting about 1 s then 2 s plus 0–0.5 s of randomness. Fail immediately on 404 (model not pulled), other 4xx and unknown errors.

**Alternatives:** no retries; infinite retries; retry everything; a fixed delay.

**Why:**
- The first request after Ollama starts can fail while the model loads; a short retry hides that.
- Retrying a 4xx can't succeed, it just wastes time.
- Jitter stops many clients retrying in lockstep (a "thundering herd").
- A bound guarantees a clear failure within seconds.

**Advantages:** resilient to blips; fast, specific failure messages for real problems (the 404 message tells you to run `ollama pull`).

**Trade-offs:** worst case about 3 × 60 s timeouts before giving up; retrying is only safe because these calls are reads with no side effects; a retry after partial streamed output can repeat text.

**Revisit when:** there are many concurrent users (add a circuit breaker, HLD Session 7), or calls with side effects are added (they'll need idempotency keys, HLD Session 2 part 2).

> **Interviewer:** "Why not retry everything?"
> **You:** "Only transient errors can succeed on retry: timeouts, connection drops, 5xx. A 404 means the model isn't installed, and retrying just delays the real message. Backoff gives the server room to recover, jitter stops synchronised retries, and the bound means users get an answer or a clear error within seconds."

### D25. Short messages for users, full detail in logs (`PipelineError`)

**Decision:** every failure the user can see becomes a `PipelineError` with a plain-language message; the stack trace goes to the error log; `raise ... from e` keeps the root cause attached.

**Alternatives:** show raw exceptions; swallow errors.

**Advantages:** users see actionable text, not tracebacks; developers get full context; one exception type for callers to catch.

**Trade-offs:** messages must be maintained by hand; it's easy to over-generalise and hide useful detail from users.

> **Interviewer:** "How do you handle errors for non-technical users?"
> **You:** "Two audiences, two channels. Users get a short message that says what to do next. The full exception and stack trace go to an error log with the original cause chained, so debugging never depends on what the user saw."

### D26. Two dedicated, non-propagating loggers

**Decision:** an app log (a step-by-step narrative of each run) and an error log (failures only, with stack traces and file:line), each with its own named logger and `propagate = False`.

**Alternatives:** `print`; one combined log; `logging.basicConfig` (mixes in every library's logs).

**Advantages:** "what happened" is readable top to bottom; "why it failed" is in one place; no noise from httpx or SDK logs; every question, retrieved IDs and answer are recorded (the roadmap's "log everything from day one").

**Trade-offs:** two files to look at; plain-text logs, not structured JSON; no log rotation; logs contain user questions and answers, a privacy consideration for real HR data.

**Revisit when:** deploying (Phase 4). Then use structured JSON logs, trace IDs, rotation and retention rules, and redact personal data.

> **Interviewer:** "How would you debug a bad answer from yesterday?"
> **You:** "The app log records each question, the chunk IDs retrieved and the answer, so I can see whether retrieval or generation went wrong without re-running anything. In production I'd add trace IDs and structured logs so this can be queried."

### D27. One shared HTTP client with a 60-second timeout

**Decision:** a module-level `httpx.Client(base_url=..., timeout=60.0)` for every Ollama call.

**Alternatives:** a new client per request; no timeout; a short timeout.

**Advantages:** connection reuse; the base URL lives in one place; 60 s covers a cold model load, so the first request doesn't time out needlessly.

**Trade-offs:** a hung request blocks for up to 60 s per attempt; a single shared client isn't designed around async concurrency.

**Revisit when:** serving many users (async client, separate connect and read timeouts, shorter timeouts plus a circuit breaker).

> **Interviewer:** "Why such a long timeout?"
> **You:** "The first call after Ollama starts loads model weights into memory, which can take many seconds. A short timeout would fail that legitimate request. I'd split it into a short connect timeout and a longer read timeout in production."

---

## G7. Code structure

### D28. One core module that every entry point reuses

**Decision:** the CLI, Streamlit, the evaluation script and both test scripts all import functions from `rag_pipeline_e2e.py`; none reimplements retrieval or generation.

**Alternatives:** copy the logic into each script (Phase 1 did this, and `chroma_retrieval.py` duplicates its document list on purpose).

**Advantages:** what you test is what users run; a fix lands everywhere at once; behaviour can't drift between the UI and the evaluation.

**Trade-offs:** changing a function's signature breaks every caller. That happened: Day 1's refactor broke `evaluate_rag.py` until it was fixed. Import-time side effects affect every caller (D23).

> **Interviewer:** "How do you make sure your evaluation reflects production?"
> **You:** "The evaluation calls the exact functions the UI calls. There's no separate copy of the pipeline to drift. The cost is that signature changes ripple to every caller, so when I change a function I search for every call site."

### D29. Injecting the collection through a `target_collection` parameter

**Decision:** `ingest_document(..., target_collection=None)`; tests pass a throwaway collection.

**Alternatives:** always use a global collection; patch globals in tests (mocking).

**Advantages:** tests run against real Chroma without touching real data; the same code path serves both collections; this is dependency injection on a small scale (LLD Session 14).

**Trade-offs:** callers must pass the right collection. Read and write paths can end up with **different defaults** (ingestion defaults to uploads, retrieval to troubleshooting), which is a bug waiting to happen. ADR-002 (Day 2) decides this explicitly.

> **Interviewer:** "How do you test code that writes to a database?"
> **You:** "I pass the collection in as a parameter. Tests create a throwaway collection, run the real code against it, and delete it in a `finally` block. That tests real storage behaviour without risking real data or needing mocks."

### D30. A thin wrapper for the default document

**Decision:** `ingest_default_document()` reads the bundled file and calls the generic `ingest_document()` with the troubleshooting collection.

**Alternatives:** keep the old fixed-file function; make `ingest_document()` read files itself.

**Advantages:** one generic, testable core that takes text in and returns a result; each caller's specifics stay in a small wrapper; the CLI and UI kept working after the refactor.

**Trade-offs:** one more function to know about.

> **Interviewer:** "Why doesn't `ingest_document()` take a file path?"
> **You:** "Text arrives from different places: uploads, files on disk, tests, later SharePoint. Taking text keeps the core independent of where it came from. Reading files is the caller's job."

### D31. A typed `IngestResult` instead of a bare value

**Decision:** a dataclass with `source`, `doc_hash`, `status`, `chunk_count`, `duplicate_of`.

**Alternatives:** return nothing; return a status string; return a dict.

**Advantages:** callers get every fact they need without re-querying; field names are explicit; the UI maps `status` straight to a message; tests assert on fields.

**Trade-offs:** `status` is still a free-form string. An `Enum` would prevent typos.

> **Interviewer:** "How does the UI know what ingestion did?"
> **You:** "Ingestion returns a typed result: status, chunk count and, for duplicates, the original filename. The UI maps the status to a message, and tests assert on the same fields."

---

## G8. User interface

### D32. Streamlit for the PoC UI

**Decision:** a Streamlit chat app (`app.py`).

**Alternatives:**

| Option | Why not, for now |
|---|---|
| React + an API | Days of frontend work; not needed for a demo |
| Gradio | Excellent for quick model demos, less flexible for multi-page apps (it'll be added as a second demo on Day 4) |
| CLI only | Not usable by a non-technical stakeholder |

**Advantages:** pure Python; chat components, file upload and session state are built in; demo-ready in hours.

**Trade-offs:** the rerun-everything model needs care (guards, caching); not built for many concurrent users or fine-grained UI control; the UI and pipeline currently run in one process.

**Revisit when:** handing over to production (FastAPI backend, Day 3; a proper frontend if the customer needs one).

> **Interviewer:** "Would you ship Streamlit to production?"
> **You:** "For an internal tool with modest traffic, possibly. For a customer-facing product, no. I'd keep the logic behind a FastAPI service, which is what I'm doing next, so the UI can be replaced without touching the pipeline."

### D33. Catching `SystemExit` around the pipeline import

**Decision:** `try: from rag_pipeline_e2e import ...` / `except SystemExit:` / `except Exception:` → set the functions to `None` and show an error on the page.

**Why:** the pipeline's fail-fast `sys.exit` (D23) would otherwise stop the whole web server.

**Advantages:** the page stays up with a clear message; after starting Ollama, the next rerun retries the import automatically, because Python doesn't cache a module whose import failed.

**Trade-offs:** catching `SystemExit` is unusual and a sign that the import has side effects it shouldn't (fixed properly by D23's revisit).

> **Interviewer:** "Why catch `SystemExit`? That's a code smell."
> **You:** "It is, and I'd call it a workaround, not a design. It was caused by the pipeline exiting at import time. The proper fix is moving that check into an explicit startup or health check, which the FastAPI work does."

### D34. Chat history in session state, appended exactly once

**Decision:** keep `st.session_state.messages`; redraw it on every rerun; show the user's message first; append the assistant's message only once it's finished, success or error.

**Advantages:** history survives reruns; old answers are redrawn, never regenerated; a failed request stays visible instead of vanishing; no duplicate turns.

**Trade-offs:** history is lost on a page refresh (session state is per browser session); the pipeline only sees the current question, so there's no conversation memory yet.

> **Interviewer:** "Does your bot remember earlier questions?"
> **You:** "The UI shows history, but the pipeline only receives the current question, so follow-ups like 'what about it?' don't resolve yet. That's deliberate for the PoC; conversation memory is part of the agent work in Phase 3."

### D35. An extractor lookup table, with pypdf for PDFs

**Decision:** `EXTRACTORS = {"txt": ..., "md": ..., "pdf": ...}`, keyed by file extension. PDFs use `pypdf`.

**Alternatives:** an if/else chain; heavier PDF libraries; OCR.

**Advantages:** a new file type is one new entry; every type is validated the same way; pypdf is pure Python, easy to install.

**Trade-offs**
- Scanned (image-only) PDFs produce no text, because there's no OCR. They're caught and reported as "no extractable text".
- Tables and multi-column layouts can come out in a jumbled order.
- Markdown is ingested as raw text, including its syntax.

**Revisit when:** customers have scanned documents (add OCR) or complex layouts (use a layout-aware parser).

> **Interviewer:** "What happens with a scanned PDF?"
> **You:** "pypdf finds no text layer, so extraction returns nothing and the UI says the file has no extractable text. Nothing silently enters the index. Supporting scans would need OCR, which I'd add only if the customer's documents need it."

---

## G9. Quality and evaluation

### D36. An honest diagnostic evaluation (`REVIEW`, not `PASS`)

**Decision:** `evaluate_rag.py` checks whether expected phrases were **retrieved** and whether refusal language appears. Answerable cases get `REVIEW`, never `PASS`, because phrase matching can't prove an answer is correct.

**Alternatives:** exact-match answers (brittle with a non-deterministic model); LLM-as-judge or RAGAS (planned for Phase 4).

**Advantages:** cheap, fast and explainable; separates retrieval failures from generation failures; doesn't overstate what it proves.

**Trade-offs:** needs a human to review answers; refusal detection is substring matching, so unusual phrasings are missed; the cases are hand-written.

**Revisit when:** Phase 4 (RAGAS metrics: faithfulness, answer relevancy, context precision and recall; a golden dataset of 50+ questions).

> **Interviewer:** "How do you know your RAG system works?"
> **You:** "I separate the two failure points. Retrieval: did the expected evidence come back? Generation: did it answer or refuse correctly? My current checks are deliberately honest: they mark answers for review rather than claiming they're correct. The next step is RAGAS-style metrics on a golden dataset."

### D37. Tests run against real Chroma and real Ollama

**Decision:** `check_ingestion_idempotency.py` calls the real `ingest_document()`, with real embeddings, against a throwaway collection deleted in `finally`.

**Alternatives:** mocks for Chroma and the embedding call.

**Why:** idempotency is a property of the **storage behaviour** (what `get`, `delete` and `upsert` actually do). A mock only proves the code calls the functions you expected.

**Advantages:** proves the real behaviour; caught real issues (for example, checking that no embedding call happens on `unchanged`, by counting log lines).

**Trade-offs:** slower; needs Ollama running; depends on log message wording.

**Revisit when:** building a fast unit-test suite (LLD Session 19). Then add a fake embedding client for speed, and keep a few real-dependency tests as integration tests.

> **Interviewer:** "Why not mock the database?"
> **You:** "Because the thing I was testing, re-ingestion behaviour, lives in the database's semantics. A mock would only confirm my assumptions. I use a throwaway real collection for integration tests, and I'd add fast unit tests with fakes for the pure logic."

### D38. Firm PASS/FAIL acceptance verdicts with source checks

**Decision:** `run_acceptance.py` gives each case `PASS`, `FAIL` or `OBSERVE`. Answerable cases pass only if all expected evidence was retrieved **and** the expected file was among the sources; the scope case fails if an excluded file leaks in; the ambiguous case is only observed.

**Alternatives:** reuse `evaluate_rag.py`'s REVIEW statuses.

**Why:** a milestone demo needs a yes/no answer to "does upload → answer work?", and the source check proves *which file* the evidence came from.

**Advantages:** a clear go/no-go; catches retrieval-scope leaks that wording checks would miss.

**Trade-offs:** stricter than the evidence really proves (phrase matching still can't confirm correctness); can't run until Day 2's code exists.

> **Interviewer:** "How did you sign off the PoC?"
> **You:** "An acceptance suite on a known HR corpus: answerable questions must cite the right file, unanswerable ones must be refused, and a scoped search must never retrieve an excluded document. Ambiguous questions are recorded, not scored, because there's no single correct behaviour."

### D39. Save results after every case

**Decision:** both runners rewrite the full results file after each case; acceptance results are dated (`acceptance_<date>.json`).

**Alternatives:** write once at the end.

**Advantages:** a crash halfway keeps every earlier result; daily acceptance files allow comparison across days, which is how regressions are spotted.

**Trade-offs:** more writes (negligible here); the evaluation file is still overwritten on each run.

> **Interviewer:** "How would you spot a regression?"
> **You:** "Acceptance results are saved per day, so I can compare today's run with yesterday's case by case. A case that flips from PASS to FAIL after a change points straight at the regression."

---

## G10. Decisions still to be made (and when)

| Open decision | Options | When |
|---|---|---|
| Upload dedupe in the UI, retrieval scope, default collections (ADR-002) | Session-state guard; multiselect scope; consistent defaults | Day 2 (today) |
| How to show confidence | Raw distance; evidence-strength label; none | Fri Oct 23 |
| Hybrid search weighting | RRF vs a weighted α blend | Sat Oct 24 |
| Reranking | On or off; how many candidates | Sun Oct 25 |
| Sync vs async ingestion in the API | Inline; `BackgroundTasks`; a queue | Wed Oct 21 – Thu Oct 22 |
| Where the Ollama health check lives | Import time vs `/health` endpoint | Wed Oct 21 (FastAPI) |
| Task prefixes for nomic | Add `search_document:` / `search_query:` | Measure during Sat Oct 24's evaluation |

---

# Part H: Code Flow, File by File

What actually happens, in order, when each file runs: which function is called first, what it does in a line or two, what's called next, and how it ends.

**How to read the arrows:** `A()` → `B()` means A calls B. Indented steps happen *inside* the step above them.

> **Two kinds of file:**
> - **Scripts** (the Phase 1 files) run top to bottom as soon as you start them. They have no `main` function.
> - **Modules** (`rag_pipeline_e2e.py`, `context_budget.py`) define functions that other files call. Their top-level code still runs once, the first time they're imported.

## H1. `src/rag_pipeline_e2e.py` (the core pipeline, run as the CLI)

**Run:** `python src/rag_pipeline_e2e.py`

```mermaid
flowchart TD
    A["Import-time setup<br/>HTTP client · loggers · Ollama check · Chroma"] --> B["run_interactive_session()"]
    B --> C["ingest_default_document()"]
    C --> D["ingest_document()<br/>→ unchanged / ingested / replaced"]
    D --> E["Loop: read a question"]
    E -- "exit" --> Z["End"]
    E -- "question" --> F["answer_question()"]
    F --> G["retrieve_context()<br/>embed question → Chroma query → context"]
    G --> H["generate_answer()<br/>stream answer from llama3.2"]
    H --> I["Log question, chunk IDs, answer"]
    I --> E
```

### Phase 1: when the file loads (runs once, top to bottom)
1. **Imports:** `hashlib`, `json`, `logging`, `httpx`, `chromadb`, the text splitter, and so on.
2. **Constants:** the Ollama URL, `EMBEDDING_MODEL = "nomic-embed-text"`, `GENERATION_MODEL = "llama3.2:3b"`.
3. **`http_client = httpx.Client(...)`:** one shared connection to Ollama, with a 60-second timeout.
4. **Logging setup:** creates `logs/` and two loggers. `app_logger` writes the step-by-step story; `error_logger` writes failures with stack traces. Logs "Pipeline starting up."
5. **Fail-fast check:** `http_client.get("/api/tags")` asks Ollama if it's running.
   - **Fails:** print a friendly message, log the error, `sys.exit(1)`. **The program ends here.**
   - **Succeeds:** log it and continue.
6. **Chroma:** `chromadb.PersistentClient(path=src/chroma_data)` opens the on-disk database, then `get_or_create_collection("api_troubleshooting_chunks_local")` gives `collection` and `get_or_create_collection("uploaded_documents_local")` gives `uploaded_collection`.
7. **Definitions only, nothing runs yet:** `PipelineError`, the retry settings, `call_with_retries`, `embed_texts`, `DOCUMENT_PATH`, `splitter` (500/50), `compute_doc_hash`, `IngestResult`, `ingest_document`, `ingest_default_document`, `retrieve_context`, `generate_answer`, `answer_question`, `run_interactive_session`.
8. **`if __name__ == "__main__":`** is true only when you run the file directly (not when it's imported), so it calls **`run_interactive_session()`**.

### Phase 2: `run_interactive_session()` (setup)
1. Prints a banner: the document name and both model names.
2. Calls **`ingest_default_document()`**:
   1. Reads `data/api_troubleshooting.txt` from disk.
   2. Calls **`ingest_document(text, "api_troubleshooting.txt", target_collection=collection)`**:
      1. **Validate:** empty text raises `PipelineError`.
      2. **`compute_doc_hash(text)`:** normalise line endings and whitespace, SHA-256, keep the first 12 characters.
      3. **`collection.get(where={"doc_hash": ...})`:** is this content stored under a *different* name? If so, return `duplicate`.
      4. **`collection.get(where={"source": ...})`:** is this exact version already stored? If so, return **`unchanged`** (the normal case now, with no embedding).
      5. Otherwise: **`splitter.split_text()`** → build the 7 metadata fields → build the IDs `doc_hash:i`.
      6. **`embed_texts(chunks)`** → **`call_with_retries(make_request)`** → `POST /api/embed` → one vector per chunk.
      7. **`collection.delete(ids=old_ids)`** if there was an old version → **`collection.upsert(...)`**.
      8. Return an **`IngestResult`**.
   3. The result is logged.
3. If ingestion raised `PipelineError`: print the message and `sys.exit(1)`. **The program ends**, because there's nothing to answer from.
4. Prints "Enter your question (or type 'exit' to quit)".

### Phase 3: the question loop (repeats until `exit`)
1. **`input("You: ")`** waits for the user.
   - Blank input: ask again.
   - `exit` or `quit`: print "Session ended." **The program ends.**
2. Calls **`answer_question(question)`**:
   1. **`retrieve_context(question)`**:
      1. **`embed_texts([question])`** → **`call_with_retries`** → `POST /api/embed` returns the question's vector.
      2. **`collection.query(query_embeddings=[vector], n_results=3, include=[documents, metadatas, distances])`** returns the 3 nearest chunks.
      3. Unpacks the results (`[0]` = the first query's results) and builds the context `"[Chunk ID: …]\n<text>"`, joined by blank lines.
      4. Returns the context plus the IDs, texts, metadatas and distances.
   2. **`generate_answer(question, context)`**:
      1. Builds the 9-rule system prompt and a user message with separate `Context:` and `User Question:` sections.
      2. Prints `Assistant: ` once.
      3. **`call_with_retries(run_stream)`** → **`run_stream()`** → `POST /api/chat` with `stream: true` and temperature 0.2. It reads one JSON line at a time, prints each piece of text as it arrives, and joins the pieces.
      4. Returns the full answer.
   3. Returns the answer plus the four evidence lists.
3. If `answer_question` raised `PipelineError`: print a friendly message and **go back to step 1**. One failed question doesn't end the session.
4. Logs the question, retrieved chunk IDs and answer to the app log, then **goes back to step 1**.

## H2. `app.py` (the Streamlit UI)

**Run:** `streamlit run app.py`

> **Remember:** Streamlit runs this whole file from top to bottom **on every interaction** (an upload, a click, a question). The steps below happen on *every* run, except where a cache or session state skips them.

```mermaid
flowchart TD
    A["Page setup + session_state.messages"] --> B["Import pipeline<br/>(first run only, then cached)"]
    B --> C["ensure_document_ingested()<br/>(first run only, cache_resource)"]
    C --> D["Upload section<br/>extract text from each file"]
    D --> E["Chat section<br/>redraw history"]
    E --> F{"New question<br/>submitted?"}
    F -- no --> G["End of run<br/>wait for next interaction"]
    F -- yes --> H["answer_question()<br/>show answer + evidence"]
    H --> G
    G -.->|"any interaction"| A
```

1. **Page setup:** `st.set_page_config(...)` sets the title and layout.
2. **Chat memory:** if `"messages"` isn't in `st.session_state`, create an empty list. On later runs it already exists, so history is kept.
3. **Title and intro text** are drawn.
4. **Find the pipeline:** add `src/` to `sys.path` so Python can import from it.
5. **Import the pipeline:** `from rag_pipeline_e2e import answer_question, ingest_default_document, ingest_document, PipelineError`.
   - **First run:** this executes H1's whole Phase 1 (HTTP client, loggers, Ollama check, Chroma).
   - **Later runs:** Python reuses the already-imported module, so nothing re-runs.
   - **`SystemExit`** (Ollama down): set the functions to `None` and save a friendly error message. The page stays up.
   - **Any other exception:** same handling, with that error's message.
6. **`ensure_document_ingested()`:** decorated with `@st.cache_resource`, so it runs **once per server process**. It calls **`ingest_default_document()`** (H1 Phase 2, step 2), which returns `unchanged`. On later runs Streamlit returns the cached result without calling it again.
   - Success sets `PIPELINE_READY = True`; a `PipelineError` saves an error message instead.
7. **Definitions:** `extract_text_from_txt`, `extract_text_from_md`, `extract_text_from_pdf`, the `EXTRACTORS` lookup table, `get_file_extension`.
8. **Upload section:** `st.file_uploader(...)` returns the files currently selected (on every run). For each file:
   1. `get_file_extension(name)` → `uploaded_file.getvalue()` gives the raw bytes.
   2. Empty file → error, skip. Unsupported extension → error, skip.
   3. **`EXTRACTORS[ext](bytes)`** extracts the text (PDFs go through `pypdf`, page by page). An exception → error, skip.
   4. No text after stripping → warning, skip.
   5. Otherwise add `{filename, text}` to `extracted_documents` and show a success message.
9. Saves `extracted_documents` to `st.session_state`. *(Today nothing indexes them; that's Day 2.)*
10. **Chat section:** if `PIPELINE_READY` is false, show the error.
11. **Definitions:** `render_message_body` (an answer or error, plus the evidence expander) and `render_message` (wraps it in a chat bubble).
12. **Redraw history:** loop over `st.session_state.messages` → **`render_message()`** for each one.
13. **`st.chat_input(...)`** returns the question **only on the run where the user pressed Enter**; otherwise `None`.
14. **If there's a new question:**
    1. Append the user's message to history and draw it straight away.
    2. Open an assistant chat bubble:
       - Pipeline not ready: the message is an error.
       - Otherwise, inside a spinner: **`answer_question(question)`** (H1 Phase 3, step 2).
         - `PipelineError`: an error message.
         - Success: build an `evidence` list (chunk ID, text, distance) and make an assistant message with the answer and evidence.
    3. **`render_message_body()`** draws it inside the bubble.
    4. Append the assistant message to history, **once**.
15. **End of run.** Streamlit waits. The next interaction starts again from step 1.

## H3. `src/llm_client.py` (Phase 1: embeddings and cosine similarity)

**Run:** `python src/llm_client.py`
1. **Silence noise:** `warnings.filterwarnings("ignore")` and lower the Google SDK logger level. This must happen before the SDK import.
2. **Import** `httpx`, `dotenv`, `google.genai`, `pydantic`.
3. **`load_dotenv()`** reads `.env` → `os.getenv("GEMINI_API_KEY")`. Missing → `RuntimeError`, **the program ends**.
4. **`genai.Client(api_key=...)`** creates the Gemini client.
5. **Defines `cosine_similarity(A, B)`**: a dot product divided by the vector lengths, returning 0.0 for a zero vector.
6. **Builds the `documents` list:** 10 short support-ticket texts.
7. **`client.models.embed_content(model="gemini-embedding-2", contents=texts)`**: one batched call for all 10.
8. Converts each result to a `np.array` and stores it on its document.
9. **Embeds the query** "Why is my API responding slowly?" with the same model.
10. **Loops over every document:** `cosine_similarity(query, doc)` → stores and prints the score and text. **End.** (It prints scores but doesn't rank them; ranking comes in the next file.)

## H4. `src/basic_rag_pipeline.py` (Phase 1: the smallest complete RAG loop)

**Run:** `python src/basic_rag_pipeline.py`
1. **Logging:** creates `logs/rag_pipeline.log` with a dedicated, non-propagating logger.
2. **`load_dotenv()`** → read the API key (missing → `RuntimeError`, end) → **`genai.Client`**.
3. **Builds `documents`** (the same 10 texts).
4. **`embed_content(...)`** embeds all 10 in one call, stored as numpy arrays.
5. **Embeds the query** "Why does the API respond slowly?".
6. **Defines `cosine_similarity`.**
7. **Scores every document:** a loop calls `cosine_similarity(query, doc)` and stores `doc["similarity"]`.
8. **Ranks:** `sorted(..., reverse=True)[:3]` keeps the top 3.
9. **Builds the context:** `"Document {id}: {text}"` lines.
10. **Builds the prompt:** a system instruction (answer only from context, otherwise say it's insufficient) plus `Context:` / `User Question:`.
11. **`client.models.generate_content(model=..., contents=prompt, config={system_instruction, temperature: 0.2})`** gets the answer.
12. **Prints the answer.**
13. **Logs** the query, the retrieved IDs and the answer. **End.**

## H5. `src/chroma_retrieval.py` (Phase 1: vector database + metadata filters)

**Run:** `python src/chroma_retrieval.py`
1. **`load_dotenv()`** → read the key → **`genai.Client`**.
2. **Builds `documents`** with an optional `category` field (performance, authentication, deployment).
3. **`embed_content(...)`** embeds all 10, stored as numpy arrays.
4. **`chromadb.PersistentClient(path=src/chroma_data)`** → **`get_or_create_collection("technical_documents")`** → prints the name and current count.
5. **Prepares parallel lists:** `ids` (as strings), `embeddings` (`.tolist()`), `metadatas` (`{"category": ...}`, or `None` when there's no category).
6. **`collection.upsert(ids, documents, embeddings, metadatas)`** stores them; re-running doesn't duplicate.
7. **Embeds the query** "Why does my API respond slowly?".
8. **`collection.query(..., n_results=3, where={"category": "performance"})`** → prints the distances, IDs and texts.
9. **Compares filters** with 4 more `query()` calls: no filter, `category = authentication`, `$in [performance, deployment]`, `$ne authentication`. Prints the IDs for each. **End.**

## H6. `src/document_chunking.py` (Phase 1: real file → chunks → Chroma)

**Run:** `python src/document_chunking.py`
1. **Creates `splitter`:** `RecursiveCharacterTextSplitter(500, 50, ["\n\n", "\n", ". ", " "])`.
2. **Reads** `data/api_troubleshooting.txt`.
3. **`splitter.split_text(document)`** gives a list of chunk strings.
4. **Builds `chunk_records`:** each chunk plus metadata `{source, chunk_index, total_chunks}`.
5. **Flattens** them into parallel lists: `chunk_texts`, `chunk_ids` (`api_troubleshooting.txt_chunk_<i>`, the old ID scheme) and `chunk_metadatas`.
6. **`load_dotenv(...)`** → key → **`genai.Client`**.
7. **Wraps each chunk** in `types.Content(role="user", parts=[...])`, the shape the SDK expects for batch embedding.
8. **`embed_content(...)`** embeds every chunk in one call.
9. **`PersistentClient`** → **`get_or_create_collection("api_troubleshooting_chunks")`** → **`collection.upsert(...)`** stores everything.
10. **Test retrieval:** wraps 3 test questions the same way → one batched `embed_content` call.
11. **For each question:** `collection.query(..., n_results=3, include=[documents, metadatas, distances])` → prints each result's ID, source, distance and text. **End.**

## H7. `src/verify_chroma.py` (Phase 1: check that the stored data is real)

**Run:** `python src/verify_chroma.py`
1. **`PersistentClient(path=src/chroma_data)`** opens the same database.
2. **`client.get_collection("api_troubleshooting_chunks")`** opens the Gemini-era collection. It **fails loudly** if the collection doesn't exist (deliberately not `get_or_create`).
3. Prints the name and count.
4. **`collection.get(limit=3, include=[documents, metadatas])`** spot-checks records (a plain lookup, not a similarity search).
5. **`collection.get(include=[documents, metadatas, embeddings])`** reads **everything**.
6. **`count_before = collection.count()`.**
7. **`collection.upsert(...)`** with exactly the same records.
8. **`count_after = collection.count()`.** Equal counts prove upsert overwrote rather than duplicated. **End.**

## H8. `src/context_budget.py` (utility module)

**Imported by:** nothing yet. **Run directly:** `python src/context_budget.py`
1. **When loaded:** defines `DEFAULT_MAX_CONTEXT_CHARS = 1500`, `CHUNK_TEMPLATE`, `CHUNK_SEPARATOR`, `_format_chunk()` and `build_context_with_budget()`. Nothing else runs.
2. **When run directly** (`__main__`):
   1. Builds 4 sample chunks of 400 characters each.
   2. Calls **`build_context_with_budget(sample_chunks, 1500)`**, which loops over the chunks in order. For each: **`_format_chunk()`** wraps it as `[Chunk ID: …]` → measures the candidate context including the separator → if it's over budget, **stop**; otherwise keep it.
   3. Prints the selected IDs (`doc_1`, `doc_2`, `doc_3`), the length (1258) and `Within budget: True`. **End.**

## H9. `src/evaluate_rag.py` (diagnostic evaluation)

**Run:** `python src/evaluate_rag.py`
1. **`from rag_pipeline_e2e import answer_question, ingest_default_document, PipelineError`** runs H1's Phase 1 (setup and the Ollama check).
2. **Sets paths:** `data/rag_evaluation_cases.json` and `logs/rag_evaluation_results.json`.
3. **`__main__`** → **`run_evaluation()`**:
   1. **`load_evaluation_cases()`** reads the JSON and checks it's a list where every case has `id`, `question`, `expected_outcome`, `expected_evidence` and `expect_refusal`.
   2. Prints a header.
   3. **`ingest_default_document()`** returns `unchanged`. A `PipelineError` records an infrastructure error, **`save_results()`**, and **stops**.
   4. **For each case:**
      1. **`answer_question(case["question"])`** (H1 Phase 3, step 2).
         - `PipelineError`: record `INFRASTRUCTURE_ERROR` for this case, **`save_results()`**, continue to the next case.
      2. **`evaluate_case(...)`**:
         1. **`normalize_text()`** on all the retrieved text and on the answer.
         2. Counts which `expected_evidence` phrases appear, giving the coverage.
         3. Checks the answer for any refusal phrase.
         4. Picks the status in priority order (FAIL / PASS / REVIEW).
         5. Returns every signal.
      3. Appends the result → **`save_results()`** rewrites the JSON file.
   5. **`print_summary()`** counts PASS / FAIL / REVIEW / infrastructure errors. **End.**
4. If loading the cases failed (`OSError`, `ValueError`, `JSONDecodeError`), print "setup failed". **End.**

## H10. `src/check_ingestion_idempotency.py` (Day 1 ingestion checks)

**Run:** `python src/check_ingestion_idempotency.py`
1. **Imports from the pipeline** (`ingest_document`, `compute_doc_hash`, `chroma_client`, `PipelineError`, `splitter`, `APP_LOG_FILE`), which runs H1's Phase 1.
2. **Defines `SAMPLE_TEXT`** (a remote-work policy) and **`EDITED_TEXT`** (the same text plus one paragraph).
3. **Defines `count_embedding_log_lines()`**, which counts the "Embedding … chunks" lines in the app log.
4. **`main()`**:
   1. **`chroma_client.get_or_create_collection("test_ingestion_tmp")`** creates a throwaway collection.
   2. **Check 1:** `ingest_document(SAMPLE_TEXT, "day1_sample.txt", ...)` → expect `ingested` with the expected chunk count. Saves the hash.
   3. **Check 2:** count log lines → ingest the same text again → count again. Expect `unchanged`, the same chunk count, and **zero new embedding lines**.
   4. **Check 3:** ingest `EDITED_TEXT` under the same name → expect `replaced`. Then `get(where={$and: [source, old hash]})` must return no IDs.
   5. **Check 4:** ingest `EDITED_TEXT` as `day1_copy.txt` → expect `duplicate`, `duplicate_of="day1_sample.txt"`, and no new embedding.
   6. **Check 5:** ingest `"   "` → expect `PipelineError`.
   7. Each check catches its own failure, prints PASS or FAIL, and moves on.
   8. **`finally`:** `chroma_client.delete_collection("test_ingestion_tmp")`, even if something crashed.
   9. Prints "N/5 checks passed". Any failure → `sys.exit(1)`. **End.**

## H11. `src/run_acceptance.py` (Day 2 acceptance harness)

**Run:** `python src/run_acceptance.py`. **Today it stops at step 3 with an `ImportError`**, until Day 2 creates `text_extraction.py` and adds the `answer_question` parameters.
1. **Imports from the pipeline** (`answer_question`, `ingest_document`, `uploaded_collection`, `PipelineError`), which runs H1's Phase 1.
2. **`from evaluate_rag import evaluate_case`** reuses the evaluation scoring.
3. **`from text_extraction import extract_text`** fails today.
4. **Sets paths:** the corpus folder, the 3 filenames, the cases file, and `logs/acceptance_<today>.json`.
5. **`__main__`** → **`run_acceptance()`**:
   1. **`load_acceptance_cases()`** reads and validates the 9 cases (the evaluation fields plus `expected_source`).
   2. **`ingest_corpus()`**: for each of the 3 files, `read_bytes()` → **`extract_text(filename, bytes)`** → **`ingest_document(text, filename, target_collection=uploaded_collection)`** → prints the status. A `PipelineError` records an infrastructure error and **stops**.
   3. **For each case:**
      1. **`answer_question(question, target_collection=uploaded_collection, sources=case["sources"])`**. A `PipelineError` records an infrastructure error and continues.
      2. **`evaluate_case(...)`** gives the coverage and refusal signals.
      3. **`check_sources(case, retrieved_metadatas)`**: was the expected file retrieved? Did any excluded file leak in?
      4. **`determine_acceptance_status(...)`** returns OBSERVE, FAIL or PASS (rules in C18).
      5. Prints the details → **`save_results()`**.
   4. **`print_summary()`** counts PASS / FAIL / OBSERVE / infrastructure errors and lists failed cases. **End.**

## H12. How the files call each other

```mermaid
flowchart LR
    APP["app.py"] --> CORE["rag_pipeline_e2e.py"]
    EVAL["evaluate_rag.py"] --> CORE
    CHECK["check_ingestion_idempotency.py"] --> CORE
    ACC["run_acceptance.py"] --> CORE
    ACC --> EVAL
    ACC -.->|"Day 2"| TX["text_extraction.py<br/>(not created yet)"]
    CORE --> OLL["Ollama"]
    CORE --> CHR[("Chroma")]
    P1["Phase 1 scripts<br/>llm_client · basic_rag_pipeline<br/>chroma_retrieval · document_chunking"] --> GEM["Gemini API"]
    P1 --> CHR
    VER["verify_chroma.py"] --> CHR
    CB["context_budget.py<br/>(standalone)"]
```

**Takeaway:** every current entry point goes through `rag_pipeline_e2e.py`. The Phase 1 scripts are independent learning steps that still call Gemini and use the old Gemini-era collections.
