# Business Knowledge Assistant

**Ask questions about your company's policies and get an answer drawn only from those documents, with the exact sources shown, or an honest "I don't know".**

A proof-of-concept RAG (retrieval-augmented generation) system built as a Forward Deployed Engineer prototype. It runs **fully locally**: no API keys, no cloud, no documents leave the machine.

![How the system works](docs/system-explainer.png)

---

## For stakeholders (no technical background needed)

### What it does
- You **upload policy documents** (PDF, Markdown or plain text) on the **Documents** page.
- You **ask questions in plain language** on the **Ask** page, for example *"How many days of annual leave do I get?"*
- The assistant finds the passages that best match your question, answers **only from those passages**, and **shows you which file and section the answer came from**.
- If the documents don't cover your question, it says so instead of guessing.

### How to read an answer

| You see | It means |
|---|---|
| 🟢 **Strong evidence** | A passage closely matching your question was found. Still check the cited source before acting on anything important. |
| 🟡 **Partial evidence** | Some related text was found, but it may not fully answer the question. Read the sources. |
| 🔴 **Weak evidence** or the **"I couldn't find this" card** | The documents probably don't cover this. Rephrase, check that the right documents are selected in **Search in**, or ask HR. |
| **Sources** panel | The exact file and section each answer is based on. This is how you verify an answer. |

The evidence badge measures **how closely the best passage matches your question**. It is **not** a guarantee that the answer is correct.

### When to double-check with a person
Anything involving **money, legal consequences or termination**: always read the cited policy, or confirm with HR.

### What it can't do (yet)
- Answer questions that need **personal data** (for example your leave balance). That belongs in the HR system, not a document search.
- Read **scanned PDFs** (images of text): there's no OCR.
- Enforce **who may see which document**. Filters narrow the search, but they aren't access control yet.
- Remember earlier questions in a conversation: each question is answered on its own.

The full guide is in [`docs/stakeholder-guide.md`](docs/stakeholder-guide.md).

---

## For engineers

### Architecture (one paragraph)
A **FastAPI** backend (`src/api.py` → `src/rag_service.py`) owns all the logic; **Streamlit** (`app.py` + `pages/`) and **Gradio** (`gradio_app.py`) are thin clients that only call the API over HTTP.
- **Ingestion** extracts text, classifies department and document type with a structured-output LLM call, splits the text into 500-character chunks, embeds them with `nomic-embed-text` and stores them in **Chroma**. Chunk IDs are content-hash based, so re-uploads are **idempotent** (`ingested` / `unchanged` / `replaced` / `duplicate`).
- **Retrieval** applies metadata filters (sources, department, document type, upload date), then dense search (default), with BM25, RRF, α-blend and cross-encoder reranking available as measured opt-ins.
- **Generation** uses `llama3.2:3b` through **Ollama**, with a strict grounding prompt, refusal detection and an evidence-strength label.

Deep dive: the **Project Bible** ([`docs/project-explained.md`](docs/project-explained.md)) and the **architecture decision records** ([`docs/adr.md`](docs/adr.md), ADR-001 to ADR-008).

### Prerequisites
- Python 3.13
- [Ollama](https://ollama.com) running locally, with both models pulled:
  ```bash
  ollama pull nomic-embed-text
  ```
  ```bash
  ollama pull llama3.2:3b
  ```

### Setup
```bash
python -m venv .venv
```
```bash
source .venv/bin/activate
```
```bash
pip install -r requirements.txt
```

### Run

**1. The API** (required by both UIs):
```bash
uvicorn api:app --app-dir src
```
Check it: `http://127.0.0.1:8000/health` should return `"ollama": "up"`. Interactive API docs are at `http://127.0.0.1:8000/docs`.

**2a. The Streamlit app** (Home, Ask, Documents, How it works):
```bash
streamlit run app.py
```

**2b. Or the Gradio chat demo** (same backend, no changes needed):
```bash
python gradio_app.py
```

### API

| Method | Path | Purpose | Status codes |
|---|---|---|---|
| `GET` | `/health` | Ollama + index status | `200` up · `503` degraded |
| `POST` | `/documents` | Upload a file (multipart `file`, optional `department` / `doc_type` form fields) | `201` new or replaced · `200` unchanged or duplicate · `415` unsupported type · `422` no extractable text |
| `GET` | `/documents` | List indexed documents (+ metadata) | `200` |
| `DELETE` | `/documents/{source}` | Remove a document's chunks | `204` · `404` |
| `POST` | `/ask` | Ask a question (optional `sources`, `department`, `doc_types`, `uploaded_after_ts`, `retrieval_mode`, `alpha`) | `200` · `409` nothing indexed · `422` invalid · `503` model unavailable |

Errors use one shape: `{"error": {"type": "...", "message": "..."}}` (ADR-003).

### Quality: what's measured, and current results

| What | How to run | Latest result |
|---|---|---|
| End-to-end acceptance (9 cases: answerable, unanswerable, ambiguous, scope) | `python src/run_acceptance.py` | **8 PASS + 1 OBSERVE** (the ambiguous case isn't scored), Nov 1, 2026 |
| Retrieval quality (24 cases: 12 exact-term, 12 paraphrase) | `python src/eval_retrieval.py` | Dense: **Hit@3 1.000, MRR 0.938**; BM25 alone: Hit@3 0.875. Dense stays the default (ADR-005) |
| Reranking (cross-encoder) | `python src/eval_retrieval.py` (reranking setups) | No Hit@3 gain on this set; **+1.1 to 3.9 s p95**, so it's **rejected as the default**, kept as an opt-in (ADR-007) |
| Document classifier | `python src/eval_classifier.py` | Department **9/9**, document type **8/9** with a few-shot prompt (ADR-008) |
| Ingestion idempotency, filters, hybrid search, API error mapping, reranker, refusal checks | `python src/check_*.py` | 92/92 checks passed in the Nov 1, 2026 regression run |

**Honest limits of these numbers:** the evaluation sets are small (9 and 24 cases), so one flipped case moves a score by 4–11 points. A 50+ question golden dataset is planned for Phase 4.

### Project layout
```text
app.py, pages/          Streamlit UI (thin client)
gradio_app.py           Gradio UI (thin client)
src/api.py              FastAPI endpoints + error handlers
src/rag_service.py      Service layer (ask, ingest, list, delete, evidence strength)
src/rag_pipeline_e2e.py Core pipeline: ingestion, retrieval, generation, retries, logging
src/retrievers.py       Retriever protocol + dense / BM25 / fusion implementations
src/hybrid_retrieval.py Retrieval modes, fusion, reranking entry point
src/doc_classifier.py   Department / document-type classifier (structured output)
src/text_extraction.py  TXT / MD / PDF extraction
data/test_corpus/       9 sample policy documents used by the evaluations
docs/                   ADRs, Project Bible, stakeholder guide, discovery, patterns, diagrams
```

### Known technical limitations
- Single node, local disk (`src/chroma_data/`), so it can't scale horizontally as is (needs a shared vector store).
- No authentication or per-document access control.
- Answer latency is about 6–8 s on a local 3B model (streaming isn't wired through to the UIs yet).
- Metadata-only updates of an unchanged document aren't applied (recorded in ADR-001).
