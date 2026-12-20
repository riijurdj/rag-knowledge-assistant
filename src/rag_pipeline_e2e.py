# ==========================================================================
# End-to-end RAG pipeline (fully local):
# Document chunking + ingestion -> User question -> Query embedding ->
# Chroma retrieval -> Context construction -> Local LLM generation
# (streamed) -> Grounded answer
#
# This pipeline was originally built against Gemini (embeddings +
# generation) and has since been migrated to run entirely locally via
# Ollama: embeddings come from nomic-embed-text, answer generation from
# llama3.2:3b, both served by Ollama's local HTTP API at
# http://localhost:11434. There is no Gemini dependency, no API key, and
# no internet access required once the models are pulled.
#
# Why a full rebuild of the Chroma collection was required: Chroma stores
# raw vectors with no record of which model produced them. Vectors from
# two different embedding models do not live in the same coordinate
# space, even if their dimensions happened to match (they don't here:
# Gemini's gemini-embedding-2 produced 3072-dim vectors, nomic-embed-text
# produces 768-dim vectors) - mixing them, or querying old vectors with a
# new model's query embedding, would silently produce meaningless
# similarity scores. This pipeline uses a NEW collection name
# ("api_troubleshooting_chunks_local") rather than overwriting the old
# Gemini-backed collection, so both remain available side by side.
#
# On top of the base RAG flow, this file keeps the production-style
# hardening built earlier:
# - Two separate log files: a step-by-step app log, and a full-stack-trace
#   error log (see the "Logging" section below).
# - Bounded retries with exponential backoff for transient failures
#   (connection errors, 5xx responses from Ollama), with a short,
#   human-readable message on final failure instead of a raw traceback
#   (see call_with_retries).
# - Streamed generation, so the answer prints as it's produced instead of
#   the terminal looking frozen until the whole response is ready.
# ==========================================================================

import hashlib
import json
import logging
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import chromadb
import httpx
from langchain_text_splitters import RecursiveCharacterTextSplitter

from retrieval_filters import build_where_filter

OLLAMA_BASE_URL = "http://localhost:11434"
EMBEDDING_MODEL = "nomic-embed-text"
GENERATION_MODEL = "llama3.2:3b"

# A single shared client for every call to Ollama's local API. Unlike the
# old Gemini client, there's no API key, no IPv4-forcing, no IPv6
# black-hole workaround needed - this is a plain localhost connection.
# A timeout is still worth keeping: a cold model load (first request
# after Ollama starts, or after it's been idle) can take a while to
# load weights into memory before it can respond.
http_client = httpx.Client(base_url=OLLAMA_BASE_URL, timeout=60.0)

# ==========================================
# Logging: two separate log files
# ==========================================
# 1. The APP log records each step of the pipeline in order (embedding,
#    retrieval, context construction, generation, completion) - reading
#    it top to bottom tells you exactly how far a run got and what it did,
#    even if nothing printed to the terminal (e.g. if it crashed).
# 2. The ERROR log records only failures, with full technical detail
#    (exception type, message, and a full stack trace via exc_info=True)
#    - this is what you'd actually debug from, separate from the
#    high-level narrative in the app log.
# Both are dedicated, non-propagating loggers so only this pipeline's own
# records land in these files, instead of every library's internal logs
# mixing in.
LOG_DIR = Path(__file__).parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

APP_LOG_FILE = LOG_DIR / "rag_pipeline_e2e_app.log"
ERROR_LOG_FILE = LOG_DIR / "rag_pipeline_e2e_errors.log"

app_logger = logging.getLogger("rag_pipeline_e2e.app")
app_logger.setLevel(logging.INFO)
app_logger.propagate = False
_app_handler = logging.FileHandler(APP_LOG_FILE)
_app_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
app_logger.addHandler(_app_handler)

error_logger = logging.getLogger("rag_pipeline_e2e.errors")
error_logger.setLevel(logging.ERROR)
error_logger.propagate = False
_error_handler = logging.FileHandler(ERROR_LOG_FILE)
# Includes filename + line number of the log call itself, so a glance at
# the error log says not just WHAT failed but roughly WHERE in this file
# it was caught.
_error_handler.setFormatter(
    logging.Formatter("%(asctime)s | %(levelname)s | %(filename)s:%(lineno)d | %(message)s")
)
error_logger.addHandler(_error_handler)

app_logger.info("Pipeline starting up.")

def check_ollama() -> None:
    """Raise PipelineError if Ollama is unavailable."""
    try:
        http_client.get("/api/tags").raise_for_status()

    except httpx.HTTPError as e:
        error_logger.error(
            "Ollama health check failed: %s",
            e,
            exc_info=True,
        )

        raise PipelineError(
            f"Could not reach Ollama at {OLLAMA_BASE_URL}. "
            "Make sure Ollama is running "
            "(open the Ollama app, or run `ollama serve`), then try again. "
            f"Technical details were saved to {ERROR_LOG_FILE}."
        ) from e

    app_logger.info(
        "Confirmed Ollama is reachable at %s.",
        OLLAMA_BASE_URL,
    )

# Connect to the on-disk Chroma store. This is a NEW collection name
# (not the Gemini-backed "api_troubleshooting_chunks") because vectors
# from a different embedding model cannot be mixed into or compared
# against an existing collection's vectors - see the header comment for
# why. get_or_create_collection: fresh on first run, reused (and
# re-upserted into) on subsequent runs.
CHROMA_PATH = Path(__file__).parent / "chroma_data"

chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = chroma_client.get_or_create_collection(
    name="api_troubleshooting_chunks_local"
)

app_logger.info("Connected to Chroma collection 'api_troubleshooting_chunks_local'.")

# Uploaded documents get their OWN collection (ADR-001, Decision D), so
# HR-policy retrieval never accidentally returns API troubleshooting
# chunks, and the uploads can be reset without touching the seed data.
# Same embedding model as above (nomic-embed-text) - the queries that
# search this collection must be embedded with it too.
uploaded_collection = chroma_client.get_or_create_collection(
    name="uploaded_documents_local"
)

app_logger.info("Connected to Chroma collection 'uploaded_documents_local'.")

# ==========================================
# Failure handling
# ==========================================
# A user-facing error: whatever reaches the terminal for this is meant to
# be read by a human, not a stack trace. Technical detail for debugging
# goes to the error log instead (see call_with_retries below).
class PipelineError(Exception):
    pass

class EmptyDocumentError(PipelineError):
    pass

class NoDocumentsError(PipelineError):
    pass


# 3 attempts total, with delays roughly 1s, 2s (before jitter) - bounded
# so a persistently broken Ollama call fails within seconds, not retries
# forever.
MAX_RETRIES = 3
BASE_DELAY_SECONDS = 1.0


def call_with_retries(func, description):
    """Call func() with bounded retries for transient failures.

    Retried (transient, may succeed on a later attempt):
      - Connection errors / timeouts talking to Ollama (e.g. the model is
        still loading into memory on the first request).
      - 5xx responses from Ollama itself.
    Not retried (retrying won't help):
      - 404 - the model isn't pulled locally; no amount of retrying fixes
        that, the user needs to run `ollama pull <model>`.
      - Any other 4xx, or any unexpected exception.
    On final failure, raises PipelineError with a short, human-readable
    message - the caller is expected to print *that*, not the original
    exception - while the full technical detail (exception type, message,
    stack trace) is written to the error log.
    """
    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return func()
        except httpx.TransportError as e:
            last_error = e
            app_logger.info("%s: connection error on attempt %d/%d.", description, attempt, MAX_RETRIES)
            error_logger.error("%s failed (attempt %d/%d): %s", description, attempt, MAX_RETRIES, e, exc_info=True)
        except httpx.HTTPStatusError as e:
            status_code = e.response.status_code
            if status_code == 404:
                error_logger.error("%s failed: model not found (404): %s", description, e, exc_info=True)
                raise PipelineError(
                    f"{description} failed: a required model isn't available locally. "
                    f"Run `ollama pull <model>` to download it, then try again."
                ) from e
            if status_code >= 500:
                last_error = e
                app_logger.info("%s: server error on attempt %d/%d (HTTP %d).", description, attempt, MAX_RETRIES, status_code)
                error_logger.error("%s failed (attempt %d/%d): %s", description, attempt, MAX_RETRIES, e, exc_info=True)
            else:
                error_logger.error("%s failed with a client error: %s", description, e, exc_info=True)
                raise PipelineError(f"{description} failed: the request was rejected (HTTP {status_code}).") from e
        except Exception as e:
            # Anything unexpected (not one of the known error types) -
            # log it fully and fail immediately rather than retrying
            # something we don't understand.
            error_logger.error("%s failed with an unexpected error: %s", description, e, exc_info=True)
            raise PipelineError(f"{description} failed unexpectedly: {e}") from e

        if attempt < MAX_RETRIES:
            delay = BASE_DELAY_SECONDS * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
            app_logger.info("Retrying %s in %.1fs...", description, delay)
            time.sleep(delay)

    error_logger.error("%s failed after %d attempts: %s", description, MAX_RETRIES, last_error, exc_info=True)
    raise PipelineError(
        f"{description} failed after {MAX_RETRIES} attempts because Ollama was repeatedly "
        "unavailable. Make sure Ollama is running, then try again."
    ) from last_error


def embed_texts(texts):
    """Embed one or more strings via Ollama's local embedding model.

    Ollama's /api/embed natively accepts a batch (list[str]) and returns
    one embedding per input, in the same order - no per-item wrapping
    workaround needed (unlike the Gemini SDK, which required wrapping
    each string in its own types.Content object to get N embeddings back
    instead of one combined embedding).
    """
    def make_request():
        response = http_client.post(
            "/api/embed",
            json={"model": EMBEDDING_MODEL, "input": texts},
        )
        response.raise_for_status()
        return response.json()["embeddings"]

    return call_with_retries(make_request, "Embedding")


# ==========================================
# Document chunking + ingestion
# ==========================================
DOCUMENT_PATH = Path(__file__).parent.parent / "data" / "api_troubleshooting.txt"

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", ". ", " "]
)


def compute_doc_hash(text: str) -> str:
    """Return a short, deterministic fingerprint of a document's content.

    The same content always gives the same hash, and any change gives a
    different one - so the hash can identify a document independently of
    its filename (ADR-001, Decision A).

    Normalisation first: Windows line endings (\\r\\n) and leading/
    trailing whitespace would otherwise make the same document hash
    differently depending on which machine saved it.

    12 hex characters = 48 bits. A collision between two DIFFERENT
    documents only becomes likely around ~16 million documents (the
    birthday bound), which is far beyond this project's scale.
    """
    normalized = text.replace("\r\n", "\n").strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]


@dataclass
class IngestResult:
    """What ingest_document() did, so callers (CLI, Streamlit, tests) can
    report it without re-querying Chroma.

    status is one of:
      - "ingested":  new content, stored for the first time.
      - "unchanged": this source already holds identical content; nothing
                     was embedded or written.
      - "replaced":  this source held different content; the old chunks
                     were removed and the new ones stored.
      - "duplicate": identical content already exists under another
                     source (named in duplicate_of); nothing was stored.

    metadata_updated is True only for the "unchanged" case where the
    content hash matched but department/doc_type differed from what
    was already stored - the existing chunks' metadata was updated in
    place (no re-embedding). It is always False for every other
    status, since "ingested"/"replaced" already write fresh metadata
    as part of storing the new content, and "duplicate" stores nothing.
    """
    source: str
    doc_hash: str
    status: str
    chunk_count: int
    duplicate_of: str | None = None
    metadata_updated: bool = False


def ingest_document(
    text: str,
    source_name: str,
    metadata: dict | None = None,
    target_collection=None,
) -> IngestResult:
    """Chunk, embed and store one document's text - safely re-runnable.

    Implements ADR-001 (docs/adr.md):
      A. Chunk IDs are f"{doc_hash}:{chunk_index}", derived from content.
      B. Same source + changed content -> old chunks are replaced.
      C. Same content under a different source -> "duplicate", not stored.
      D. Defaults to the uploaded_documents_local collection.
    """
    # --- Validate: fail fast on input that can't produce any chunks ---
    if not text or not text.strip():
        raise EmptyDocumentError(
            f"'{source_name}' has no text to ingest (it is empty or only whitespace)."
        )

    # "is not None", not "or": a Chroma collection object could in
    # principle be falsy (e.g. if it ever defines __len__ and is empty),
    # which would silently redirect writes to the default collection.
    target = target_collection if target_collection is not None else uploaded_collection
    metadata = metadata or {}
    # Resolved once, here, so both the metadata-only-update path below
    # (unchanged content) and the full chunk-write path further down
    # apply the exact same doc_type/department values - two separate
    # resolutions could drift out of sync.
    resolved_doc_type = str(metadata.get("doc_type") or "unknown")
    resolved_department = str(metadata.get("department") or "unknown")
    doc_hash = compute_doc_hash(text)
    app_logger.info("Ingesting '%s' (doc_hash=%s) into '%s'.", source_name, doc_hash, target.name)

    # --- Decision C: identical content already stored under ANOTHER name? ---
    # Only a different source counts as a duplicate - the same source with
    # the same hash is the "unchanged" case, handled just below.
    same_content = target.get(where={"doc_hash": doc_hash}, include=["metadatas"])
    other_sources = sorted({
        meta["source"] for meta in same_content["metadatas"]
        if meta.get("source") != source_name
    })
    if other_sources:
        original_source = other_sources[0]
        original_chunk_count = sum(
            1 for meta in same_content["metadatas"] if meta.get("source") == original_source
        )
        app_logger.info(
            "'%s' is a duplicate of '%s' (same content); nothing stored.", source_name, original_source
        )
        return IngestResult(
            source=source_name,
            doc_hash=doc_hash,
            status="duplicate",
            chunk_count=original_chunk_count,
            duplicate_of=original_source,
        )

    # --- Decision B: does this source already have a stored version? ---
    existing = target.get(where={"source": source_name}, include=["metadatas"])
    existing_ids = existing["ids"]
    existing_hashes = {meta.get("doc_hash") for meta in existing["metadatas"]}

    if existing_ids and existing_hashes == {doc_hash}:
        # Idempotency's second benefit: identical content means no
        # embedding call at all - zero wasted compute on a re-upload.
        app_logger.info("'%s' is unchanged (doc_hash=%s); skipped embedding.", source_name, doc_hash)

        # Metadata-only update (Task 5): content is unchanged, but the
        # caller may have supplied different department/doc_type values
        # than what's currently stored (e.g. a document was first
        # uploaded before its real classification was known). Chroma's
        # update() accepts metadatas without embeddings, so this is a
        # safe, no-re-embed way to correct metadata without touching
        # the vectors at all.
        existing_metadatas = existing["metadatas"]
        metadata_changed = any(
            meta.get("doc_type") != resolved_doc_type or meta.get("department") != resolved_department
            for meta in existing_metadatas
        )

        if metadata_changed:
            updated_metadatas = [
                {**meta, "doc_type": resolved_doc_type, "department": resolved_department}
                for meta in existing_metadatas
            ]
            target.update(ids=existing_ids, metadatas=updated_metadatas)
            app_logger.info(
                "'%s' metadata updated in place (doc_type=%s, department=%s) without re-embedding.",
                source_name, resolved_doc_type, resolved_department,
            )

        return IngestResult(
            source=source_name,
            doc_hash=doc_hash,
            status="unchanged",
            chunk_count=len(existing_ids),
            metadata_updated=metadata_changed,
        )

    # Any other existing chunks for this source are an older version - or
    # records from before ADR-001 that have no doc_hash at all (they show
    # up here as None in existing_hashes) - so they get replaced too.
    status = "replaced" if existing_ids else "ingested"

    # --- Split + build per-chunk records ---
    chunks = splitter.split_text(text)
    app_logger.info("Split '%s' into %d chunks.", source_name, len(chunks))

    # Chroma metadata values must be str/int/float/bool - no None and no
    # datetime objects - hence the ISO-8601 string and "unknown" defaults.
    # Two timestamp fields, both derived from the same instant: uploaded_at
    # (ISO-8601 string) is for human-readable display; uploaded_at_ts (a
    # plain Unix integer) is for reliable $gte range filtering - Chroma's
    # metadata filters compare values by type, and string timestamps don't
    # sort/compare numerically the way a plain number does.
    ingested_at = datetime.now(timezone.utc)
    uploaded_at = ingested_at.isoformat(timespec="seconds")
    uploaded_at_ts = int(ingested_at.timestamp())
    chunk_metadatas = [
        {
            "source": source_name,
            "doc_hash": doc_hash,
            "chunk_index": index,
            "total_chunks": len(chunks),
            "uploaded_at": uploaded_at,
            "uploaded_at_ts": uploaded_at_ts,
            "doc_type": resolved_doc_type,
            "department": resolved_department,
        }
        for index in range(len(chunks))
    ]
    # Decision A: IDs come from the WHOLE document's hash plus position, so
    # every chunk stays traceable to exactly one document version.
    chunk_ids = [f"{doc_hash}:{index}" for index in range(len(chunks))]

    # --- Embed BEFORE deleting anything ---
    # Delete-then-insert isn't atomic: if the old chunks were deleted first
    # and embedding then failed (e.g. Ollama down), the document would
    # vanish from the collection. Embedding first means a failure here
    # leaves the old version fully intact (ADR-001, trade-offs for B).
    app_logger.info("Embedding %d chunks with %s.", len(chunks), EMBEDDING_MODEL)
    chunk_embeddings = embed_texts(chunks)
    if len(chunk_embeddings) != len(chunks):
        raise PipelineError(
            f"Embedding count mismatch: expected {len(chunks)} embeddings, got {len(chunk_embeddings)}."
        )
    app_logger.info("Chunks embedded successfully.")

    # --- Remove the old version, then store the new one ---
    # Deleting by the exact ids we just read (rather than re-filtering by
    # source) removes precisely the version we decided to replace. The
    # new ids can't collide with them: a different doc_hash means a
    # different id prefix.
    if existing_ids:
        target.delete(ids=existing_ids)
        app_logger.info("Removed %d old chunks for '%s'.", len(existing_ids), source_name)

    target.upsert(
        ids=chunk_ids,
        documents=chunks,
        embeddings=chunk_embeddings,
        metadatas=chunk_metadatas,
    )
    app_logger.info(
        "'%s' %s: upserted %d chunks (collection '%s' now has %d records).",
        source_name, status, len(chunk_ids), target.name, target.count(),
    )

    return IngestResult(
        source=source_name,
        doc_hash=doc_hash,
        status=status,
        chunk_count=len(chunk_ids),
    )


def ingest_default_document() -> IngestResult:
    """Ingest the bundled troubleshooting document for the CLI / app
    startup - the old ingest_document() behaviour, now built on top of
    the generic function.

    target_collection is passed EXPLICITLY: retrieve_context() now
    defaults to uploaded_collection (ADR-002, Decision D), so this
    document must keep living in `collection`, not the uploads default.
    """
    app_logger.info("Loading source document: %s", DOCUMENT_PATH)
    document = DOCUMENT_PATH.read_text()
    return ingest_document(document, DOCUMENT_PATH.name, target_collection=collection)


def list_sources(target_collection=None):
    """Return the sorted, distinct source filenames stored in a
    collection's chunk metadata - used to populate the Streamlit
    "Search in" selector (ADR-002)."""
    target = target_collection if target_collection is not None else uploaded_collection
    existing = target.get(include=["metadatas"])
    return sorted({
        meta["source"] for meta in existing["metadatas"] if meta.get("source")
    })


def list_sources_with_metadata(target_collection=None):
    """
    Return one summary entry per distinct source filename, including
    its department/doc_type/upload time - a small addition on top of
    list_sources() for the Documents page's optional metadata display
    (Day 6 Block 2, Task 4). Uses the SAME single `.get()` call
    list_sources() does; this is not a second query per document.

    Each chunk of a given source carries identical department/doc_type/
    uploaded_at(_ts) values (set once per ingest_document() call), so
    the first chunk seen for a source is representative of the whole
    document.
    """
    target = target_collection if target_collection is not None else uploaded_collection
    existing = target.get(include=["metadatas"])

    by_source = {}
    for meta in existing["metadatas"]:
        source = meta.get("source")
        if not source:
            continue
        if source not in by_source:
            by_source[source] = {
                "source": source,
                "department": meta.get("department", "unknown"),
                "doc_type": meta.get("doc_type", "unknown"),
                "uploaded_at": meta.get("uploaded_at"),
                "chunk_count": 0,
            }
        by_source[source]["chunk_count"] += 1

    return [by_source[source] for source in sorted(by_source)]


def retrieve_context(
    question,
    target_collection=None,
    sources=None,
    department=None,
    doc_types=None,
    uploaded_after_ts=None,
    retrieval_mode="dense",
    alpha=0.5,
    rerank=False,
    candidates=20,
):
    # ADR-002, Decision D: uploaded documents are the application's
    # primary collection now - callers that need the original
    # troubleshooting collection (the CLI, evaluate_rag.py) pass
    # target_collection=collection explicitly instead.
    target = target_collection if target_collection is not None else uploaded_collection

    if target.count() == 0:
        raise NoDocumentsError("No documents are indexed yet. Upload one first.")

    # An explicitly empty restriction (sources=[] or doc_types=[]) means
    # "match nothing" (ADR-002, Decision E / Day 6 Block 2) - but Chroma
    # itself REJECTS an empty "$in" list with a ValueError at query time
    # ("Expected where operand value to be a non-empty list"), rather
    # than treating it as "matches nothing". So this is short-circuited
    # here, before any Chroma call, instead of being expressed as a
    # where clause Chroma can't actually accept. This also skips an
    # unnecessary embedding call for a query guaranteed to return
    # nothing.
    if sources == [] or doc_types == []:
        app_logger.info(
            "Retrieval restricted to an empty %s list; returning 0 results without querying Chroma.",
            "sources" if sources == [] else "doc_types",
        )
        return "", [], [], [], []

    # Day 6 Block 3 / Day 7 Block 2: retrieval_mode="dense" with
    # rerank=False (both defaults) falls through to the EXACT same
    # code path that existed before hybrid retrieval/reranking were
    # added - nothing below this block changes for existing callers
    # that never pass either parameter. Non-dense modes, OR reranking
    # (even atop dense mode), delegate to hybrid_retrieval.retrieve(),
    # which applies the identical source/department/doc_type/date
    # filter (reusing build_where_filter) before BM25, fusion, or the
    # reranker ever sees a candidate chunk - reranking only ever
    # reorders/narrows an already-correctly-filtered candidate set, it
    # cannot reintroduce an excluded document.
    # Imported here, not at module level, to avoid a circular import:
    # hybrid_retrieval.py itself imports embed_texts from this module.
    if retrieval_mode != "dense" or rerank:
        from hybrid_retrieval import retrieve as hybrid_retrieve

        hybrid_results = hybrid_retrieve(
            question,
            target,
            mode=retrieval_mode,
            alpha=alpha,
            sources=sources,
            department=department,
            doc_types=doc_types,
            uploaded_after_ts=uploaded_after_ts,
            rerank=rerank,
            candidates=candidates,
        )

        retrieved_ids = [r["id"] for r in hybrid_results]
        retrieved_texts = [r["text"] for r in hybrid_results]
        retrieved_metadatas = [r["metadata"] for r in hybrid_results]
        # Non-dense modes (and reranked results) have no single
        # geometric "distance" - this carries a RANKING score instead
        # (RRF sum, alpha-blended [0,1] value, raw BM25 score, or the
        # cross-encoder's rerank_score), always HIGHER-is-better, the
        # opposite convention from dense mode's lower-is-better Chroma
        # distance. Logged and documented, not silently presented as
        # if it were the same kind of number.
        retrieved_scores = [
            r.get("rerank_score", r.get("rrf_score", r.get("alpha_score", r.get("score", 0.0))))
            for r in hybrid_results
        ]
        app_logger.info(
            "Querying '%s' via retrieval_mode=%s (rerank=%s) for the top chunks.",
            target.name, retrieval_mode, rerank,
        )
        context = "\n\n".join(
            f"[Chunk ID: {chunk_id}]\n{chunk_text}"
            for chunk_id, chunk_text in zip(retrieved_ids, retrieved_texts)
        )
        return context, retrieved_ids, retrieved_texts, retrieved_metadatas, retrieved_scores

    # Default path (retrieval_mode="dense", rerank=False): dense
    # retrieval via the shared DenseRetriever class - the SAME class
    # (and therefore the SAME embed_texts() + target.query() call) that
    # hybrid_retrieval.retrieve() now uses internally for every other
    # mode. Before this refactor, this branch had its own independent
    # embed-then-query implementation, duplicating dense_search() in
    # hybrid_retrieval.py; that duplication is what DenseRetriever
    # eliminates - there is now exactly one place dense retrieval is
    # implemented.
    # Imported here, not at module level, for the same circular-import
    # reason as the hybrid_retrieve import above: retrievers.py imports
    # from hybrid_retrieval.py, which imports embed_texts from this
    # module.
    from retrievers import DenseRetriever

    # build_where_filter() (src/retrieval_filters.py) is what combines
    # source/department/doc_type/date into one Chroma-compatible `where`
    # clause - see that module for the None-vs-empty-list semantics each
    # parameter preserves.
    where = build_where_filter(
        sources=sources,
        department=department,
        doc_types=doc_types,
        uploaded_after_ts=uploaded_after_ts,
    )

    app_logger.info("Embedding the question.")
    app_logger.info(
        "Querying '%s' for the top 3 relevant chunks (where=%s).", target.name, where
    )
    # n_results=3 is top-k retrieval: only the 3 closest chunks are
    # returned, not the whole collection. Metadata filters (when
    # present) are applied AS PART OF the same query via `where`, not as
    # a separate post-retrieval step.
    # Note: the top result is not automatically "correct" - a low
    # distance only means "semantically closest among what's stored", not
    # "guaranteed to answer the question". If the real answer isn't in
    # the collection at all, retrieval will still confidently return its
    # closest (but possibly irrelevant) matches.
    results = DenseRetriever(target).search(question, where=where, n_results=3)
    app_logger.info("Question embedded successfully.")

    # Keep id, text, metadata, and distance/similarity together per
    # result - losing any of these would make it impossible to trace an
    # answer back to its source or judge how confident the match was.
    retrieved_ids = [r["id"] for r in results]
    retrieved_texts = [r["text"] for r in results]
    retrieved_metadatas = [r["metadata"] for r in results]
    # Distance = how far apart two vectors are; LOWER distance means MORE
    # similar. This is the inverse of cosine similarity (where HIGHER
    # means more similar) - don't confuse the two when reading these.
    retrieved_distances = [r["distance"] for r in results]
    app_logger.info("Retrieved %d chunks: %s", len(retrieved_ids), list(retrieved_ids))

    # Step 2.3: Construct the context string passed to the model.
    # The actual chunk TEXT must be included here, not just ids or
    # metadata - the model can only ground its answer in content it can
    # actually read. Each chunk is tagged with its [Chunk ID: ...] so the
    # retrieved evidence stays traceable back to a specific stored chunk
    # even after being flattened into one string.
    context = "\n\n".join(
        f"[Chunk ID: {chunk_id}]\n{chunk_text}"
        for chunk_id, chunk_text in zip(retrieved_ids, retrieved_texts)
    )
    app_logger.info("Context constructed (%d characters).", len(context))

    return context, retrieved_ids, retrieved_texts, retrieved_metadatas, retrieved_distances


def generate_answer(question, context):
    # Step 2.4: Generate a grounded answer.
    # The system instruction is what turns plain generation into RAG:
    # it forces the model to answer ONLY from the retrieved context,
    # forbids inventing unsupported facts, requires it to say so when the
    # context is insufficient, and requires it to separate what's
    # supported from what's missing - rather than silently filling gaps
    # with its own general knowledge.
    # Important: retrieval only supplies evidence - the model has no
    # independent way of knowing whether that evidence is complete or
    # accurate. Grounding reduces invented answers; it doesn't guarantee
    # the retrieved context itself was the right context. This matters
    # even more with a small local model: testing showed llama3.2:3b can
    # confidently hallucinate on topics outside the provided context (it
    # once invented an entirely wrong expansion of "RAG" when asked
    # without any grounding context) - the instruction below is what
    # keeps it anchored to the actual retrieved evidence instead.
    system_instruction = """
You are a technical assistant answering questions from documentation.

Rules:
1. Answer using only the supplied context.
2. Do not invent facts or recommendations that the context does not support.
3. Identify all relevant information in the context that directly
   answers the user's question.
4. For troubleshooting questions, include the relevant documented
   causes and recommended actions rather than mentioning only one
   example.
5. Preserve important warnings, limitations, and conditions from
   the context.
6. If the context contains partial information, explain what it
   supports and explicitly identify what remains unknown.
7. If the context does not contain enough information to answer,
   clearly state that the available information is insufficient.
8. Do not provide external recommendations, resources, examples,
   or general knowledge that are not explicitly supported by the
   supplied context.
9. Keep the answer concise, structured, and technically precise.
"""

    # The question is passed separately from the context (its own
    # labeled section in the user message) rather than being merged into
    # it - keeping "evidence" and "what's being asked" visually/
    # structurally distinct for the model.
    user_message = f"""
Context:
{context}

User Question:
{question}
"""

    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_message},
    ]

    # Streaming: Ollama's /api/chat with stream=True returns one JSON
    # object per line (NDJSON), each carrying one incremental piece of
    # the answer in message["content"], until a final object with
    # done=True. This is what fixes "waited minutes with nothing
    # happening" - the user sees text appear incrementally, so the
    # pipeline is visibly alive and making progress rather than looking
    # hung.
    def run_stream():
        chunks = []
        with http_client.stream(
            "POST",
            "/api/chat",
            json={
                "model": GENERATION_MODEL,
                "messages": messages,
                "stream": True,
                "options": {"temperature": 0.2},  # low temperature = more deterministic, less improvised output
            },
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                event = json.loads(line)
                piece = event.get("message", {}).get("content", "")
                if piece:
                    print(piece, end="", flush=True)
                    chunks.append(piece)
        return "".join(chunks)

    # Printed ONCE here, outside run_stream - call_with_retries re-invokes
    # run_stream on every retry attempt, so printing the label inside it
    # would print "Assistant: " again on each attempt.
    # No trailing newline: the streamed answer continues directly after
    # "Assistant: " on the same line, matching the interactive transcript
    # format (You: ... / Assistant: ...).
    print("Assistant: ", end="", flush=True)
    app_logger.info("Requesting a streamed answer from %s.", GENERATION_MODEL)
    answer = call_with_retries(run_stream, "Answer generation")
    print()  # newline after the streamed answer (or failure) finishes
    app_logger.info("Answer generation complete (%d characters).", len(answer))

    return answer


def answer_question(
    question,
    target_collection=None,
    sources=None,
    department=None,
    doc_types=None,
    uploaded_after_ts=None,
    retrieval_mode="dense",
    alpha=0.5,
    rerank=False,
    candidates=20,
):
    # Step 2.5: Coordinate the full pipeline.
    # Responsibilities stay separate on purpose:
    # - retrieve_context only fetches evidence (steps 2.1-2.3).
    # - generate_answer only turns (question, evidence) into an answer
    #   (step 2.4), and doesn't know or care HOW the context was obtained.
    # - answer_question is the only function that wires the two together,
    #   so retrieval and generation can be tested/changed independently.
    # target_collection/sources/department/doc_types/uploaded_after_ts/
    # retrieval_mode/alpha/rerank/candidates are passed straight through
    # to retrieve_context (ADR-002, Day 6 Blocks 2-3, Day 7 Block 2);
    # answer_question itself has no opinion about retrieval scope or
    # strategy - it only coordinates. rerank defaults to False,
    # preserving the pre-Block-2 (Day 7) default for every existing
    # caller that doesn't pass it.
    app_logger.info("Answering question: %s", question)
    context, retrieved_ids, retrieved_texts, retrieved_metadatas, retrieved_distances = retrieve_context(
        question,
        target_collection=target_collection,
        sources=sources,
        department=department,
        doc_types=doc_types,
        retrieval_mode=retrieval_mode,
        alpha=alpha,
        rerank=rerank,
        candidates=candidates,
        uploaded_after_ts=uploaded_after_ts,
    )
    answer = generate_answer(question, context)
    return answer, retrieved_ids, retrieved_texts, retrieved_metadatas, retrieved_distances


def run_interactive_session():
    try:
        check_ollama()
    except PipelineError as e:
        print(f"\nSorry, something went wrong: {e}")
        print(f"(Technical details were saved to {ERROR_LOG_FILE})")
        app_logger.info("Session aborted: Ollama unavailable: %s", e)
        sys.exit(1)

    print("RAG Technical Assistant (local - Ollama)")
    print(f"Document: {DOCUMENT_PATH.name}")
    print(f"Embedding model: {EMBEDDING_MODEL} | Generation model: {GENERATION_MODEL}")

    try:
        ingest_result = ingest_default_document()
        app_logger.info("Default document ingestion: %s", ingest_result)
    except PipelineError as e:
        print(f"\nSorry, something went wrong while preparing the document: {e}")
        print(f"(Technical details were saved to {ERROR_LOG_FILE})")
        app_logger.info("Session aborted: ingestion failed: %s", e)
        sys.exit(1)

    print("Enter your question (or type 'exit' to quit):")

    while True:
        question = input("\nYou: ").strip()

        if not question:
            continue

        if question.lower() in ("exit", "quit"):
            print("Session ended.")
            app_logger.info("Session ended by user.")
            break

        try:
            (
                answer,
                retrieved_ids,
                retrieved_texts,
                retrieved_metadatas,
                retrieved_distances,
            ) = answer_question(question, target_collection=collection)

        except PipelineError as e:
            print(f"\nSorry, something went wrong: {e}")
            print(f"(Technical details were saved to {ERROR_LOG_FILE})")
            app_logger.info("Question failed: %s", e)
            continue

        app_logger.info("User question: %s", question)
        app_logger.info("Retrieved chunk IDs: %s", list(retrieved_ids))
        app_logger.info("Generated answer: %s", answer)


if __name__ == "__main__":
    run_interactive_session()
