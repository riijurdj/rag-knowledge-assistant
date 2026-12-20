import json
from dataclasses import dataclass
from pathlib import Path
from doc_classifier import classify_document

from answer_checks import looks_like_refusal
from rag_pipeline_e2e import (
    PipelineError,
    answer_question,
    ingest_document,
    list_sources,
    list_sources_with_metadata,
    uploaded_collection,
)
from text_extraction import extract_text


def resolve_upload_metadata(
    filename: str,
    department: str | None = None,
    doc_type: str | None = None,
    classifier_result: dict | None = None,
) -> dict:
    """
    Resolve upload metadata using this precedence:

    1. Explicit user-provided metadata.
    2. LLM classifier prediction.
    3. unknown.

    filename is retained for compatibility, but is no longer
    used to look up hardcoded metadata defaults.
    """

    classifier_result = classifier_result or {}

    return {
        "department": (
            department
            or classifier_result.get("department")
            or "unknown"
        ),
        "doc_type": (
            doc_type
            or classifier_result.get("doc_type")
            or "unknown"
        ),
    }


@dataclass
class SourceItem:
    source: str
    chunk_index: int
    snippet: str
    # For retrieval_mode="dense" (the default): a true Chroma l2
    # distance, LOWER = more similar. For "bm25"/"rrf"/"alpha": a
    # higher-is-better RANKING SCORE on a method-specific scale (BM25's
    # raw score, RRF's rank-sum, or the alpha-blended [0,1] value) -
    # NOT a distance, and not comparable across modes. The field name
    # is kept for API/return-structure compatibility (Phase 3's
    # "preserve the current ... return structure where practical");
    # callers that care which kind of number this is should check the
    # retrieval_mode they requested.
    distance: float


@dataclass
class AskResult:
    answer: str
    sources: list[SourceItem]
    refused: bool
    evidence_strength: str


@dataclass
class IngestResult:
    source: str
    doc_hash: str
    status: str
    chunk_count: int
    duplicate_of: str | None = None
    metadata_updated: bool = False

def evidence_strength(distances: list[float]) -> str:
    """
    Classify retrieval evidence using provisional similarity thresholds.

    Calibrated specifically for Chroma's "l2" distance space (squared
    Euclidean on ~unit-normalized embeddings, empirical range ~[0, 2],
    LOWER = more similar) - see docs/adr.md ADR-005 for how that range
    was confirmed. This function must only ever be called with TRUE
    dense distances. It is not a calibrated probability either way -
    see evidence_strength_label() below for why non-dense modes don't
    get passed through this function at all.
    """

    if not distances:
        return "low"

    top_similarity = 1.0 - (min(distances) / 2.0)

    if top_similarity >= 0.80:
        return "high"

    if top_similarity >= 0.65:
        return "medium"

    return "low"


def evidence_strength_label(retrieval_mode: str, distances: list[float]) -> str:
    """
    Dispatch to evidence_strength() ONLY for dense retrieval - its
    thresholds are calibrated for Chroma's l2 distance specifically
    (see that function's docstring) and would be meaningless applied
    to a non-dense mode's ranking score (RRF's rank-sum, an
    alpha-blended [0,1] value, or a raw BM25 score all use different,
    incompatible scales, and none of them is a distance).

    For non-dense modes, returns "not_applicable" rather than
    fabricating a High/Medium/Low label from numbers that were never
    designed to support one - an explicit "I can't classify this" is
    more honest than a plausible-looking but meaningless answer (Rule
    10: ranking scores are not calibrated probabilities, and must not
    be dressed up as if they were on the same footing as one).
    """
    if retrieval_mode != "dense":
        return "not_applicable"
    return evidence_strength(distances)


def ask(
    question: str,
    sources: list[str] | None = None,
    department: str | None = None,
    doc_types: list[str] | None = None,
    uploaded_after_ts: float | None = None,
    retrieval_mode: str = "dense",
    alpha: float = 0.5,
) -> AskResult:
    """Answer a question using the selected uploaded documents,
    optionally restricted further by department, doc_type, and/or
    upload date (Day 6 Block 2) on top of the existing source scope
    (ADR-002). retrieval_mode defaults to "dense" - the pre-Block-3
    behavior - and only changes when a caller explicitly asks for
    "bm25"/"rrf"/"alpha" (Day 6 Block 3)."""

    (
        answer,
        retrieved_ids,
        retrieved_texts,
        retrieved_metadatas,
        retrieved_distances,
    ) = answer_question(
        question,
        target_collection=uploaded_collection,
        retrieval_mode=retrieval_mode,
        alpha=alpha,
        sources=sources,
        department=department,
        doc_types=doc_types,
        uploaded_after_ts=uploaded_after_ts,
    )

    evidence = []

    for i, metadata in enumerate(retrieved_metadatas):
        evidence.append(
            SourceItem(
                source=metadata.get("source", "unknown"),
                chunk_index=int(metadata.get("chunk_index", 0)),
                snippet=retrieved_texts[i][:200],
                distance=float(retrieved_distances[i]),
            )
        )

    return AskResult(
        answer=answer,
        sources=evidence,
        refused=looks_like_refusal(answer),
        evidence_strength=evidence_strength_label(
            retrieval_mode, [float(distance) for distance in retrieved_distances]
        ),
    )


def ingest_upload(
    filename: str,
    file_bytes: bytes,
    department: str | None = None,
    doc_type: str | None = None,
) -> IngestResult:
    """
    Extract and ingest an uploaded document.

    Explicit user metadata takes precedence over classifier predictions.

    Missing metadata fields are automatically classified using Ollama.
    If classification fails, missing fields become unknown.
    """

    # Step 1: Extract document text.
    text = extract_text(filename, file_bytes)

    # Step 2: Classify only when at least one field is missing.
    classifier_result = {}

    if department is None or doc_type is None:
        classification = classify_document(text)

        classifier_result = classification.model_dump()

    # Step 3: Resolve final metadata.
    metadata = resolve_upload_metadata(
        filename,
        department=department,
        doc_type=doc_type,
        classifier_result=classifier_result,
    )

    # Step 4: Ingest using the existing RAG pipeline.
    result = ingest_document(
        text,
        filename,
        metadata=metadata,
        target_collection=uploaded_collection,
    )

    return IngestResult(
        source=result.source,
        doc_hash=result.doc_hash,
        status=result.status,
        chunk_count=result.chunk_count,
        duplicate_of=result.duplicate_of,
        metadata_updated=result.metadata_updated,
    )


def list_documents() -> list[str]:
    """Return the filenames indexed in the upload collection."""

    return list_sources(uploaded_collection)


def list_documents_detailed() -> list[dict]:
    """Return one summary entry per indexed document, including its
    department/doc_type/upload time - used by the Documents page's
    optional metadata display (Day 6 Block 2, Task 4)."""

    return list_sources_with_metadata(uploaded_collection)

def delete_document(source: str) -> bool:
    """Delete an indexed document by its source filename."""

    existing = uploaded_collection.get(
        where={"source": source},
        include=["metadatas"],
    )

    if not existing["ids"]:
        return False

    uploaded_collection.delete(
        where={"source": source},
    )

    return True