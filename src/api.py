from fastapi import FastAPI, Form, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException, Request, Response, UploadFile

import rag_service

from rag_pipeline_e2e import (
    EmptyDocumentError,
    NoDocumentsError,
    PipelineError,
    check_ollama,
    uploaded_collection,
)

from text_extraction import UnsupportedFileTypeError


app = FastAPI(title="Business Knowledge Assistant API")


# ---------- Request models ----------

class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    sources: list[str] | None = None
    department: str | None = None
    doc_types: list[str] | None = None
    uploaded_after_ts: float | None = None
    retrieval_mode: str = "dense"
    alpha: float = 0.5


# ---------- Response models ----------

class SourceOut(BaseModel):
    source: str
    chunk_index: int
    snippet: str
    # See rag_service.SourceItem.distance's comment: a true distance
    # only for retrieval_mode="dense"; a mode-specific ranking score
    # otherwise.
    distance: float
    # Derived from `distance` via the l2-specific formula below -
    # ONLY meaningful for retrieval_mode="dense". None for every other
    # mode, rather than a number computed from a formula that doesn't
    # apply to it (Rule 10: a ranking score is not a calibrated
    # probability/similarity, and must not be presented as one).
    similarity: float | None


class AskResponse(BaseModel):
    answer: str
    refused: bool
    evidence_strength: str
    sources: list[SourceOut]


class DocumentOut(BaseModel):
    source: str
    doc_hash: str
    status: str
    chunk_count: int
    duplicate_of: str | None = None
    metadata_updated: bool = False


class DocumentDetailOut(BaseModel):
    source: str
    department: str
    doc_type: str
    uploaded_at: str | None = None
    chunk_count: int


# ---------- Error handling ----------

def error_response(
    status_code: int,
    error_type: str,
    message: str,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "type": error_type,
                "message": message,
            }
        },
    )


@app.exception_handler(UnsupportedFileTypeError)
async def unsupported_file_type_handler(
    request: Request,
    exc: UnsupportedFileTypeError,
) -> JSONResponse:
    return error_response(
        status_code=415,
        error_type=type(exc).__name__,
        message=str(exc),
    )


@app.exception_handler(EmptyDocumentError)
async def empty_document_handler(
    request: Request,
    exc: EmptyDocumentError,
) -> JSONResponse:
    return error_response(
        status_code=422,
        error_type=type(exc).__name__,
        message=str(exc),
    )


@app.exception_handler(NoDocumentsError)
async def no_documents_handler(
    request: Request,
    exc: NoDocumentsError,
) -> JSONResponse:
    return error_response(
        status_code=409,
        error_type=type(exc).__name__,
        message=str(exc),
    )


@app.exception_handler(PipelineError)
async def pipeline_error_handler(
    request: Request,
    exc: PipelineError,
) -> JSONResponse:
    return error_response(
        status_code=503,
        error_type=type(exc).__name__,
        message=str(exc),
    )


# ---------- Endpoints ----------

@app.get("/health")
def health():
    try:
        check_ollama()
        indexed_chunks = uploaded_collection.count()

        return {
            "status": "ok",
            "ollama": "up",
            "indexed_chunks": indexed_chunks,
        }

    except PipelineError:
        return JSONResponse(
            status_code=503,
            content={
                "status": "degraded",
                "ollama": "down",
            },
        )


@app.post("/documents", response_model=DocumentOut)
def upload_document(
    file: UploadFile,
    response: Response,
    department: str | None = Form(None),
    doc_type: str | None = Form(None),
):
    file_bytes = file.file.read()

    result = rag_service.ingest_upload(
        file.filename or "unknown",
        file_bytes,
        department=department,
        doc_type=doc_type,
    )

    if result.status in ("unchanged", "duplicate"):
        response.status_code = 200
    else:
        response.status_code = 201

    return DocumentOut(
        source=result.source,
        doc_hash=result.doc_hash,
        status=result.status,
        chunk_count=result.chunk_count,
        duplicate_of=result.duplicate_of,
        metadata_updated=result.metadata_updated,
    )


@app.get("/documents")
def list_documents():
    # "documents" keeps its original flat-list shape (existing callers,
    # e.g. the Ask page's source multiselect, depend on exactly this).
    # "documents_detailed" is purely additive - a new key carrying
    # department/doc_type/upload-time per document for the Documents
    # page's optional metadata display (Day 6 Block 2, Task 4).
    return {
        "documents": rag_service.list_documents(),
        "documents_detailed": [
            DocumentDetailOut(**entry).model_dump()
            for entry in rag_service.list_documents_detailed()
        ],
    }

@app.delete("/documents/{source}", status_code=204)
def delete_document(source: str):
    deleted = rag_service.delete_document(source)

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{source}' was not found.",
        )

    return Response(status_code=204)

@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    result = rag_service.ask(
        question=request.question,
        sources=request.sources,
        department=request.department,
        doc_types=request.doc_types,
        uploaded_after_ts=request.uploaded_after_ts,
        retrieval_mode=request.retrieval_mode,
        alpha=request.alpha,
    )

    return AskResponse(
        answer=result.answer,
        refused=result.refused,
        evidence_strength=result.evidence_strength,
        sources=[
            SourceOut(
                source=item.source,
                chunk_index=item.chunk_index,
                snippet=item.snippet,
                distance=item.distance,
                similarity=(
                    1.0 - (item.distance / 2.0)
                    if request.retrieval_mode == "dense"
                    else None
                ),
            )
            for item in result.sources
        ],
    )