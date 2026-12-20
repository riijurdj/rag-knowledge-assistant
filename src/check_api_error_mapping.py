# ============================================================
# PURPOSE
# ============================================================
# Verifies src/api.py's exception-handler -> status-code mapping is
# actually correct, using Starlette's TestClient (ships with fastapi,
# already a project dependency - no new dependency added). Runs
# in-process, so no uvicorn server needs to be started.
#
# Covers the "dependency-failure returns 503" check (Task 4), plus
# the adjacent error mappings registered in api.py, which hadn't been
# verified together before:
#   - 200/503 on /health (Ollama up / down)
#   - 503 on /ask when Ollama is unreachable (via PipelineError)
#   - 409 on /ask when the target collection has no indexed documents
#     (NoDocumentsError)
#   - 422 on /documents when the uploaded file has no extractable text
#     (EmptyDocumentError)
#   - 415 on /documents when the file extension isn't supported
#     (UnsupportedFileTypeError)
#
# The Ollama-down case points rag_pipeline_e2e.http_client at an
# address nothing listens on, rather than killing the real Ollama
# process - killing it was found (Day 15) to trigger an unrelated
# background auto-relaunch, which would make this test flaky and slow
# for no benefit to what's actually being verified here.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import httpx
from starlette.testclient import TestClient

import api
import rag_pipeline_e2e

client = TestClient(api.app)
results = []


def check(description, condition):
    results.append(condition)
    print(f"{'PASS' if condition else 'FAIL'}: {description}")


# --- 1. Healthy /health ---
response = client.get("/health")
check(
    "/health returns 200 'ok' while Ollama is reachable",
    response.status_code == 200 and response.json().get("status") == "ok",
)

# --- 2. Degraded /health and /ask (503) ---
real_http_client = rag_pipeline_e2e.http_client
rag_pipeline_e2e.http_client = httpx.Client(base_url="http://127.0.0.1:1", timeout=1.0)

try:
    response = client.get("/health")
    check(
        "/health returns 503 'degraded' while Ollama is unreachable",
        response.status_code == 503 and response.json().get("status") == "degraded",
    )

    response = client.post("/ask", json={"question": "test", "sources": ["anything"]})
    check(
        "/ask returns 503 while Ollama is unreachable",
        response.status_code == 503,
    )
finally:
    rag_pipeline_e2e.http_client = real_http_client

check("http_client restored after the degraded-mode block", rag_pipeline_e2e.http_client is real_http_client)

# --- 3. 409 on /ask against an empty collection (NoDocumentsError) ---
empty_collection = rag_pipeline_e2e.chroma_client.get_or_create_collection("check_api_error_mapping_empty_tmp")
try:
    assert empty_collection.count() == 0, "throwaway collection should start empty"

    real_ask = api.rag_service.ask

    def ask_against_empty_collection(question, sources=None, **kwargs):
        # **kwargs (not a fixed param list) so this stub never breaks
        # again as rag_service.ask()'s real signature grows - it broke
        # twice already (Day 6 Block 2 added department/doc_types/
        # uploaded_after_ts; Block 3 added retrieval_mode/alpha) from
        # being pinned to an exact parameter list. retrieve_context()
        # accepts the same keyword names rag_service.ask() does, so
        # they pass straight through.
        return rag_pipeline_e2e.retrieve_context(
            question,
            target_collection=empty_collection,
            sources=sources,
            **kwargs,
        )

    # Monkeypatch rag_service.ask just for this one request so the
    # endpoint under test genuinely hits an empty collection, without
    # needing to delete real indexed documents to set this up.
    api.rag_service.ask = ask_against_empty_collection
    try:
        response = client.post("/ask", json={"question": "anything", "sources": None})
        check(
            "/ask returns 409 when the target collection has no documents",
            response.status_code == 409 and response.json()["error"]["type"] == "NoDocumentsError",
        )
    finally:
        api.rag_service.ask = real_ask
finally:
    rag_pipeline_e2e.chroma_client.delete_collection("check_api_error_mapping_empty_tmp")

# --- 4. 422 on /documents for an empty/whitespace-only text file ---
response = client.post(
    "/documents",
    files={"file": ("whitespace.txt", b"   ", "text/plain")},
)
check(
    "/documents returns 422 for whitespace-only content",
    response.status_code == 422 and response.json()["error"]["type"] == "EmptyDocumentError",
)

# --- 5. 415 on /documents for an unsupported file extension ---
response = client.post(
    "/documents",
    files={"file": ("notes.docx", b"irrelevant bytes", "application/octet-stream")},
)
check(
    "/documents returns 415 for an unsupported file extension",
    response.status_code == 415 and response.json()["error"]["type"] == "UnsupportedFileTypeError",
)

print(f"\n{sum(results)}/{len(results)} checks passed.")
if not all(results):
    sys.exit(1)
