# ============================================================
# PURPOSE
# ============================================================
# Day 6 Block 2 verification: the filter builder (src/retrieval_filters.py)
# and its propagation through retrieve_context()/answer_question() to a
# real ChromaDB `where` query. Uses a throwaway collection, deleted in a
# finally block, so this never touches real indexed data (per Task 6's
# "avoid destructive operations on the real development corpus").
#
# NOT covered here (by design): BM25/RRF/hybrid retrieval (none exists
# yet - out of scope for this task) and a full authentication/
# authorization system - the security-oriented check below verifies
# that a DEPARTMENT FILTER applied to retrieval correctly excludes
# other departments' chunks. It does not verify who is allowed to set
# that filter in the first place; that's a separate, unimplemented
# concern (see ADR-006's open question on unknown-department handling).

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from check_ingestion_idempotency import count_embedding_log_lines
from rag_pipeline_e2e import PipelineError, chroma_client, ingest_document
from retrieval_filters import build_where_filter

try:
    from rag_pipeline_e2e import retrieve_context
except ImportError:  # pragma: no cover - defensive only
    retrieve_context = None

results = []


def check(description, condition):
    results.append(condition)
    print(f"{'PASS' if condition else 'FAIL'}: {description}")


# ============================================================
# Part 1: build_where_filter() in isolation - no Chroma/Ollama needed
# ============================================================

check(
    "1. No active conditions -> None",
    build_where_filter() is None,
)

check(
    "2. One condition (sources only) -> returned directly, not wrapped in $and",
    build_where_filter(sources=["a.txt"]) == {"source": {"$in": ["a.txt"]}},
)

check(
    "2b. One condition (department only) -> returned directly",
    build_where_filter(department="HR") == {"department": "HR"},
)

check(
    "3. Multiple conditions -> combined with $and",
    build_where_filter(sources=["a.txt"], department="HR") == {
        "$and": [
            {"source": {"$in": ["a.txt"]}},
            {"department": "HR"},
        ]
    },
)

check(
    "3b. Four conditions -> all four combined under one $and",
    build_where_filter(
        sources=["a.txt"], department="HR", doc_types=["policy"], uploaded_after_ts=1000
    )
    == {
        "$and": [
            {"source": {"$in": ["a.txt"]}},
            {"department": "HR"},
            {"doc_type": {"$in": ["policy"]}},
            {"uploaded_at_ts": {"$gte": 1000}},
        ]
    },
)

check(
    "8a. sources=[] (explicitly empty) restricts to nothing, NOT None",
    build_where_filter(sources=[]) == {"source": {"$in": []}}
    and build_where_filter(sources=[]) != build_where_filter(sources=None),
)

check(
    "8b. doc_types=[] (explicitly empty) restricts to nothing, same as sources",
    build_where_filter(doc_types=[]) == {"doc_type": {"$in": []}},
)


# ============================================================
# Part 2: real retrieval against a throwaway collection
# ============================================================

test_collection = chroma_client.get_or_create_collection("test_metadata_filtering_tmp")

try:
    # --- Seed 3 small, topically distinct documents across 3
    # departments and 2 doc_types. ---
    ingest_document(
        "The HR department handles employee leave requests, onboarding, "
        "and benefits enrollment for all new employees.",
        "doc_hr.txt",
        metadata={"department": "HR", "doc_type": "policy"},
        target_collection=test_collection,
    )
    ingest_document(
        "The IT department manages VPN access, multi-factor authentication "
        "enrollment, and company laptop provisioning.",
        "doc_it.txt",
        metadata={"department": "IT", "doc_type": "policy"},
        target_collection=test_collection,
    )
    ingest_document(
        "The Finance department answers questions about payroll schedules, "
        "expense reimbursement timing, and tax documents.",
        "doc_finance_faq.txt",
        metadata={"department": "Finance", "doc_type": "faq"},
        target_collection=test_collection,
    )

    # Backdate doc_hr.txt's uploaded_at_ts so the timestamp filter test
    # (below) has two genuinely different points in time to filter
    # between, without needing to sleep for real wall-clock time.
    backdated_ts = int(time.time()) - 100_000
    hr_chunks = test_collection.get(where={"source": "doc_hr.txt"}, include=["metadatas"])
    backdated_metadatas = [
        {**meta, "uploaded_at_ts": backdated_ts} for meta in hr_chunks["metadatas"]
    ]
    test_collection.update(ids=hr_chunks["ids"], metadatas=backdated_metadatas)
    cutoff_ts = backdated_ts + 50_000  # strictly between doc_hr and the other two

    # --- 4. Department filtering returns only matching documents ---
    try:
        context, ids, texts, metadatas, distances = retrieve_context(
            "Tell me about company policies.",
            target_collection=test_collection,
            department="IT",
        )
        sources_found = {m.get("source") for m in metadatas}
        departments_found = {m.get("department") for m in metadatas}
        check(
            "4. department='IT' returns only IT-tagged chunks",
            sources_found == {"doc_it.txt"} and departments_found == {"IT"},
        )
    except PipelineError as error:
        check(f"4. department='IT' filtering (error: {error})", False)

    # --- 5. Document-type filtering returns only matching documents ---
    try:
        context, ids, texts, metadatas, distances = retrieve_context(
            "Tell me about company policies.",
            target_collection=test_collection,
            doc_types=["faq"],
        )
        sources_found = {m.get("source") for m in metadatas}
        check(
            "5. doc_types=['faq'] returns only the faq document",
            sources_found == {"doc_finance_faq.txt"},
        )
    except PipelineError as error:
        check(f"5. doc_type filtering (error: {error})", False)

    # --- 6. Timestamp filtering uses uploaded_at_ts, excludes older docs ---
    try:
        context, ids, texts, metadatas, distances = retrieve_context(
            "Tell me about company policies.",
            target_collection=test_collection,
            uploaded_after_ts=cutoff_ts,
        )
        sources_found = {m.get("source") for m in metadatas}
        check(
            "6. uploaded_after_ts excludes the backdated document (doc_hr.txt)",
            "doc_hr.txt" not in sources_found
            and sources_found <= {"doc_it.txt", "doc_finance_faq.txt"},
        )
    except PipelineError as error:
        check(f"6. timestamp filtering (error: {error})", False)

    # --- 7. Source and metadata filters work together ---
    try:
        context, ids, texts, metadatas, distances = retrieve_context(
            "Tell me about company policies.",
            target_collection=test_collection,
            sources=["doc_it.txt", "doc_finance_faq.txt"],
            doc_types=["policy"],
        )
        sources_found = {m.get("source") for m in metadatas}
        check(
            "7. sources + doc_types combine as an intersection (only doc_it.txt: "
            "in sources AND doc_type=policy, doc_finance_faq.txt is faq so excluded)",
            sources_found == {"doc_it.txt"},
        )
    except PipelineError as error:
        check(f"7. combined source+metadata filtering (error: {error})", False)

    # --- 8c. Explicitly empty source selection still restricts to nothing
    # (end-to-end, not just at the builder level checked in Part 1) ---
    try:
        context, ids, texts, metadatas, distances = retrieve_context(
            "Tell me about company policies.",
            target_collection=test_collection,
            sources=[],
        )
        check(
            "8c. sources=[] end-to-end retrieves 0 chunks, not everything",
            len(ids) == 0,
        )
    except PipelineError as error:
        check(f"8c. empty source selection (error: {error})", False)

    # --- Security-oriented check: an IT-restricted query must never
    # surface an HR-tagged document, even when asked a question whose
    # wording could plausibly match HR content too. NOTE: this verifies
    # RETRIEVAL FILTERING only - it is not a complete authentication or
    # authorization system. Nothing here verifies WHO is allowed to set
    # department="IT" in the first place. ---
    try:
        context, ids, texts, metadatas, distances = retrieve_context(
            "What does onboarding and employee enrollment involve?",  # HR-flavored wording
            target_collection=test_collection,
            department="IT",
        )
        departments_found = {m.get("department") for m in metadatas}
        check(
            "SECURITY: department='IT' never returns an HR-tagged chunk, "
            "even for an HR-flavored question",
            "HR" not in departments_found,
        )
    except PipelineError as error:
        check(f"SECURITY check (error: {error})", False)

    # --- 9. Metadata-only update: re-ingest doc_hr.txt with IDENTICAL
    # content but a DIFFERENT department -> must update in place, with
    # zero new embedding calls. ---
    try:
        embedding_calls_before = count_embedding_log_lines()
        result = ingest_document(
            "The HR department handles employee leave requests, onboarding, "
            "and benefits enrollment for all new employees.",
            "doc_hr.txt",
            metadata={"department": "Legal", "doc_type": "policy"},
            target_collection=test_collection,
        )
        embedding_calls_after = count_embedding_log_lines()

        updated = test_collection.get(where={"source": "doc_hr.txt"}, include=["metadatas"])
        stored_departments = {m.get("department") for m in updated["metadatas"]}

        check(
            "9. metadata-only update: status stays 'unchanged', metadata_updated=True, "
            "department actually changed in storage, 0 new embedding calls",
            result.status == "unchanged"
            and result.metadata_updated is True
            and stored_departments == {"Legal"}
            and embedding_calls_after == embedding_calls_before,
        )
    except PipelineError as error:
        check(f"9. metadata-only update (error: {error})", False)

    # --- 10. Existing dense retrieval / plain source-selection behavior
    # intact: an ordinary, unfiltered-by-metadata source-scoped query
    # still works exactly as before this task's changes. ---
    try:
        context, ids, texts, metadatas, distances = retrieve_context(
            "What does IT manage?",
            target_collection=test_collection,
            sources=["doc_it.txt"],
        )
        check(
            "10. Plain source-only retrieval (no metadata filters) still works",
            len(ids) > 0 and all(m.get("source") == "doc_it.txt" for m in metadatas),
        )
    except PipelineError as error:
        check(f"10. plain source-only retrieval (error: {error})", False)

finally:
    chroma_client.delete_collection("test_metadata_filtering_tmp")

print(f"\n{sum(results)}/{len(results)} checks passed.")
if not all(results):
    sys.exit(1)
