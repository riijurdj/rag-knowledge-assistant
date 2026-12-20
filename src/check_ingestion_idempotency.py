import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from rag_pipeline_e2e import (
    ingest_document, compute_doc_hash, chroma_client, PipelineError,
    splitter, APP_LOG_FILE,
)

# ============================================================
# PURPOSE
# ============================================================
# This is Step 1.6's verification script. It does NOT test ingest_document()
# in isolation with mocks - it calls the real function, against a real
# (throwaway) Chroma collection, with real Ollama embedding calls. That's
# deliberate: the whole point of idempotency here is "does a second call
# with the same/changed/duplicate content behave correctly against the
# actual storage layer", which a mocked test couldn't prove.
#
# Each check is wrapped in its own try/except so one failing assertion
# doesn't prevent the remaining checks from running and reporting their
# own PASS/FAIL - per "If anything fails, include the error message so we
# can debug" (Step 1.6), seeing all 5 results at once is more useful than
# stopping at the first failure.
#
# The test collection is created fresh and deleted in a finally block, so
# a failed run never leaves stray data behind for the next run to trip
# over, and this script can be re-run as many times as needed.


# A realistic multi-paragraph sample document (not the real
# api_troubleshooting.txt - this script intentionally never touches that
# collection) long enough to split into more than one chunk at
# chunk_size=500, so check 1's chunk-count assertion is actually
# exercising something.
SAMPLE_TEXT = """Remote Work Policy

Employees may work remotely up to three days per week with manager approval. Remote work arrangements must be documented in the employee's HR file and reviewed every six months.

Equipment Requirements

Employees working remotely are responsible for maintaining a secure home network and using company-issued devices for all work-related tasks. Personal devices may not be used to access confidential company data.

Expense Reimbursement

Reasonable home-office expenses, such as ergonomic equipment and internet costs up to a specified monthly cap, may be reimbursed with proper documentation submitted through the expense portal."""

# Check 3 re-ingests this under the SAME source name as an "edited"
# version - one extra paragraph is enough to change the content hash
# without needing a whole new document.
EDITED_TEXT = SAMPLE_TEXT + """

Exception Process

Employees requesting an exception to the three-day limit must submit a written justification to HR for leadership review."""


def count_embedding_log_lines():
    """
    Count how many times the app log has recorded an embedding call so
    far, by counting lines matching the exact message ingest_document()
    logs before calling embed_texts(): "Embedding %d chunks with %s."
    Used by check 2 to prove "unchanged" skips the embedding call
    entirely, not just that it returns the right status string.
    """
    if not APP_LOG_FILE.exists():
        return 0
    return sum(
        1 for line in APP_LOG_FILE.read_text(encoding="utf-8").splitlines()
        if "Embedding" in line and "chunks" in line
    )


def main():
    # A throwaway collection, isolated from both the real troubleshooting
    # collection and the real uploaded_documents_local collection - so
    # this script can never corrupt production data, and re-running it
    # never accumulates leftover test chunks across runs.
    test_collection = chroma_client.get_or_create_collection("test_ingestion_tmp")

    # (passed: bool) per check, so the summary at the end can report
    # "N/5 passed" without re-deriving it from print output.
    results = []

    # State carried from earlier checks into later ones - stays None if
    # the check that was supposed to set it failed outright (e.g. an
    # unexpected exception before the value could be captured), so later
    # checks can detect that and skip cleanly instead of crashing on a
    # missing value.
    result1 = None
    old_hash = None

    try:
        # ------------------------------------------------------------
        # Check 1: ingest sample text as day1_sample.txt
        # Expected: status="ingested", chunk_count = N
        # ------------------------------------------------------------
        try:
            # Derive the expected chunk count the same way ingest_document()
            # does internally, instead of hardcoding a number that would
            # silently go stale if SAMPLE_TEXT or the splitter config ever
            # changes.
            expected_chunk_count = len(splitter.split_text(SAMPLE_TEXT))

            result1 = ingest_document(
                SAMPLE_TEXT, "day1_sample.txt", target_collection=test_collection
            )

            assert result1.status == "ingested", (
                f"expected status='ingested' on first ingestion, got '{result1.status}'"
            )
            assert result1.chunk_count == expected_chunk_count, (
                f"expected {expected_chunk_count} chunks, got {result1.chunk_count}"
            )

            print(
                f"Check 1 PASS: ingested 'day1_sample.txt' as {result1.chunk_count} "
                f"chunks (doc_hash={result1.doc_hash})."
            )
            results.append(True)
            old_hash = result1.doc_hash
        except AssertionError as error:
            print(f"Check 1 FAIL: {error}")
            results.append(False)

        # ------------------------------------------------------------
        # Check 2: ingest the identical text again
        # Expected: status="unchanged", count still N, no new "Embedding
        # ... chunks" log line (i.e. the embedding model is never called).
        # ------------------------------------------------------------
        try:
            if result1 is None:
                raise AssertionError("skipped: check 1 did not produce a usable result")

            embedding_calls_before = count_embedding_log_lines()

            result2 = ingest_document(
                SAMPLE_TEXT, "day1_sample.txt", target_collection=test_collection
            )

            embedding_calls_after = count_embedding_log_lines()

            assert result2.status == "unchanged", (
                f"expected status='unchanged' on identical re-ingestion, got '{result2.status}'"
            )
            assert result2.chunk_count == result1.chunk_count, (
                f"expected chunk_count to stay {result1.chunk_count}, got {result2.chunk_count}"
            )
            assert embedding_calls_after == embedding_calls_before, (
                f"expected no new embedding call, but the app log gained "
                f"{embedding_calls_after - embedding_calls_before} 'Embedding ... chunks' line(s) "
                "- unchanged ingestion should skip embed_texts() entirely"
            )

            print(
                f"Check 2 PASS: re-ingesting identical content returned 'unchanged' "
                f"with {result2.chunk_count} chunks and triggered 0 new embedding calls."
            )
            results.append(True)
        except AssertionError as error:
            print(f"Check 2 FAIL: {error}")
            results.append(False)

        # ------------------------------------------------------------
        # Check 3: add a paragraph and re-ingest under the same filename
        # Expected: status="replaced", no chunks remain with the old hash.
        # ------------------------------------------------------------
        try:
            if old_hash is None:
                raise AssertionError("skipped: no old_hash available from check 1")

            result3 = ingest_document(
                EDITED_TEXT, "day1_sample.txt", target_collection=test_collection
            )

            assert result3.status == "replaced", (
                f"expected status='replaced' after editing the same source, got '{result3.status}'"
            )

            # Prove the OLD version's chunks are actually gone, not just
            # that the new version was added alongside them.
            leftover = test_collection.get(
                where={"$and": [{"source": "day1_sample.txt"}, {"doc_hash": old_hash}]}
            )
            assert len(leftover["ids"]) == 0, (
                f"expected 0 chunks left with the old doc_hash={old_hash}, "
                f"found {len(leftover['ids'])}: {leftover['ids']}"
            )

            print(
                f"Check 3 PASS: editing 'day1_sample.txt' returned 'replaced' "
                f"(new doc_hash={result3.doc_hash}) and left 0 chunks with the old hash."
            )
            results.append(True)
        except AssertionError as error:
            print(f"Check 3 FAIL: {error}")
            results.append(False)

        # ------------------------------------------------------------
        # Check 4: ingest the same (edited) content as day1_copy.txt
        # Expected: per ADR-001 Decision C.
        # ------------------------------------------------------------
        # PREDICTION (write this before running, per Step 1.6):
        # ingest_document()'s Decision-C check runs BEFORE the
        # same-source check, and looks for the doc_hash under any OTHER
        # source name. After check 3, "day1_sample.txt" already holds
        # this exact content's hash. So ingesting the same content under
        # a new name "day1_copy.txt" should find "day1_sample.txt" as an
        # existing source with that hash and return status="duplicate",
        # duplicate_of="day1_sample.txt", WITHOUT storing anything new or
        # calling the embedding model.
        try:
            embedding_calls_before = count_embedding_log_lines()

            result4 = ingest_document(
                EDITED_TEXT, "day1_copy.txt", target_collection=test_collection
            )

            embedding_calls_after = count_embedding_log_lines()

            assert result4.status == "duplicate", (
                f"prediction was 'duplicate', got '{result4.status}'"
            )
            assert result4.duplicate_of == "day1_sample.txt", (
                f"expected duplicate_of='day1_sample.txt', got '{result4.duplicate_of}'"
            )
            assert embedding_calls_after == embedding_calls_before, (
                "expected no new embedding call for a duplicate - nothing new should be stored"
            )

            print(
                f"Check 4 PASS: ingesting the same content as 'day1_copy.txt' matched the "
                f"prediction - status='duplicate', duplicate_of='{result4.duplicate_of}'."
            )
            results.append(True)
        except AssertionError as error:
            print(f"Check 4 FAIL: {error}")
            results.append(False)

        # ------------------------------------------------------------
        # Check 5: ingest whitespace-only text
        # Expected: raises PipelineError.
        # ------------------------------------------------------------
        try:
            ingest_document("   ", "whitespace.txt", target_collection=test_collection)
        except PipelineError:
            # This IS the success path for this check - the whole point
            # is that empty/whitespace-only input must be rejected before
            # any chunking or embedding is attempted.
            print("Check 5 PASS: whitespace-only text correctly raised PipelineError.")
            results.append(True)
        else:
            print("Check 5 FAIL: expected PipelineError to be raised, but nothing was raised.")
            results.append(False)

    finally:
        # Runs even if a check above raised something unexpected (not
        # just AssertionError) - the throwaway collection must never
        # survive this script, or the next run would start from
        # already-populated state instead of a clean slate.
        chroma_client.delete_collection("test_ingestion_tmp")

    passed_count = sum(results)
    print(f"\n{passed_count}/{len(results)} checks passed.")
    if passed_count < len(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
