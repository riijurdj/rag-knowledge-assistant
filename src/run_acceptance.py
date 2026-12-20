# ============================================================
# PURPOSE AND LOGIC OF THIS FILE
# ============================================================
#
# End-to-end acceptance test for the HR policy bot (Day 2's critical-
# path check): ingest a small, known HR document set into the uploads
# collection, then confirm questions are answered ONLY from the
# uploaded documents -- with the right source file cited, unsupported
# questions refused, and a scope-restricted search correctly unable to
# see documents outside its selection.
#
# This is a stricter test than evaluate_rag.py's evidence/refusal
# check: on top of reusing evaluate_case() for that same diagnostic,
# every answerable case here also asserts WHICH FILE the answer is
# grounded in (expected_source), and the scope case asserts that a
# document explicitly excluded via `sources` never leaks into the
# retrieved chunks -- proving the `where={"source": {"$in": ...}}`
# filter (Step 1.5a) actually restricts retrieval, not just that the
# model happens to avoid mentioning the excluded content.
#
# Depends on two pieces that don't exist yet and are intentionally
# NOT created by this script (per the Day 2 prompt): `extract_text()`
# in src/text_extraction.py, and `target_collection`/`sources`
# parameters on `answer_question()`. Until those are written, running
# this script will fail with a clear ImportError or TypeError --
# that failure IS the integration point this harness is meant to
# exercise once Step 1.5 is done.
#
# What it does, step by step:
#   1. Reads the 3 corpus files from data/test_corpus/, extracts their
#      text, and ingests each into uploaded_documents_local.
#   2. Loads the 9 acceptance cases from data/acceptance_cases.json.
#   3. Runs every case through answer_question(), scoped to the
#      uploads collection and (for the scope case) a restricted
#      source list.
#   4. Scores each case with evaluate_case() (evidence/refusal
#      diagnostics, reused from evaluate_rag.py) PLUS a source check
#      (did the expected file show up, and for the scope case, did an
#      excluded file NOT show up).
#   5. The ambiguous case (expect_refusal=None) is deliberately never
#      scored PASS/FAIL -- only observed and recorded, per the Day 2
#      instructions.
#   6. Prints a summary and saves full results to a DATED file
#      (logs/acceptance_<YYYY-MM-DD>.json), so multiple runs on
#      different days don't overwrite each other the way
#      rag_evaluation_results.json does.
# ============================================================

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from rag_pipeline_e2e import (
    answer_question,
    ingest_document,
    uploaded_collection,
    PipelineError,
)
from evaluate_rag import evaluate_case

# Not created by this script on purpose -- see the header comment.
# This import will fail until Step 1.5b (move extraction out of the
# UI) is done; that's expected, not a bug in this harness.
from text_extraction import extract_text


# ============================================================
# Paths and configuration
# ============================================================

PROJECT_ROOT = Path(__file__).parent.parent

CORPUS_DIR = PROJECT_ROOT / "data" / "test_corpus"
# Named explicitly (not a glob) so the corpus set stays exactly what
# the acceptance cases were written against -- an accidental extra
# file in this folder shouldn't silently change what gets ingested.
CORPUS_FILENAMES = ["leave_policy.pdf", "travel_reimbursement.md", "work_from_home.txt"]

CASES_FILE = PROJECT_ROOT / "data" / "acceptance_cases.json"

LOGS_DIR = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
# Dated, not overwritten on every run -- unlike rag_evaluation_results.json,
# so a regression introduced today is still visible after tomorrow's run.
RESULTS_FILE = LOGS_DIR / f"acceptance_{datetime.now(timezone.utc).strftime('%Y-%m-%d')}.json"


# ============================================================
# Dataset loading
# ============================================================

def load_acceptance_cases():
    """Load the 9 acceptance cases from data/acceptance_cases.json."""

    with CASES_FILE.open("r", encoding="utf-8") as file:
        cases = json.load(file)

    if not isinstance(cases, list):
        raise ValueError("Acceptance dataset must contain a JSON list.")

    required_fields = {
        "id", "question", "expected_outcome", "expected_evidence",
        "expect_refusal", "expected_source",
    }
    for case in cases:
        missing_fields = required_fields - case.keys()
        if missing_fields:
            raise ValueError(
                f"Case {case.get('id', '<unknown>')} is missing fields: {sorted(missing_fields)}"
            )

    return cases


# ============================================================
# Corpus ingestion
# ============================================================

def ingest_corpus():
    """
    Extract and ingest each file in CORPUS_FILENAMES into
    uploaded_documents_local. Returns the list of IngestResult
    objects. Raises PipelineError (uncaught here) if any file fails
    to extract or ingest -- the caller decides how to report that,
    since without the full corpus indexed, no acceptance case can be
    evaluated meaningfully.
    """
    results = []
    for filename in CORPUS_FILENAMES:
        file_path = CORPUS_DIR / filename
        file_bytes = file_path.read_bytes()

        # extract_text() is expected to look up the right extractor by
        # extension and raise ValueError for an unsupported type --
        # not caught here, since every filename in CORPUS_FILENAMES is
        # a known-good fixture; a ValueError here would mean the
        # fixture itself is wrong, not a runtime condition to recover
        # from.
        text = extract_text(filename, file_bytes)

        ingest_result = ingest_document(text, filename, target_collection=uploaded_collection)
        print(f"Ingested '{filename}': {ingest_result.status} ({ingest_result.chunk_count} chunks)")
        results.append(ingest_result)

    return results


# ============================================================
# Source verification
# ============================================================

def check_sources(case, retrieved_metadatas):
    """
    Verify WHICH FILE the retrieved chunks came from, on top of
    evaluate_case()'s evidence/refusal diagnostics (which only look at
    chunk TEXT, never at where it came from).

    Returns a dict:
      - expected_source_found: True if expected_source is None (not
        applicable for this case), or if it appears among the
        retrieved chunks' "source" metadata.
      - excluded_sources_leaked: list of any retrieved "source" values
        that fall outside this case's `sources` restriction -- empty
        list if the case has no `sources` restriction, or if the
        restriction was correctly respected. A non-empty list here
        means the `where={"source": {"$in": sources}}` filter failed
        to actually scope retrieval.
    """
    retrieved_sources = {meta.get("source") for meta in retrieved_metadatas}

    expected_source = case.get("expected_source")
    expected_source_found = expected_source is None or expected_source in retrieved_sources

    allowed_sources = case.get("sources")
    if allowed_sources:
        excluded_sources_leaked = sorted(retrieved_sources - set(allowed_sources))
    else:
        excluded_sources_leaked = []

    return {
        "retrieved_sources": sorted(s for s in retrieved_sources if s is not None),
        "expected_source_found": expected_source_found,
        "excluded_sources_leaked": excluded_sources_leaked,
    }


# ============================================================
# Per-case acceptance verdict
# ============================================================

def determine_acceptance_status(case, diagnostic, source_result):
    """
    Combine evaluate_case()'s diagnostic (evidence coverage, refusal
    detection) with the source check above into ONE acceptance
    verdict per case: "PASS", "FAIL", or "OBSERVE".

    This is intentionally stricter/more decisive than evaluate_case()'s
    own PASS/REVIEW/FAIL: evaluate_case() hedges with REVIEW for
    answerable cases because phrase-matching can't prove groundedness.
    For acceptance testing we DO need a clear PASS/FAIL per the Day 2
    table ("5 answerable -> PASS, with expected_source among the
    retrieved sources"), so this function sets the bar explicitly:
    full evidence coverage AND the right file cited.
    """
    # The ambiguous case is never scored -- there is no "correct"
    # behavior to check it against, only a behavior to record.
    if case["expect_refusal"] is None:
        return "OBSERVE"

    if not source_result["expected_source_found"]:
        return "FAIL"
    if source_result["excluded_sources_leaked"]:
        return "FAIL"

    if case["expect_refusal"]:
        return "PASS" if diagnostic["refusal_detected"] else "FAIL"

    # Answerable case: every expected evidence phrase must have been
    # retrieved. evidence_coverage is None only when a case defines no
    # expected_evidence at all, which none of the 5 answerable cases
    # do, so this comparison is safe.
    return "PASS" if diagnostic["evidence_coverage"] == 1.0 else "FAIL"


# ============================================================
# Acceptance runner
# ============================================================

def run_acceptance():
    cases = load_acceptance_cases()

    print("=" * 65)
    print("ACCEPTANCE TEST: HR POLICY BOT")
    print("=" * 65)
    print("Cases:", len(cases))
    print("Corpus:", CORPUS_DIR)

    print("\nIngesting corpus...")
    try:
        ingest_corpus()
    except PipelineError as error:
        print("\nCorpus ingestion failed:", error)
        results = [{
            "test_id": None,
            "status": "INFRASTRUCTURE_ERROR",
            "infrastructure_error": str(error),
        }]
        save_results(results)
        print("\nAcceptance run stopped because ingestion failed.")
        return results

    results = []

    for index, case in enumerate(cases, start=1):
        print("\n" + "=" * 65)
        print(f"Case {index}/{len(cases)}: {case['id']}")
        print("Question:", case["question"])

        try:
            (
                answer,
                retrieved_ids,
                retrieved_texts,
                retrieved_metadatas,
                retrieved_distances,
            ) = answer_question(
                case["question"],
                target_collection=uploaded_collection,
                sources=case.get("sources"),
            )
        except PipelineError as error:
            # Same principle as evaluate_rag.py: a failed pipeline call
            # is an infrastructure problem for THIS case, not evidence
            # that the bot answered incorrectly -- kept distinct so a
            # flaky Ollama call isn't misread as a real acceptance
            # failure.
            result = {
                "test_id": case["id"],
                "question": case["question"],
                "status": "INFRASTRUCTURE_ERROR",
                "infrastructure_error": str(error),
            }
            print("Infrastructure error:", error)
            results.append(result)
            save_results(results)
            continue

        diagnostic = evaluate_case(
            case=case,
            answer=answer,
            retrieved_ids=retrieved_ids,
            retrieved_texts=retrieved_texts,
            retrieved_distances=retrieved_distances,
        )
        source_result = check_sources(case, retrieved_metadatas)
        acceptance_status = determine_acceptance_status(case, diagnostic, source_result)

        result = {
            **diagnostic,
            "acceptance_status": acceptance_status,
            "source_check": source_result,
            "sources_restricted_to": case.get("sources"),
            "retrieved_chunks": [
                {
                    "id": chunk_id,
                    "text": chunk_text,
                    "metadata": metadata,
                    "distance": float(distance),
                }
                for chunk_id, chunk_text, metadata, distance in zip(
                    retrieved_ids, retrieved_texts, retrieved_metadatas, retrieved_distances,
                )
            ],
        }

        print("Retrieved sources:", source_result["retrieved_sources"])
        print("Expected source found:", source_result["expected_source_found"])
        if source_result["excluded_sources_leaked"]:
            print("EXCLUDED SOURCES LEAKED:", source_result["excluded_sources_leaked"])
        print("Refusal detected:", diagnostic["refusal_detected"])
        print("Acceptance status:", acceptance_status)
        if acceptance_status == "OBSERVE":
            print("Answer (for manual review):", answer)

        results.append(result)
        save_results(results)

    print_summary(results)
    return results


# ============================================================
# Result persistence
# ============================================================

def save_results(results):
    """Save current results as dated JSON -- see RESULTS_FILE above
    for why this doesn't overwrite previous days' runs."""

    output = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }
    with RESULTS_FILE.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)

    print("Results saved to:", RESULTS_FILE)


# ============================================================
# Summary
# ============================================================

def print_summary(results):
    total = len(results)
    passed = sum(r.get("acceptance_status") == "PASS" for r in results)
    failed = sum(r.get("acceptance_status") == "FAIL" for r in results)
    observed = sum(r.get("acceptance_status") == "OBSERVE" for r in results)
    infrastructure_errors = sum(r.get("status") == "INFRASTRUCTURE_ERROR" for r in results)

    print("\n" + "=" * 65)
    print("ACCEPTANCE SUMMARY")
    print("=" * 65)
    print("Total cases:", total)
    print("PASS:", passed)
    print("FAIL:", failed)
    print("OBSERVE (ambiguous, not scored):", observed)
    print("Infrastructure errors:", infrastructure_errors)
    print("Results file:", RESULTS_FILE)

    if failed:
        print("\nFailed cases:")
        for result in results:
            if result.get("acceptance_status") == "FAIL":
                print(f"  - {result['test_id']}: {result['question']}")


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    try:
        run_acceptance()
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print("\nAcceptance run setup failed:", error)
