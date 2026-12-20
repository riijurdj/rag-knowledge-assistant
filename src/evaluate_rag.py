# ============================================================
# PURPOSE AND LOGIC OF THIS FILE
# ============================================================
#
# This file is the evaluation harness for the local RAG pipeline
# defined in rag_pipeline_e2e.py. A working RAG application is not
# the same thing as a correct one -- the pipeline can run without
# crashing and still retrieve the wrong evidence, ignore the
# evidence it did retrieve, or hallucinate unsupported claims.
# This script exists to catch those problems in a repeatable way
# instead of relying on manually re-typing questions into the CLI.
#
# What it does, step by step:
#   1. Loads a small, hand-written set of test questions from
#      data/rag_evaluation_cases.json. Each case records a question,
#      what outcome is expected, which evidence phrases should show
#      up in the retrieved context, and whether the question is
#      supposed to be refused (because it is out of scope for the
#      source document).
#   2. Ingests the source document once (not once per question --
#      that would be wasteful and is unnecessary since ingestion is
#      idempotent via Chroma's upsert).
#   3. Runs every test question through the real pipeline
#      (answer_question), exactly as the interactive CLI would.
#   4. For each answer, checks two cheap, diagnostic signals:
#        a) Evidence check -- do the expected key phrases appear
#           in the chunks that were actually retrieved? This tells
#           us whether retrieval did its job.
#        b) Refusal check -- does the generated answer contain
#           recognizable "I don't know" / "not in context" language?
#           This matters for the out-of-scope question, where the
#           correct behavior is to refuse rather than invent an
#           answer.
#   5. Assigns a status per case (PASS / REVIEW / FAIL) based on
#      those signals, and writes everything -- retrieved chunks,
#      distances, evidence found/missing, the generated answer, and
#      the reasoning -- to logs/rag_evaluation_results.json so the
#      results can be inspected after the run finishes.
#
# Important limitation (by design, not an oversight):
#   Matching phrases in text is a cheap heuristic. It can confirm
#   that the right words were retrieved or that a refusal-shaped
#   sentence was produced, but it CANNOT confirm that the answer is
#   semantically correct, fully grounded, or free of unsupported
#   claims. That is why most passing cases are still labeled REVIEW
#   instead of PASS -- REVIEW means "the basic diagnostic looks
#   fine, but a human still needs to read the answer."
# ============================================================

import json  # Read/write the evaluation dataset and results as JSON.
import re  # Used by normalize_text() to collapse whitespace before matching.
from datetime import datetime, timezone  # Timestamp each evaluation run.
from pathlib import Path  # Build filesystem paths that work on any OS.
from answer_checks import looks_like_refusal

# Reuse the exact same pipeline the interactive CLI uses, so the
# evaluation reflects real pipeline behavior rather than a separate
# re-implementation that could drift out of sync.
from rag_pipeline_e2e import (
    answer_question,
    collection,
    ingest_default_document,
    PipelineError,
)


# ============================================================
# Paths and configuration
# ============================================================

# This file lives in src/, so parent.parent is the project root
# (fde-phase1-rag/), regardless of the current working directory
# the script is launched from.
PROJECT_ROOT = Path(__file__).parent.parent

# Input: the hand-written evaluation questions and expectations.
EVALUATION_FILE = PROJECT_ROOT / "data" / "rag_evaluation_cases.json"
# Output: the full results of the most recent evaluation run.
RESULTS_FILE = PROJECT_ROOT / "logs" / "rag_evaluation_results.json"

# Ensure logs/ exists before we try to write results into it,
# in case this script is run before the pipeline has created it.
RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)


# ============================================================
# Dataset loading
# ============================================================

def load_evaluation_cases():
    """Load evaluation cases from the JSON dataset."""

    # Read and parse the dataset file. If the file is missing or
    # contains invalid JSON, this raises naturally (OSError /
    # json.JSONDecodeError), which the entry point at the bottom
    # of this file catches and reports as a setup failure.
    with EVALUATION_FILE.open("r", encoding="utf-8") as file:
        cases = json.load(file)

    # Guard against a malformed dataset (e.g. a dict instead of a
    # list of cases) before we try to iterate over it below.
    if not isinstance(cases, list):
        raise ValueError("Evaluation dataset must contain a JSON list.")

    # Every test case must carry these fields, or evaluate_case()
    # will fail later with a confusing KeyError instead of a clear
    # message pointing at the specific malformed case.
    required_fields = {
        "id",
        "question",
        "expected_outcome",
        "expected_evidence",
        "expect_refusal",
    }

    for case in cases:
        missing_fields = required_fields - case.keys()

        if missing_fields:
            raise ValueError(
                f"Test case {case.get('id', '<unknown>')} "
                f"is missing fields: {sorted(missing_fields)}"
            )

    return cases


# ============================================================
# Basic evaluation checks
# ============================================================

def normalize_text(text):
    """Normalize text for basic, case-insensitive matching."""

    # Lowercase so "Database" and "database" match, then collapse
    # any run of whitespace (newlines, tabs, multiple spaces) down
    # to a single space so phrase matching isn't thrown off by
    # formatting differences between the source document and the
    # model's generated prose.
    return re.sub(r"\s+", " ", text.lower()).strip()


def evaluate_case(
    case,
    answer,
    retrieved_ids,
    retrieved_texts,
    retrieved_distances,
):
    """
    Run basic diagnostic checks for retrieval evidence and refusal.
    These checks do not establish semantic correctness or prove
    that the generated answer is fully grounded.
    """

    # Join all retrieved chunks into one searchable blob so an
    # expected phrase counts as "found" if it appears in ANY of the
    # retrieved chunks, regardless of which chunk it landed in.
    combined_context = normalize_text(" ".join(retrieved_texts))
    normalized_answer = normalize_text(answer)

    # --------------------------------------------------------
    # 1. Check expected evidence in retrieved context.
    #    Note: this checks the RETRIEVED CONTEXT, not the generated
    #    answer. It answers "did retrieval surface the right
    #    passages?", which is a different question from "did the
    #    model use them correctly?".
    # --------------------------------------------------------
    expected_evidence = case["expected_evidence"]

    evidence_found = [
        evidence
        for evidence in expected_evidence
        if normalize_text(evidence) in combined_context
    ]

    evidence_missing = [
        evidence
        for evidence in expected_evidence
        if normalize_text(evidence) not in combined_context
    ]

    # Evidence coverage is just the fraction of expected phrases
    # that were actually retrieved. 1.0 means every expected phrase
    # showed up somewhere in the retrieved chunks; None means this
    # case has no expected evidence defined (e.g. the refusal case,
    # where there is nothing in-scope to expect).
    if expected_evidence:
        evidence_coverage = (
            len(evidence_found) / len(expected_evidence)
        )
    else:
        evidence_coverage = None

    # --------------------------------------------------------
    # 2. Detect likely refusal language.
    #    This is a plain substring search over a fixed phrase list,
    #    not a semantic classifier. It will miss refusals phrased
    #    unusually, and it could in theory false-positive on a
    #    supported answer that happens to use similar wording.
    # --------------------------------------------------------
    refusal_detected = looks_like_refusal(answer)

    expect_refusal = case["expect_refusal"]

    # --------------------------------------------------------
    # 3. Assign a diagnostic status.
    #    The branches below are checked in priority order: an empty
    #    answer is always a FAIL regardless of what was expected,
    #    then refusal-expectation is resolved, then (for supported
    #    questions) evidence coverage is resolved. Only one branch
    #    runs per case, so the order encodes which signal "wins"
    #    when more than one could apply.
    # --------------------------------------------------------
    if not answer.strip():
        outcome_status = "FAIL"
        outcome_reason = "The generated answer is empty."

    elif expect_refusal:
        if refusal_detected:
            outcome_status = "PASS"
            outcome_reason = (
                "A recognized refusal phrase was detected. "
                "Semantic correctness is not guaranteed."
            )
        else:
            outcome_status = "REVIEW"
            outcome_reason = (
                "No recognized refusal phrase was detected. "
                "Inspect the answer manually."
            )

    elif refusal_detected:
        outcome_status = "REVIEW"
        outcome_reason = (
            "The response appears to contain refusal language, "
            "although an answer was expected. Inspect manually."
        )

    elif not expected_evidence:
        outcome_status = "REVIEW"
        outcome_reason = (
            "No expected evidence was defined for this supported "
            "question. Review the evaluation dataset."
        )

    elif evidence_missing:
        outcome_status = "REVIEW"
        outcome_reason = (
            "Some expected evidence was not found in the retrieved "
            "context. Inspect retrieval quality."
        )

    else:
        outcome_status = "REVIEW"
        outcome_reason = (
            "All expected evidence phrases were found in the "
            "retrieved context. Answer correctness and groundedness "
            "still require manual verification."
        )

    # Return every intermediate signal, not just the final status,
    # so a human reviewing logs/rag_evaluation_results.json later
    # can see exactly WHY a case was marked PASS/REVIEW/FAIL without
    # having to rerun the pipeline. infrastructure_error is always
    # None here because this function only runs after a successful
    # answer_question() call; run_evaluation() fills that field in
    # separately when the pipeline call itself raises.
    return {
        "test_id": case["id"],
        "question": case["question"],
        "expected_outcome": case["expected_outcome"],
        "expect_refusal": expect_refusal,
        "retrieved_chunk_ids": list(retrieved_ids),
        "retrieved_distances": [
            float(distance) for distance in retrieved_distances
        ],
        "expected_evidence": expected_evidence,
        "evidence_found": evidence_found,
        "evidence_missing": evidence_missing,
        "evidence_coverage": evidence_coverage,
        "refusal_detected": refusal_detected,
        "generated_answer": answer,
        "status": outcome_status,
        "evaluation_reason": outcome_reason,
        "infrastructure_error": None,
    }


# ============================================================
# Evaluation runner
# ============================================================

def run_evaluation():
    """
    Orchestrate a full evaluation run: load cases, ingest the
    document once, run every case through the real pipeline, score
    each one, and persist results after every case so a crash
    partway through doesn't lose earlier results.
    """

    cases = load_evaluation_cases()

    print("=" * 65)
    print("RAG EVALUATION")
    print("=" * 65)
    print("Test cases:", len(cases))
    print("Dataset:", EVALUATION_FILE)

    results = []

    # Ingest once, not once per test case. Chroma's upsert makes
    # this idempotent, but re-embedding the whole document for every
    # single question would be slow and pointless -- the knowledge
    # base doesn't change between questions in one evaluation run.
    print("\nIngesting source document...")

    try:
        ingest_result = ingest_default_document()
        print(f"Ingestion completed ({ingest_result.status}).")

    except PipelineError as error:
        # If ingestion itself fails (e.g. Ollama is down), none of
        # the test cases can run meaningfully. Record a single
        # top-level infrastructure error, save it, and stop instead
        # of attempting three more calls that would fail the same
        # way.
        print("\nIngestion failed:", error)

        results.append({
            "test_id": None,
            "status": "INFRASTRUCTURE_ERROR",
            "infrastructure_error": str(error),
        })

        save_results(results)
        print("\nEvaluation stopped because ingestion failed.")
        return results

    # Run each question through the existing RAG pipeline, exactly
    # as a real user would via the interactive CLI.
    for index, case in enumerate(cases, start=1):

        print("\n" + "=" * 65)
        print(f"Test {index}/{len(cases)}: {case['id']}")
        print("Question:", case["question"])

        try:
            # Same function the interactive CLI calls -- this is
            # the real retrieve-then-generate pipeline, not a mock.
            (
                answer,
                retrieved_ids,
                retrieved_texts,
                retrieved_metadatas,
                retrieved_distances,
            # target_collection=collection: answer_question() now defaults
            # to uploaded_collection (ADR-002), so this evaluation of the
            # troubleshooting document must keep pointing at it explicitly.
            ) = answer_question(case["question"], target_collection=collection)

            result = evaluate_case(
                case=case,
                answer=answer,
                retrieved_ids=retrieved_ids,
                retrieved_texts=retrieved_texts,
                retrieved_distances=retrieved_distances,
            )

            # Preserve the actual retrieved text for manual inspection.
            # evaluate_case() only returns IDs/evidence/distances; the
            # full chunk text and metadata are attached here so a
            # human reviewing the JSON later doesn't have to re-run
            # retrieval to see what the model actually saw.
            result["retrieved_chunks"] = [
                {
                    "id": chunk_id,
                    "text": chunk_text,
                    "metadata": metadata,
                    "distance": float(distance),
                }
                for chunk_id, chunk_text, metadata, distance in zip(
                    retrieved_ids,
                    retrieved_texts,
                    retrieved_metadatas,
                    retrieved_distances,
                )
            ]

            print("Retrieved IDs:", list(retrieved_ids))
            print("Distances:", list(retrieved_distances))
            print("Evidence found:", result["evidence_found"])
            print("Evidence missing:", result["evidence_missing"])
            print("Refusal detected:", result["refusal_detected"])
            print("Status:", result["status"])
            print("Reason:", result["evaluation_reason"])

        except PipelineError as error:
            # A failed API request (e.g. Ollama unreachable mid-run,
            # or a retry budget exhausted) is an INFRASTRUCTURE
            # problem, not an answer-quality problem. Keeping this
            # status distinct from PASS/FAIL/REVIEW means a flaky
            # service outage doesn't get misread as "the model gave
            # a bad answer" -- it's recorded as "we couldn't test
            # this case at all."
            result = {
                "test_id": case["id"],
                "question": case["question"],
                "status": "INFRASTRUCTURE_ERROR",
                "infrastructure_error": str(error),
            }

            print("Infrastructure error:", error)

        results.append(result)

        # Save after every case (not just once at the end) so partial
        # results survive a later failure -- if case 3 crashes the
        # script, results for cases 1 and 2 are already on disk.
        save_results(results)

    print_summary(results)

    return results


# ============================================================
# Result persistence
# ============================================================

def save_results(results):
    """Save current results as JSON."""

    # Wrap the results list with a timestamp so it's clear WHEN this
    # evaluation was run -- useful once multiple runs are compared
    # over time to check for regressions after a prompt or retrieval
    # change.
    output = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }

    # Overwrite the results file each call (not append) -- this
    # function is called after every single case with the full
    # results list so far, so the file always reflects the complete,
    # current state of the run rather than a partial fragment.
    with RESULTS_FILE.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)

    print("Results saved to:", RESULTS_FILE)


# ============================================================
# Summary
# ============================================================

def print_summary(results):
    """Print an aggregate count of each outcome status across all cases."""

    total = len(results)

    passed = sum(
        result.get("status") == "PASS"
        for result in results
    )

    failed = sum(
        result.get("status") == "FAIL"
        for result in results
    )

    review = sum(
        result.get("status") == "REVIEW"
        for result in results
    )

    infrastructure_errors = sum(
        result.get("status") == "INFRASTRUCTURE_ERROR"
        for result in results
    )

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)
    print("Total cases:", total)
    print("PASS:", passed)
    print("FAIL:", failed)
    print("REVIEW:", review)
    print("Infrastructure errors:", infrastructure_errors)
    print("Results file:", RESULTS_FILE)

    print(
        "\nNote: PASS indicates that a basic diagnostic check passed. "
        "It does not prove semantic correctness or groundedness."
    )


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    try:
        run_evaluation()

    # These exceptions are raised by load_evaluation_cases() before
    # any pipeline calls happen -- a missing/unreadable dataset file,
    # invalid JSON, or a case missing required fields. They are kept
    # separate from PipelineError (handled per-case inside
    # run_evaluation) because they mean the evaluation never started
    # at all, rather than a single case failing mid-run.
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print("\nEvaluation setup failed:", error)