# ============================================================
# PURPOSE
# ============================================================
# Day 6 Block 3: compares dense, BM25, RRF and alpha-weighted fusion
# (alpha in {0.3, 0.5, 0.7}) retrieval against data/retrieval_eval_cases.json
# (24 cases: 12 exact-term, 12 paraphrase, schema confirmed by direct
# inspection in Day 6 Block 0 - see that file's own validation).
#
# This evaluates RETRIEVAL only (Hit@3, MRR), not generation - it
# calls hybrid_retrieval.retrieve() directly rather than
# answer_question(), since generation quality is a separate concern
# (already covered by run_acceptance.py/evaluate_rag.py) and skipping
# it makes this evaluation 6x+ faster (144 retrieval calls instead of
# 144 retrieval+generation calls).
#
# Relevance label: each case's single expected_source (the existing
# schema - not replaced; see Phase 1's inspection). A case is "valid"
# only if expected_source is actually a filename this run ingested;
# anything else is reported as invalid, never silently mis-scored.

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import reranker as reranker_module
from hybrid_retrieval import retrieve
from rag_pipeline_e2e import PipelineError, chroma_client, ingest_document, list_sources
from rag_service import resolve_upload_metadata
from reranker import RerankerError
from text_extraction import extract_text

PROJECT_ROOT = Path(__file__).parent.parent
CORPUS_DIR = PROJECT_ROOT / "data" / "test_corpus"
CASES_FILE = PROJECT_ROOT / "data" / "retrieval_eval_cases.json"
LOGS_DIR = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_FILE = LOGS_DIR / f"retrieval_eval_{datetime.now(timezone.utc).strftime('%Y-%m-%d')}.json"
RERANKING_RESULTS_FILE = LOGS_DIR / f"reranking_eval_{datetime.now(timezone.utc).strftime('%Y-%m-%d')}.json"

# Day 7 Block 2: declared BEFORE interpreting any result (Phase 2) -
# a decision rule, not a guaranteed outcome.
SUCCESS_CRITERION = {
    "min_overall_hit_at_3_improvement_pp": 5.0,
    "max_p95_latency_increase_ms": 300.0,
}

RERANK_CONFIGS = [
    ("Baseline (no rerank)", False, None),
    ("Rerank (10 candidates)", True, 10),
    ("Rerank (20 candidates)", True, 20),
]

# Dedicated collection, separate from uploaded_collection/collection,
# so this evaluation never touches real indexed data - reused (not
# deleted) across runs since ingestion is idempotent (Day 1) and
# re-embedding the same 9 documents on every run would be wasteful.
EVAL_COLLECTION_NAME = "retrieval_eval_corpus"

CONFIGS = [
    ("Dense", "dense", None),
    ("BM25", "bm25", None),
    ("RRF", "rrf", None),
    ("Alpha 0.3", "alpha", 0.3),
    ("Alpha 0.5", "alpha", 0.5),
    ("Alpha 0.7", "alpha", 0.7),
]

N_RESULTS = 3


def ingest_eval_corpus(eval_collection):
    """Ingest every file in data/test_corpus/ into the dedicated eval
    collection, using the SAME resolve_upload_metadata() precedence
    (doc_metadata.json defaults) the real upload path uses - not a
    special-cased evaluation-only metadata scheme."""
    corpus_files = sorted(p for p in CORPUS_DIR.iterdir() if p.is_file())
    for file_path in corpus_files:
        filename = file_path.name
        file_bytes = file_path.read_bytes()
        text = extract_text(filename, file_bytes)
        metadata = resolve_upload_metadata(filename)
        result = ingest_document(text, filename, metadata=metadata, target_collection=eval_collection)
        print(f"  Ingested '{filename}': {result.status} ({result.chunk_count} chunks)")


def load_and_validate_cases(known_sources):
    """
    Returns (valid_cases, invalid_cases). A case is invalid if its
    expected_source isn't among the sources actually ingested this
    run - reported explicitly, never guessed at or silently dropped.
    """
    with CASES_FILE.open("r", encoding="utf-8") as file:
        cases = json.load(file)

    valid_cases, invalid_cases = [], []
    for case in cases:
        if case.get("expected_source") not in known_sources:
            invalid_cases.append({
                **case,
                "invalid_reason": (
                    f"expected_source '{case.get('expected_source')}' is not among the "
                    f"ingested corpus sources: {sorted(known_sources)}"
                ),
            })
        else:
            valid_cases.append(case)

    return valid_cases, invalid_cases


def score_case(case, eval_collection, mode, alpha):
    """
    Returns (hit, reciprocal_rank, retrieved_sources) for one case
    under one retrieval configuration.
    """
    results = retrieve(
        case["question"], eval_collection, mode=mode, alpha=alpha or 0.5, n_results=N_RESULTS,
    )
    retrieved_sources = [r["source"] for r in results]

    expected = case["expected_source"]
    hit = 1 if expected in retrieved_sources else 0

    reciprocal_rank = 0.0
    for rank, source in enumerate(retrieved_sources, start=1):
        if source == expected:
            reciprocal_rank = 1.0 / rank
            break

    return hit, reciprocal_rank, retrieved_sources


def mean(values):
    return sum(values) / len(values) if values else 0.0


def run_evaluation():
    print("=" * 70)
    print("RETRIEVAL EVALUATION: Dense vs. BM25 vs. RRF vs. Alpha Fusion")
    print("=" * 70)

    eval_collection = chroma_client.get_or_create_collection(EVAL_COLLECTION_NAME)

    print(f"\nIngesting evaluation corpus from {CORPUS_DIR} ...")
    try:
        ingest_eval_corpus(eval_collection)
    except PipelineError as error:
        print(f"\nCorpus ingestion failed: {error}")
        print("Evaluation stopped - cannot score without the corpus indexed.")
        return None

    known_sources = set(list_sources(eval_collection))
    valid_cases, invalid_cases = load_and_validate_cases(known_sources)

    print(f"\nCases loaded: {len(valid_cases) + len(invalid_cases)}")
    print(f"  Valid:   {len(valid_cases)}")
    print(f"  Invalid: {len(invalid_cases)}")
    for case in invalid_cases:
        print(f"    - {case['id']}: {case['invalid_reason']}")

    if not valid_cases:
        print("\nNo valid cases to evaluate. Stopping.")
        return None

    all_per_query_results = []
    summary_rows = []

    for label, mode, alpha in CONFIGS:
        print(f"\nRunning configuration: {label} ...")
        hits_exact, hits_paraphrase = [], []
        rr_exact, rr_paraphrase = [], []

        for case in valid_cases:
            try:
                hit, rr, retrieved_sources = score_case(case, eval_collection, mode, alpha)
            except PipelineError as error:
                print(f"    {case['id']}: retrieval failed ({error}) - scored as a miss (hit=0, rr=0).")
                hit, rr, retrieved_sources = 0, 0.0, []

            bucket_hits = hits_exact if case["type"] == "exact" else hits_paraphrase
            bucket_rr = rr_exact if case["type"] == "exact" else rr_paraphrase
            bucket_hits.append(hit)
            bucket_rr.append(rr)

            all_per_query_results.append({
                "config": label,
                "mode": mode,
                "alpha": alpha,
                "case_id": case["id"],
                "type": case["type"],
                "question": case["question"],
                "expected_source": case["expected_source"],
                "retrieved_sources": retrieved_sources,
                "hit_at_3": hit,
                "reciprocal_rank": rr,
            })

        all_hits = hits_exact + hits_paraphrase
        all_rr = rr_exact + rr_paraphrase

        summary_rows.append({
            "config": label,
            "exact_hit_at_3": mean(hits_exact),
            "paraphrase_hit_at_3": mean(hits_paraphrase),
            "overall_hit_at_3": mean(all_hits),
            "exact_mrr": mean(rr_exact),
            "paraphrase_mrr": mean(rr_paraphrase),
            "overall_mrr": mean(all_rr),
        })

    print_summary_table(summary_rows)
    print_sample_size_caveat(len(valid_cases))

    output = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "valid_case_count": len(valid_cases),
        "invalid_case_count": len(invalid_cases),
        "invalid_cases": invalid_cases,
        "summary": summary_rows,
        "per_query_results": all_per_query_results,
    }
    with RESULTS_FILE.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)
    print(f"\nFull per-query results saved to: {RESULTS_FILE}")

    return summary_rows


def print_summary_table(summary_rows):
    print("\n" + "=" * 70)
    print("COMPARISON TABLE (measured, not placeholder)")
    print("=" * 70)
    header = (
        f"{'Mode':<12} {'ExactHit@3':>11} {'ParaHit@3':>11} {'OverallHit@3':>13} "
        f"{'ExactMRR':>9} {'ParaMRR':>9} {'OverallMRR':>11}"
    )
    print(header)
    print("-" * len(header))
    for row in summary_rows:
        print(
            f"{row['config']:<12} "
            f"{row['exact_hit_at_3']:>11.3f} "
            f"{row['paraphrase_hit_at_3']:>11.3f} "
            f"{row['overall_hit_at_3']:>13.3f} "
            f"{row['exact_mrr']:>9.3f} "
            f"{row['paraphrase_mrr']:>9.3f} "
            f"{row['overall_mrr']:>11.3f}"
        )


def print_sample_size_caveat(valid_case_count):
    print(
        f"\nSample-size note: {valid_case_count} valid cases total, split "
        f"~evenly across exact-term and paraphrase. With ~12 cases per split, "
        f"ONE query flipping from a miss to a hit changes that split's Hit@3 by "
        f"~0.083 (one twelfth) and its MRR similarly. Treat any gap between "
        f"configurations smaller than roughly 1-2 cases' worth of difference as "
        f"DIRECTIONAL, not statistically conclusive - this dataset is not large "
        f"enough to support a confident numeric claim beyond 'mode A looks "
        f"better/worse than mode B on this split', not 'mode A is X% better'."
    )


# ============================================================
# Day 7 Block 2: cross-encoder reranking evaluation
# ============================================================
# Separate from run_evaluation() above (Day 6 Block 3's dense/BM25/
# RRF/alpha comparison) - that function is left completely untouched.
# This re-ingests the same corpus (idempotent per Day 1: a second
# ingest of unchanged content costs a few Chroma .get() calls, zero
# re-embedding) rather than refactoring run_evaluation()'s signature
# to share setup code, per the "don't rewrite working components"
# rule for this task.

def percentile(sorted_values, pct):
    """Linear-interpolation percentile over an already-sorted list.
    Returns 0.0 for an empty list rather than raising."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    k = (len(sorted_values) - 1) * pct
    lower_index = int(k)
    upper_index = min(lower_index + 1, len(sorted_values) - 1)
    if lower_index == upper_index:
        return sorted_values[lower_index]
    fraction = k - lower_index
    return sorted_values[lower_index] + (sorted_values[upper_index] - sorted_values[lower_index]) * fraction


def score_case_timed(case, eval_collection, rerank_enabled, candidates):
    """
    Like score_case(), but also times the retrieve() call itself (wall
    clock, via time.perf_counter() - consistent timing boundary: starts
    right before calling retrieve(), ends right after it returns,
    covering embedding + base retrieval + (if enabled) cross-encoder
    inference, for every configuration alike, so configurations are
    measured comparably).

    Mode is fixed to "dense" here deliberately: this experiment isolates
    the effect of reranking ON TOP OF the existing default retrieval
    mode, not a combination with a hybrid mode - that's a separate
    question from Day 6 Block 3, out of this experiment's scope.
    """
    start = time.perf_counter()
    try:
        results = retrieve(
            case["question"], eval_collection, mode="dense",
            rerank=rerank_enabled, candidates=candidates or 20, n_results=N_RESULTS,
        )
    except RerankerError as error:
        # A genuine reranker failure - reported, not silently treated
        # as "no results" without saying why, and not allowed to crash
        # the whole evaluation run.
        elapsed_ms = (time.perf_counter() - start) * 1000
        return 0, 0.0, [], elapsed_ms, str(error)
    elapsed_ms = (time.perf_counter() - start) * 1000

    retrieved_sources = [r["source"] for r in results]
    expected = case["expected_source"]
    hit = 1 if expected in retrieved_sources else 0

    reciprocal_rank = 0.0
    for rank, source in enumerate(retrieved_sources, start=1):
        if source == expected:
            reciprocal_rank = 1.0 / rank
            break

    return hit, reciprocal_rank, retrieved_sources, elapsed_ms, None


def run_reranking_evaluation():
    print("\n" + "=" * 70)
    print("RERANKING EVALUATION: Baseline vs. Cross-Encoder Reranking")
    print("=" * 70)
    print(
        "\nSuccess criterion, declared BEFORE interpreting results (Phase 2 - a\n"
        "decision rule, not a guaranteed outcome):\n"
        f"  - Overall Hit@3 improves by >= {SUCCESS_CRITERION['min_overall_hit_at_3_improvement_pp']:.0f} percentage points, AND\n"
        f"  - Steady-state p95 latency increases by < {SUCCESS_CRITERION['max_p95_latency_increase_ms']:.0f} ms, AND\n"
        "  - The existing acceptance suite continues to pass."
    )

    eval_collection = chroma_client.get_or_create_collection(EVAL_COLLECTION_NAME)

    print(f"\nIngesting evaluation corpus from {CORPUS_DIR} (idempotent - cheap if already indexed) ...")
    try:
        ingest_eval_corpus(eval_collection)
    except PipelineError as error:
        print(f"\nCorpus ingestion failed: {error}")
        print("Reranking evaluation stopped.")
        return None

    known_sources = set(list_sources(eval_collection))
    valid_cases, invalid_cases = load_and_validate_cases(known_sources)
    print(f"\nValid cases: {len(valid_cases)}  Invalid: {len(invalid_cases)}")
    if not valid_cases:
        print("No valid cases to evaluate. Stopping.")
        return None

    summary_rows = []
    all_per_query = []

    for label, rerank_enabled, candidates in RERANK_CONFIGS:
        print(f"\nRunning configuration: {label} ...")

        if rerank_enabled:
            # Force a fresh model load for THIS configuration's own
            # cold-start measurement. reranker.py's model is a
            # process-wide singleton (by design - see that file's
            # docstring on why), so without this reset, whichever
            # reranking configuration runs SECOND in this loop would
            # show a falsely-fast "cold start" from reusing the first
            # configuration's already-loaded model.
            reranker_module._model = None

        hits_exact, hits_paraphrase = [], []
        rr_exact, rr_paraphrase = [], []
        latencies_ms = []
        cold_start_ms = None
        errors = []

        for index, case in enumerate(valid_cases):
            hit, rr, retrieved_sources, elapsed_ms, error_message = score_case_timed(
                case, eval_collection, rerank_enabled, candidates
            )
            if error_message:
                errors.append((case["id"], error_message))

            if rerank_enabled and index == 0:
                # The first reranking call pays the model-load cost -
                # recorded separately and EXCLUDED from the
                # steady-state latency list below, so the model's
                # one-time cost doesn't distort the "normal request"
                # p50/p95 picture.
                cold_start_ms = elapsed_ms
            else:
                latencies_ms.append(elapsed_ms)

            bucket_hits = hits_exact if case["type"] == "exact" else hits_paraphrase
            bucket_rr = rr_exact if case["type"] == "exact" else rr_paraphrase
            bucket_hits.append(hit)
            bucket_rr.append(rr)

            all_per_query.append({
                "config": label,
                "case_id": case["id"],
                "type": case["type"],
                "expected_source": case["expected_source"],
                "retrieved_sources": retrieved_sources,
                "hit_at_3": hit,
                "reciprocal_rank": rr,
                "latency_ms": elapsed_ms,
                "error": error_message,
            })

        if errors:
            print(f"    {len(errors)} case(s) failed during this configuration:")
            for case_id, message in errors:
                print(f"      - {case_id}: {message}")

        all_hits = hits_exact + hits_paraphrase
        all_rr = rr_exact + rr_paraphrase
        sorted_latencies = sorted(latencies_ms)

        summary_rows.append({
            "config": label,
            "rerank": rerank_enabled,
            "candidates": candidates,
            "exact_hit_at_3": mean(hits_exact),
            "paraphrase_hit_at_3": mean(hits_paraphrase),
            "overall_hit_at_3": mean(all_hits),
            "overall_mrr": mean(all_rr),
            "p50_ms": percentile(sorted_latencies, 0.50),
            "p95_ms": percentile(sorted_latencies, 0.95),
            "cold_start_ms": cold_start_ms,
            "steady_state_n": len(sorted_latencies),
        })

    print_reranking_table(summary_rows)
    evaluate_success_criterion(summary_rows)

    output = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "success_criterion": SUCCESS_CRITERION,
        "valid_case_count": len(valid_cases),
        "invalid_case_count": len(invalid_cases),
        "summary": summary_rows,
        "per_query_results": all_per_query,
    }
    with RERANKING_RESULTS_FILE.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)
    print(f"\nFull per-query reranking results saved to: {RERANKING_RESULTS_FILE}")

    return summary_rows


def print_reranking_table(summary_rows):
    print("\n" + "=" * 100)
    print("RERANKING COMPARISON TABLE (measured, not placeholder)")
    print("=" * 100)
    header = (
        f"{'Configuration':<24} {'Hit@3 exact':>12} {'Hit@3 para':>11} {'Overall Hit@3':>14} "
        f"{'MRR':>7} {'p50 (ms)':>9} {'p95 (ms)':>9} {'Cold start (ms)':>16}"
    )
    print(header)
    print("-" * len(header))
    for row in summary_rows:
        cold = f"{row['cold_start_ms']:.0f}" if row["cold_start_ms"] is not None else "n/a"
        print(
            f"{row['config']:<24} "
            f"{row['exact_hit_at_3']:>12.3f} "
            f"{row['paraphrase_hit_at_3']:>11.3f} "
            f"{row['overall_hit_at_3']:>14.3f} "
            f"{row['overall_mrr']:>7.3f} "
            f"{row['p50_ms']:>9.1f} "
            f"{row['p95_ms']:>9.1f} "
            f"{cold:>16}"
        )
    steady_n = summary_rows[0]["steady_state_n"] if summary_rows else "?"
    print(
        f"\nLatency note: p50/p95 computed over {steady_n} steady-state queries per "
        "configuration (the cold-start query is excluded for reranking configs, timed "
        "and reported separately in its own column). Timing boundary: wall-clock time "
        "of the retrieve() call itself (question embedding + base retrieval + "
        "cross-encoder inference when enabled) - does not include answer generation. "
        f"With only {steady_n} steady-state samples per configuration, the p95 estimate "
        "is itself noisy - treat it as indicative, not a tight statistical bound."
    )


def evaluate_success_criterion(summary_rows):
    baseline = next((row for row in summary_rows if not row["rerank"]), None)
    if baseline is None:
        print("\nNo baseline (non-reranking) configuration found - cannot evaluate the success criterion.")
        return

    print("\n" + "=" * 70)
    print("SUCCESS CRITERION EVALUATION (compared against the criterion declared above)")
    print("=" * 70)

    for row in summary_rows:
        if row is baseline:
            continue

        hit_delta_pp = (row["overall_hit_at_3"] - baseline["overall_hit_at_3"]) * 100
        p95_delta_ms = row["p95_ms"] - baseline["p95_ms"]
        hit_criterion_met = hit_delta_pp >= SUCCESS_CRITERION["min_overall_hit_at_3_improvement_pp"]
        latency_criterion_met = p95_delta_ms < SUCCESS_CRITERION["max_p95_latency_increase_ms"]

        print(f"\n{row['config']} vs {baseline['config']}:")
        print(
            f"  Overall Hit@3 change: {hit_delta_pp:+.1f} pp "
            f"({'MEETS' if hit_criterion_met else 'DOES NOT MEET'} "
            f">= {SUCCESS_CRITERION['min_overall_hit_at_3_improvement_pp']:.0f}pp criterion)"
        )
        print(
            f"  p95 latency change: {p95_delta_ms:+.1f} ms "
            f"({'MEETS' if latency_criterion_met else 'DOES NOT MEET'} "
            f"< {SUCCESS_CRITERION['max_p95_latency_increase_ms']:.0f}ms criterion)"
        )
        print(f"  Overall: {'CRITERION MET' if (hit_criterion_met and latency_criterion_met) else 'CRITERION NOT MET'}")


if __name__ == "__main__":
    try:
        run_evaluation()
        run_reranking_evaluation()
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"\nEvaluation setup failed: {error}")
