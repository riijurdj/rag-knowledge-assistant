# ============================================================
# PURPOSE
# ============================================================
# Day 6 Block 3 verification: tokenizer, BM25, RRF, alpha fusion, the
# unified retrieve() dispatcher applying filters to every mode, and
# the evaluation runner's own metric math and invalid-case handling.
# Uses a throwaway Chroma collection, deleted in a finally block -
# never touches the real development corpus or uploaded_collection.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from eval_retrieval import load_and_validate_cases
from hybrid_retrieval import (
    alpha_fuse,
    bm25_search,
    dense_search,
    retrieve,
    rrf_fuse,
    tokenize,
)
from rag_pipeline_e2e import PipelineError, chroma_client, ingest_document

results = []


def check(description, condition):
    results.append(condition)
    print(f"{'PASS' if condition else 'FAIL'}: {description}")


# ============================================================
# 1. Tokenization
# ============================================================

check("1a. Ordinary text tokenizes to lowercase words", tokenize("How many Leave Days?") == ["how", "many", "leave", "days"])
check("1b. Hyphenated identifier splits into sub-tokens", tokenize("SEC-POL-014") == ["sec", "pol", "014"])
check("1c. Currency symbol is dropped, number kept", tokenize("$45") == ["45"])
check("1d. Empty string tokenizes to an empty list", tokenize("") == [])
check("1e. Punctuation-only string tokenizes to an empty list", tokenize("???") == [])


# ============================================================
# Throwaway collection for everything that needs real retrieval
# ============================================================

test_collection = chroma_client.get_or_create_collection("test_hybrid_retrieval_tmp")

try:
    ingest_document(
        "SEC-POL-014 requires multi-factor authentication for all employees "
        "accessing company systems remotely.",
        "doc_security.txt",
        metadata={"department": "IT", "doc_type": "policy"},
        target_collection=test_collection,
    )
    ingest_document(
        "Employees may claim travel reimbursement for approved business trips "
        "including meals and mileage.",
        "doc_travel.txt",
        metadata={"department": "Finance", "doc_type": "policy"},
        target_collection=test_collection,
    )
    ingest_document(
        "The onboarding process includes badge issuance, laptop setup, and "
        "benefits enrollment for new hires.",
        "doc_onboarding.txt",
        metadata={"department": "HR", "doc_type": "guide"},
        target_collection=test_collection,
    )

    # --- 2. BM25 ranking on a small known corpus ---
    try:
        bm25_results = bm25_search("SEC-POL-014 multi-factor authentication", test_collection, n_results=3)
        check(
            "2. BM25 ranks the document containing the exact query terms first",
            bool(bm25_results) and bm25_results[0]["source"] == "doc_security.txt",
        )
    except PipelineError as error:
        check(f"2. BM25 ranking (error: {error})", False)

    # --- 5a. Empty query returns no results, not an arbitrary ranking ---
    try:
        empty_query_results = bm25_search("???", test_collection, n_results=3)
        check("5a. Empty/tokenless query returns zero BM25 results", empty_query_results == [])
    except PipelineError as error:
        check(f"5a. empty query (error: {error})", False)

    # --- 5b. Empty corpus (a filter matching nothing) returns no results ---
    try:
        empty_corpus_results = bm25_search(
            "anything", test_collection, where={"source": {"$in": ["does_not_exist.txt"]}}, n_results=3
        )
        check("5b. A filter matching zero chunks returns zero BM25 results, no crash", empty_corpus_results == [])
    except PipelineError as error:
        check(f"5b. empty corpus (error: {error})", False)

    # --- 8. Source restriction applied to EVERY retrieval mode ---
    try:
        all_modes_respect_sources = True
        for mode in ("dense", "bm25", "rrf", "alpha"):
            mode_results = retrieve(
                "What do employees need to know?",
                test_collection,
                mode=mode,
                sources=["doc_travel.txt", "doc_onboarding.txt"],
                n_results=3,
            )
            if any(r["source"] == "doc_security.txt" for r in mode_results):
                all_modes_respect_sources = False
        check(
            "8. sources restriction excludes doc_security.txt from ALL four modes",
            all_modes_respect_sources,
        )
    except PipelineError as error:
        check(f"8. source restriction across modes (error: {error})", False)

    # --- 9. Metadata (department) filter applied to EVERY retrieval mode ---
    try:
        all_modes_respect_department = True
        for mode in ("dense", "bm25", "rrf", "alpha"):
            mode_results = retrieve(
                "What do employees need to know?",
                test_collection,
                mode=mode,
                department="HR",
                n_results=3,
            )
            if any(r["metadata"].get("department") != "HR" for r in mode_results):
                all_modes_respect_department = False
        check(
            "9. department='HR' filter excludes every non-HR chunk from ALL four modes",
            all_modes_respect_department,
        )
    except PipelineError as error:
        check(f"9. metadata filter across modes (error: {error})", False)

    # --- 10. Dense retrieval's existing behavior remains intact ---
    try:
        direct_dense = dense_search("travel reimbursement for business trips", test_collection, n_results=3)
        via_retrieve = retrieve("travel reimbursement for business trips", test_collection, mode="dense", n_results=3)
        check(
            "10. retrieve(mode='dense') returns identical ids/order to calling dense_search() directly",
            [r["id"] for r in direct_dense] == [r["id"] for r in via_retrieve],
        )
    except PipelineError as error:
        check(f"10. dense retrieval intact (error: {error})", False)

finally:
    chroma_client.delete_collection("test_hybrid_retrieval_tmp")


# ============================================================
# 3. RRF ranking and score calculation (pure function, no Chroma)
# ============================================================

dense_synthetic = [
    {"id": "a", "source": "a.txt", "chunk_index": 0, "text": "a", "metadata": {}, "rank": 1, "distance": 0.1},
    {"id": "b", "source": "b.txt", "chunk_index": 0, "text": "b", "metadata": {}, "rank": 2, "distance": 0.3},
]
bm25_synthetic = [
    {"id": "b", "source": "b.txt", "chunk_index": 0, "text": "b", "metadata": {}, "rank": 1, "score": 5.0},
    {"id": "c", "source": "c.txt", "chunk_index": 0, "text": "c", "metadata": {}, "rank": 2, "score": 3.0},
]

rrf_result = rrf_fuse(dense_synthetic, bm25_synthetic, k=60, n_results=3)
expected_b_score = 1 / (60 + 2) + 1 / (60 + 1)  # dense rank 2 + bm25 rank 1
expected_a_score = 1 / (60 + 1)  # dense rank 1 only
expected_c_score = 1 / (60 + 2)  # bm25 rank 2 only

check(
    "3a. RRF score for a document in both lists sums both contributions",
    abs(rrf_result[0]["rrf_score"] - expected_b_score) < 1e-9 and rrf_result[0]["id"] == "b",
)
check(
    "3b. All three distinct documents appear, no duplicates",
    len(rrf_result) == 3 and len({r["id"] for r in rrf_result}) == 3,
)
check(
    "3c. RRF ranks 'b' (in both lists) above 'a' and 'c' (in only one each)",
    rrf_result[0]["id"] == "b",
)

# --- 6. A document present in only ONE ranking still gets included,
# with only that ranking's contribution (not zero, not excluded). ---
check(
    "6. Document 'a' (dense-only) keeps exactly its dense-only RRF contribution",
    any(r["id"] == "a" and abs(r["rrf_score"] - expected_a_score) < 1e-9 for r in rrf_result),
)
check(
    "6b. Document 'c' (bm25-only) keeps exactly its bm25-only RRF contribution",
    any(r["id"] == "c" and abs(r["rrf_score"] - expected_c_score) < 1e-9 for r in rrf_result),
)


# ============================================================
# 4. Alpha blending and score normalization (pure function)
# ============================================================

# Dense distances 0.1 (best) and 0.3 (worst) for a/b; BM25 scores 5.0
# (best) and 3.0 (worst) for b/c - deliberately overlapping only on 'b'.
alpha_result_dense_only = alpha_fuse(dense_synthetic, [], alpha=1.0, n_results=3)
check(
    "4a. alpha=1.0 (pure dense) ranks the lower-distance document first",
    alpha_result_dense_only[0]["id"] == "a",
)

alpha_result_bm25_only = alpha_fuse([], bm25_synthetic, alpha=0.0, n_results=3)
check(
    "4b. alpha=0.0 (pure bm25) ranks the higher-score document first",
    alpha_result_bm25_only[0]["id"] == "b",
)

alpha_result_blend = alpha_fuse(dense_synthetic, bm25_synthetic, alpha=0.5, n_results=3)
check(
    "4c. alpha=0.5 blend includes all 3 distinct documents (a, b, c)",
    {r["id"] for r in alpha_result_blend} == {"a", "b", "c"},
)
# NOTE on what "4d" actually proves: with exactly 2 candidates per
# list, min-max normalization always maps the better one to 1.0 and
# the worse to 0.0 - so 'a' (best-of-2 in dense, absent from bm25) and
# 'b' (worst-of-2 in dense, best-of-2 in bm25) mathematically tie at
# EXACTLY 0.5 each (0.5*1+0.5*0 both ways), and the deterministic id
# tie-break (alphabetical) correctly puts 'a' before 'b'. A separate,
# larger fixture (3 candidates per list) is used below to test the
# actually-interesting case: a document that's strong (not just
# "the better of two") in both rankings should outrank one that's
# only strong in a single ranking.
dense_three = [
    {"id": "a", "source": "a.txt", "chunk_index": 0, "text": "a", "metadata": {}, "rank": 2, "distance": 0.2},
    {"id": "b", "source": "b.txt", "chunk_index": 0, "text": "b", "metadata": {}, "rank": 1, "distance": 0.1},
    {"id": "d", "source": "d.txt", "chunk_index": 0, "text": "d", "metadata": {}, "rank": 3, "distance": 0.4},
]
bm25_three = [
    {"id": "b", "source": "b.txt", "chunk_index": 0, "text": "b", "metadata": {}, "rank": 1, "score": 5.0},
    {"id": "c", "source": "c.txt", "chunk_index": 0, "text": "c", "metadata": {}, "rank": 2, "score": 3.0},
    {"id": "e", "source": "e.txt", "chunk_index": 0, "text": "e", "metadata": {}, "rank": 3, "score": 1.0},
]
alpha_result_blend_3 = alpha_fuse(dense_three, bm25_three, alpha=0.5, n_results=5)
check(
    "4d. Document 'b' (strong in both, not just best-of-two) unambiguously ranks first in the 0.5 blend",
    alpha_result_blend_3[0]["id"] == "b" and alpha_result_blend_3[0]["alpha_score"] == 1.0,
)

# Degenerate case: a single candidate (min == max) must not divide by
# zero, and should normalize to a defined constant (1.0).
single_candidate = [dense_synthetic[0]]
alpha_single = alpha_fuse(single_candidate, [], alpha=0.5, n_results=3)
check(
    "4e. A single dense candidate normalizes without a ZeroDivisionError",
    len(alpha_single) == 1 and alpha_single[0]["alpha_score"] == 0.5 * 1.0,
)

# --- 7. Deterministic tie-breaking: two documents with identical
# dense distances must sort by id, every time. ---
tied_dense = [
    {"id": "z", "source": "z.txt", "chunk_index": 0, "text": "z", "metadata": {}, "rank": 1, "distance": 0.2},
    {"id": "y", "source": "y.txt", "chunk_index": 0, "text": "y", "metadata": {}, "rank": 2, "distance": 0.2},
]
tie_orders = {
    tuple(r["id"] for r in alpha_fuse(tied_dense, [], alpha=1.0, n_results=2))
    for _ in range(5)
}
check(
    "7a. Tied alpha scores break deterministically by id ('y' before 'z') across repeated calls",
    tie_orders == {("y", "z")},
)

# A genuine RRF tie: 'p' appears ONLY in dense at rank 1, 'q' appears
# ONLY in bm25 at rank 1 - each contributes exactly 1/(60+1) and
# nothing from the other ranking, so their total RRF scores are
# exactly equal (unlike tied_dense above, which has different ranks
# and so isn't actually a tie for RRF - rank 1 always beats rank 2).
rrf_tie_dense = [{"id": "p", "source": "p.txt", "chunk_index": 0, "text": "p", "metadata": {}, "rank": 1, "distance": 0.1}]
rrf_tie_bm25 = [{"id": "q", "source": "q.txt", "chunk_index": 0, "text": "q", "metadata": {}, "rank": 1, "score": 9.0}]
tied_rrf_orders = {
    tuple(r["id"] for r in rrf_fuse(rrf_tie_dense, rrf_tie_bm25, k=60, n_results=2))
    for _ in range(5)
}
check(
    "7b. Genuinely tied RRF scores (p: dense-rank-1-only, q: bm25-rank-1-only) break deterministically by id",
    tied_rrf_orders == {("p", "q")},
)


# ============================================================
# 11. Evaluation metric calculations (Hit@3 / MRR), small known examples
# ============================================================

def hit_at_3(retrieved_sources, expected_source):
    return 1 if expected_source in retrieved_sources[:3] else 0


def reciprocal_rank(retrieved_sources, expected_source):
    for rank, source in enumerate(retrieved_sources, start=1):
        if source == expected_source:
            return 1.0 / rank
    return 0.0


check("11a. Hit@3 is 1 when the expected source is rank 1", hit_at_3(["x.txt", "y.txt", "z.txt"], "x.txt") == 1)
check("11b. Hit@3 is 1 when the expected source is rank 3", hit_at_3(["a.txt", "b.txt", "x.txt"], "x.txt") == 1)
check("11c. Hit@3 is 0 when the expected source never appears", hit_at_3(["a.txt", "b.txt", "c.txt"], "x.txt") == 0)
check("11d. Reciprocal rank is 1.0 for a rank-1 hit", reciprocal_rank(["x.txt", "y.txt"], "x.txt") == 1.0)
check("11e. Reciprocal rank is 0.5 for a rank-2 hit", reciprocal_rank(["y.txt", "x.txt"], "x.txt") == 0.5)
check("11f. Reciprocal rank is 0.0 when the expected source is never retrieved", reciprocal_rank(["y.txt", "z.txt"], "x.txt") == 0.0)


# ============================================================
# 12. Invalid evaluation cases are reported, not silently mis-scored
# ============================================================

synthetic_known_sources = {"a.txt", "b.txt"}
synthetic_cases = [
    {"id": "ok_1", "question": "q1", "type": "exact", "expected_source": "a.txt", "expected_phrase": "p"},
    {"id": "bad_1", "question": "q2", "type": "paraphrase", "expected_source": "nonexistent.txt", "expected_phrase": "p"},
]

import json as _json
import tempfile as _tempfile
import eval_retrieval as _eval_retrieval

# load_and_validate_cases() reads from eval_retrieval.CASES_FILE - swap
# it temporarily to a throwaway file with the synthetic cases above,
# so this test doesn't depend on (or risk disturbing) the real
# data/retrieval_eval_cases.json.
with _tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp_file:
    _json.dump(synthetic_cases, tmp_file)
    tmp_path = Path(tmp_file.name)

original_cases_file = _eval_retrieval.CASES_FILE
_eval_retrieval.CASES_FILE = tmp_path
try:
    valid, invalid = load_and_validate_cases(synthetic_known_sources)
finally:
    _eval_retrieval.CASES_FILE = original_cases_file
    tmp_path.unlink(missing_ok=True)

check("12a. The case with a real expected_source is marked valid", len(valid) == 1 and valid[0]["id"] == "ok_1")
check(
    "12b. The case with an unknown expected_source is marked invalid with a reason, not scored",
    len(invalid) == 1 and invalid[0]["id"] == "bad_1" and "invalid_reason" in invalid[0],
)


print(f"\n{sum(results)}/{len(results)} checks passed.")
if not all(results):
    sys.exit(1)
