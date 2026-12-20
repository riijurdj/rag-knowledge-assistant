# ============================================================
# PURPOSE
# ============================================================
# Retrieval-architecture refactor verification (Protocol/
# DenseRetriever/BM25Retriever/FusionRetriever in src/retrievers.py).
#
# Two kinds of tests, deliberately separated:
#   1. FusionRetriever composition tests - use FAKE retrievers (plain
#      objects with a .search() method, no inheritance from anything
#      in retrievers.py) and touch NO Chroma, NO Ollama, NO network.
#      This is the point of Retriever being a Protocol: FusionRetriever
#      never checks what kind of object it was given, only that it has
#      a matching search() method.
#   2. DenseRetriever/BM25Retriever + compatibility tests - use a
#      throwaway Chroma collection (same pattern as
#      check_hybrid_retrieval.py), because these classes are thin
#      wrappers around dense_search()/bm25_search(), which do need a
#      real collection (and, for dense, a real embedding call).
#
# Uses a throwaway Chroma collection, deleted in a finally block -
# never touches the real development corpus or uploaded_collection.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from hybrid_retrieval import alpha_fuse, bm25_search, dense_search, retrieve, rrf_fuse
from rag_pipeline_e2e import PipelineError, chroma_client, ingest_document, retrieve_context
from retrievers import BM25Retriever, DenseRetriever, FusionRetriever

results = []


def check(description, condition):
    results.append(condition)
    print(f"{'PASS' if condition else 'FAIL'}: {description}")


# ============================================================
# Fakes for the FusionRetriever tests (no Chroma/Ollama/network)
# ============================================================

class FakeRetriever:
    """A minimal Retriever: only a matching search() method, no
    relation to DenseRetriever/BM25Retriever/Retriever whatsoever -
    this is what proves Retriever is satisfied structurally."""

    def __init__(self, canned_results):
        self.canned_results = canned_results
        self.calls = []

    def search(self, question, where=None, n_results=3):
        self.calls.append({"question": question, "where": where, "n_results": n_results})
        return self.canned_results


DENSE_FAKE_RESULTS = [
    {"id": "a", "source": "doc_a", "chunk_index": 0, "text": "a-text", "metadata": {}, "rank": 1, "distance": 0.1},
    {"id": "b", "source": "doc_b", "chunk_index": 0, "text": "b-text", "metadata": {}, "rank": 2, "distance": 0.5},
]
BM25_FAKE_RESULTS = [
    {"id": "b", "source": "doc_b", "chunk_index": 0, "text": "b-text", "metadata": {}, "rank": 1, "score": 3.0},
    {"id": "c", "source": "doc_c", "chunk_index": 0, "text": "c-text", "metadata": {}, "rank": 2, "score": 1.0},
]


# ============================================================
# 1. FusionRetriever - RRF, reusing rrf_fuse() unchanged
# ============================================================

dense_fake = FakeRetriever(DENSE_FAKE_RESULTS)
bm25_fake = FakeRetriever(BM25_FAKE_RESULTS)
rrf_fusion = FusionRetriever(dense_fake, bm25_fake, fusion_mode="rrf")
rrf_output = rrf_fusion.search("q", n_results=3)
rrf_expected = rrf_fuse(DENSE_FAKE_RESULTS, BM25_FAKE_RESULTS, n_results=3)

check("1a. FusionRetriever(rrf) output matches rrf_fuse() called directly on the same inputs", rrf_output == rrf_expected)
check("1b. FusionRetriever(rrf) ranks 'b' (in both fake lists) first", rrf_output[0]["id"] == "b")
check("1c. FusionRetriever(rrf) includes all 3 distinct ids, no duplicates", sorted(r["id"] for r in rrf_output) == ["a", "b", "c"])
check("1d. 'b' appears exactly once in the fused output (duplicate handling)", sum(1 for r in rrf_output if r["id"] == "b") == 1)

# ============================================================
# 2. FusionRetriever - alpha, reusing alpha_fuse() unchanged
# ============================================================

dense_fake_2 = FakeRetriever(DENSE_FAKE_RESULTS)
bm25_fake_2 = FakeRetriever(BM25_FAKE_RESULTS)
alpha_fusion = FusionRetriever(dense_fake_2, bm25_fake_2, fusion_mode="alpha", alpha=0.5)
alpha_output = alpha_fusion.search("q", n_results=3)
alpha_expected = alpha_fuse(DENSE_FAKE_RESULTS, BM25_FAKE_RESULTS, alpha=0.5, n_results=3)

check("2a. FusionRetriever(alpha) output matches alpha_fuse() called directly on the same inputs", alpha_output == alpha_expected)
# At alpha=0.5 on these fake values, 'a' (dense_norm=1.0, bm25_norm=0.0)
# and 'b' (dense_norm=0.0, bm25_norm=1.0) both blend to exactly 0.5 -
# alpha_fuse's documented deterministic tie-break by id then puts 'a'
# first, not 'b'. This is the SAME tie-break behavior exercised in
# check_hybrid_retrieval.py's own alpha_fuse tests - asserted here only
# to confirm FusionRetriever doesn't bypass it.
check("2b. A genuine alpha=0.5 tie ('a' vs 'b') breaks deterministically by id", alpha_output[0]["id"] == "a")

# ============================================================
# 3. FusionRetriever - empty results, ordering, candidate-pool sizing
# ============================================================

empty_dense = FakeRetriever([])
empty_bm25 = FakeRetriever([])
empty_fusion = FusionRetriever(empty_dense, empty_bm25, fusion_mode="rrf")
check("3a. FusionRetriever with two empty fakes returns [] without crashing (rrf)", empty_fusion.search("q", n_results=3) == [])

empty_dense_2 = FakeRetriever([])
empty_bm25_2 = FakeRetriever([])
empty_alpha_fusion = FusionRetriever(empty_dense_2, empty_bm25_2, fusion_mode="alpha")
check("3b. FusionRetriever with two empty fakes returns [] without crashing (alpha, no ZeroDivisionError)", empty_alpha_fusion.search("q", n_results=3) == [])

pool_dense = FakeRetriever(DENSE_FAKE_RESULTS)
pool_bm25 = FakeRetriever(BM25_FAKE_RESULTS)
pool_fusion = FusionRetriever(pool_dense, pool_bm25, fusion_mode="rrf")
pool_fusion.search("q", where={"department": "IT"}, n_results=3)
check("3c. n_results=3 asks each inner retriever for max(3, 10)=10 candidates", pool_dense.calls[0]["n_results"] == 10 and pool_bm25.calls[0]["n_results"] == 10)
check("3d. the same `where` filter is passed through to BOTH inner retrievers unchanged", pool_dense.calls[0]["where"] == {"department": "IT"} and pool_bm25.calls[0]["where"] == {"department": "IT"})

pool_dense_2 = FakeRetriever(DENSE_FAKE_RESULTS)
pool_bm25_2 = FakeRetriever(BM25_FAKE_RESULTS)
pool_fusion_2 = FusionRetriever(pool_dense_2, pool_bm25_2, fusion_mode="rrf")
pool_fusion_2.search("q", n_results=15)
check("3e. n_results=15 asks each inner retriever for max(15, 10)=15 candidates (the other branch of max())", pool_dense_2.calls[0]["n_results"] == 15 and pool_bm25_2.calls[0]["n_results"] == 15)

try:
    FusionRetriever(FakeRetriever([]), FakeRetriever([]), fusion_mode="not-a-mode")
    check("3f. Unknown fusion_mode raises ValueError at construction time", False)
except ValueError:
    check("3f. Unknown fusion_mode raises ValueError at construction time", True)


# ============================================================
# Throwaway collection for DenseRetriever/BM25Retriever + compatibility
# ============================================================

test_collection = chroma_client.get_or_create_collection("test_retrievers_tmp")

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

    # --- 4. DenseRetriever wraps dense_search() with no divergence ---
    try:
        direct_dense = dense_search("multi-factor authentication", test_collection, n_results=3)
        via_class = DenseRetriever(test_collection).search("multi-factor authentication", n_results=3)
        check("4a. DenseRetriever.search() returns identical output to dense_search() called directly", via_class == direct_dense)
    except PipelineError as error:
        check(f"4a. DenseRetriever vs dense_search (error: {error})", False)

    # --- 5. BM25Retriever wraps bm25_search() with no divergence ---
    try:
        direct_bm25 = bm25_search("multi-factor authentication", test_collection, n_results=3)
        via_class_bm25 = BM25Retriever(test_collection).search("multi-factor authentication", n_results=3)
        check("5a. BM25Retriever.search() returns identical output to bm25_search() called directly", via_class_bm25 == direct_bm25)
    except PipelineError as error:
        check(f"5a. BM25Retriever vs bm25_search (error: {error})", False)

    # --- 6. DenseRetriever/BM25Retriever respect filtering args ---
    try:
        filtered = DenseRetriever(test_collection).search(
            "authentication", where={"department": "IT"}, n_results=3
        )
        check("6a. DenseRetriever honors a department filter (only doc_security.txt is IT)", all(r["source"] == "doc_security.txt" for r in filtered))
    except PipelineError as error:
        check(f"6a. DenseRetriever filtering (error: {error})", False)

    try:
        filtered_bm25 = BM25Retriever(test_collection).search(
            "reimbursement", where={"department": "Finance"}, n_results=3
        )
        check("6b. BM25Retriever honors a department filter (only doc_travel.txt is Finance)", all(r["source"] == "doc_travel.txt" for r in filtered_bm25))
    except PipelineError as error:
        check(f"6b. BM25Retriever filtering (error: {error})", False)

    # --- 7. Dispatcher compatibility: retrieve() internally uses these
    #        same classes - prove its output matches manual construction
    try:
        via_dispatcher = retrieve("authentication policy", test_collection, mode="rrf", n_results=3)
        manual_fusion = FusionRetriever(
            DenseRetriever(test_collection), BM25Retriever(test_collection), fusion_mode="rrf"
        )
        via_manual = manual_fusion.search("authentication policy", n_results=3)
        check("7a. hybrid_retrieval.retrieve(mode='rrf') matches a manually constructed FusionRetriever", via_dispatcher == via_manual)
    except PipelineError as error:
        check(f"7a. retrieve(mode='rrf') vs manual FusionRetriever (error: {error})", False)

    try:
        via_dispatcher_alpha = retrieve("authentication policy", test_collection, mode="alpha", alpha=0.7, n_results=3)
        manual_fusion_alpha = FusionRetriever(
            DenseRetriever(test_collection), BM25Retriever(test_collection), fusion_mode="alpha", alpha=0.7
        )
        via_manual_alpha = manual_fusion_alpha.search("authentication policy", n_results=3)
        check("7b. hybrid_retrieval.retrieve(mode='alpha') matches a manually constructed FusionRetriever", via_dispatcher_alpha == via_manual_alpha)
    except PipelineError as error:
        check(f"7b. retrieve(mode='alpha') vs manual FusionRetriever (error: {error})", False)

    # --- 8. rag_pipeline_e2e.retrieve_context()'s default dense path
    #        now routes through DenseRetriever - prove it matches
    #        hybrid_retrieval.retrieve(mode="dense") on the same inputs,
    #        which is the concrete elimination of the old duplicated
    #        inline Chroma query.
    try:
        context, ctx_ids, ctx_texts, ctx_metadatas, ctx_distances = retrieve_context(
            "multi-factor authentication", target_collection=test_collection
        )
        via_retrieve = retrieve("multi-factor authentication", test_collection, mode="dense", n_results=3)
        check(
            "8a. retrieve_context()'s default dense path returns the same ids, in the same order, as hybrid_retrieval.retrieve(mode='dense')",
            ctx_ids == [r["id"] for r in via_retrieve],
        )
        check(
            "8b. retrieve_context()'s default dense path returns the same distances as hybrid_retrieval.retrieve(mode='dense')",
            ctx_distances == [r["distance"] for r in via_retrieve],
        )
    except PipelineError as error:
        check(f"8. retrieve_context() vs retrieve(mode='dense') (error: {error})", False)

finally:
    chroma_client.delete_collection("test_retrievers_tmp")


print()
print(f"{sum(results)}/{len(results)} checks passed.")
if not all(results):
    sys.exit(1)
