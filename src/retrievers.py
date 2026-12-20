# ============================================================
# PURPOSE
# ============================================================
# Class-based retrieval architecture (Protocol + composition +
# constructor injection) on top of src/hybrid_retrieval.py's existing,
# UNCHANGED free functions (dense_search, bm25_search, rrf_fuse,
# alpha_fuse). These classes are thin orchestration wrappers - they do
# not reimplement embedding, Chroma querying, BM25 scoring, or fusion
# math; they call the existing, already-tested functions.
#
# Why a Protocol, not an ABC: structural typing means a fake retriever
# used in a test needs no inheritance relationship with these classes
# at all - any object with a matching search() method satisfies
# Retriever. That is what makes "inject a fake retriever with zero
# Chroma/Ollama dependency into FusionRetriever" possible without a
# parallel class hierarchy that exists only for tests.

from typing import Protocol

from hybrid_retrieval import alpha_fuse, bm25_search, dense_search, rrf_fuse


class Retriever(Protocol):
    """
    The structural contract every retriever satisfies: given a
    question and an optional Chroma `where` filter, return up to
    n_results candidate chunk dicts, in the exact shape
    hybrid_retrieval._result_entry() already produces (id, source,
    chunk_index, text, metadata, rank, plus a method-specific score
    field such as "distance" or "score"). No implementation below
    needs to inherit from this - matching the method signature is
    sufficient (structural typing).
    """

    def search(self, question: str, where: dict | None, n_results: int) -> list[dict]:
        ...


class DenseRetriever:
    """Wraps hybrid_retrieval.dense_search() - embedding and the Chroma
    query itself live there, unchanged; this class adds no retrieval
    logic of its own."""

    def __init__(self, target_collection):
        self.target_collection = target_collection

    def search(self, question: str, where: dict | None = None, n_results: int = 3) -> list[dict]:
        return dense_search(question, self.target_collection, where=where, n_results=n_results)


class BM25Retriever:
    """Wraps hybrid_retrieval.bm25_search() - the BM25 index build and
    scoring live there, unchanged; this class adds no retrieval logic
    of its own."""

    def __init__(self, target_collection):
        self.target_collection = target_collection

    def search(self, question: str, where: dict | None = None, n_results: int = 3) -> list[dict]:
        return bm25_search(question, self.target_collection, where=where, n_results=n_results)


class FusionRetriever:
    """
    Composition, not inheritance: holds a dense and a bm25 Retriever,
    received through constructor injection - either can be a real
    DenseRetriever/BM25Retriever, or a fake with a canned search()
    method for testing. Fusion math is delegated entirely to the
    EXISTING rrf_fuse()/alpha_fuse() functions, unchanged.

    Candidate-pool sizing is preserved exactly from the original
    retrieve() dispatcher: each inner retriever is asked for
    max(n_results, 10) candidates, never n_results directly - fusing
    two already-truncated top-N lists would make RRF/alpha unable to
    surface a document that was, say, dense rank 4 but BM25 rank 1.
    """

    def __init__(self, dense: Retriever, bm25: Retriever, fusion_mode: str = "rrf", alpha: float = 0.5):
        if fusion_mode not in ("rrf", "alpha"):
            raise ValueError(f"Unknown fusion_mode '{fusion_mode}'. Expected 'rrf' or 'alpha'.")
        self.dense = dense
        self.bm25 = bm25
        self.fusion_mode = fusion_mode
        self.alpha = alpha

    def search(self, question: str, where: dict | None = None, n_results: int = 3) -> list[dict]:
        candidate_pool_size = max(n_results, 10)
        dense_results = self.dense.search(question, where=where, n_results=candidate_pool_size)
        bm25_results = self.bm25.search(question, where=where, n_results=candidate_pool_size)

        if self.fusion_mode == "rrf":
            return rrf_fuse(dense_results, bm25_results, n_results=n_results)
        return alpha_fuse(dense_results, bm25_results, alpha=self.alpha, n_results=n_results)
