# ============================================================
# PURPOSE
# ============================================================
# Day 7 Block 2: cross-encoder reranking, as a second stage on top of
# whatever first-stage retrieval (dense/BM25/RRF/alpha) already
# produced. A cross-encoder reads the QUESTION and a CANDIDATE
# together, in one forward pass, which is far more accurate than a
# bi-encoder's separately-embedded vectors (that's the entire reason
# to use one) - but it costs one model call PER CANDIDATE, which is
# why it only runs on a small candidate list (the existing retrieval
# step's job), never the whole corpus.
#
# Lazy model loading (module import does NOT download/initialize
# anything): the model is loaded on first actual use, into a
# module-level singleton, so importing this module is cheap and a
# process that never enables reranking never pays the model's
# load cost at all.

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_model = None


class RerankerError(Exception):
    """
    Raised on a genuine model-loading or inference failure. Never
    swallowed into a fabricated result - a caller that can't rerank
    must know it failed, not silently receive the unranked candidates
    relabeled as if they'd been reranked.
    """
    pass


def _get_model():
    """
    Load the cross-encoder once per process, on first actual use, and
    reuse the same instance for every subsequent call - NOT a fresh
    model per request, which would be needlessly slow (this is the
    "cold start" cost src/eval_retrieval.py measures separately from
    steady-state latency).
    """
    global _model
    if _model is not None:
        return _model

    try:
        from sentence_transformers import CrossEncoder
    except ImportError as error:
        raise RerankerError(
            "sentence-transformers is not installed. "
            "Add it to requirements.txt and `pip install sentence-transformers`."
        ) from error

    try:
        _model = CrossEncoder(MODEL_NAME)
    except Exception as error:
        raise RerankerError(f"Failed to load cross-encoder model '{MODEL_NAME}': {error}") from error

    return _model


def rerank(question, hits, top_n=3):
    """
    Score each (question, candidate) pair with the cross-encoder and
    return the top_n candidates, re-sorted by that score - descending,
    with a deterministic id tie-break (matching the convention already
    established in hybrid_retrieval.py's rrf_fuse/alpha_fuse).

    `hits`: a list of result dicts in hybrid_retrieval.py's existing
    shape (must have at least "id" and "text"; "source"/"chunk_index"/
    "metadata"/etc. are preserved unchanged, not recomputed). Each
    input hit's own `text` is what gets scored against `question` -
    nothing here re-reads from Chroma or re-embeds anything.

    Returns [] immediately for an empty `hits` list - no model call,
    no error, just nothing to rerank.

    The returned "rerank_score" is a raw cross-encoder logit/score for
    THIS (question, candidate) pair - it is NOT a calibrated
    probability, and is not comparable across different questions or
    different candidate sets (same caution as hybrid_retrieval.py's
    ranking scores).

    Raises RerankerError (not silently degrading to unranked results)
    if the model fails to load or inference fails - a caller that
    wants a safe fallback must catch this explicitly and decide, not
    have one happen invisibly here.
    """
    if not hits:
        return []

    model = _get_model()

    pairs = [(question, hit["text"]) for hit in hits]

    try:
        scores = model.predict(pairs)
    except Exception as error:
        raise RerankerError(f"Cross-encoder inference failed: {error}") from error

    scored = sorted(
        zip(hits, scores),
        key=lambda item: (-float(item[1]), item[0]["id"]),
    )

    output = []
    for new_rank, (hit, score) in enumerate(scored[:top_n], start=1):
        merged = dict(hit)
        merged["rank"] = new_rank
        merged["rerank_score"] = float(score)
        output.append(merged)
    return output
