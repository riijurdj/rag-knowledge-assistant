# ============================================================
# PURPOSE
# ============================================================
# Day 6 Block 3: BM25 + dense retrieval, and two ways to fuse them
# (Reciprocal Rank Fusion, alpha-weighted score blending), alongside
# the project's existing Chroma-only dense retrieval.
#
# Design choice, stated up front: BM25's index is built FRESH, per
# call, from whatever chunks `target_collection.get(where=...)`
# currently returns for the given filter - not from a separately
# re-chunked copy of the source documents. This is deliberate for two
# reasons this task explicitly cares about:
#   1. Chunk identity stays identical to dense retrieval's chunks -
#      "do not silently change chunking or document identity."
#   2. A metadata/source filter applied to the Chroma `.get()` call
#      BEFORE building the BM25 index means a filtered-out chunk is
#      never even loaded into BM25's corpus, not merely dropped from
#      BM25's results afterward - so "unauthorized or filtered-out
#      documents cannot enter BM25 results" holds structurally, not by
#      a separate post-hoc filtering step that could be forgotten.
# Rebuilding per call costs one extra Chroma .get() and a BM25Okapi
# construction - negligible at this project's corpus size (dozens of
# chunks), and avoids an index-staleness class of bug a persistent
# cache would introduce for no measured benefit here.

import re

from rank_bm25 import BM25Okapi

from rag_pipeline_e2e import embed_texts
from retrieval_filters import build_where_filter


# ============================================================
# A. Tokenization
# ============================================================

def tokenize(text):
    """
    Simple, deterministic lowercase tokenizer: re.findall(r"\\w+", ...).

    Known, deliberate limitations (not fixed without evaluation
    evidence that they matter - see Phase 1's instruction not to build
    a complex tokenizer speculatively):
      - Hyphenated identifiers split into multiple tokens:
        "SEC-POL-014" -> ["sec", "pol", "014"], not one atomic token.
        This still WORKS for BM25 (query and corpus tokenize the same
        way), but it means BM25 can't distinguish "SEC-POL-014" from
        any other text that happens to contain the words "sec", "pol"
        and "014" as unrelated tokens.
      - Currency/punctuation-attached symbols are dropped: "$45" ->
        ["45"] - the "$" is lost entirely, so a query about "$45" and
        a query about "45 widgets" tokenize their number identically.
      - No stemming/lemmatization: "requirement" and "requirements"
        are different tokens.
    """
    return re.findall(r"\w+", text.lower())


# ============================================================
# Shared: fetch the allowed chunk set for a given filter
# ============================================================

def _fetch_allowed_chunks(target_collection, where):
    """
    One Chroma .get() call, scoped by the SAME `where` filter dense
    search will use - this is what guarantees BM25 and dense search
    see identical, identically-restricted candidate pools.
    Returns parallel lists: ids, documents (chunk text), metadatas.
    """
    result = target_collection.get(where=where, include=["documents", "metadatas"])
    return result["ids"], result["documents"], result["metadatas"]


def _result_entry(chunk_id, text, metadata, rank, **extra):
    entry = {
        "id": chunk_id,
        "source": metadata.get("source", "unknown"),
        "chunk_index": metadata.get("chunk_index"),
        "text": text,
        "metadata": metadata,
        "rank": rank,
    }
    entry.update(extra)
    return entry


# ============================================================
# B. Dense retrieval
# ============================================================

def dense_search(question, target_collection, where=None, n_results=3):
    """
    Thin wrapper around the project's existing Chroma dense search -
    reuses embed_texts() (same embedding model, same Ollama client) so
    this is NOT a separate embedding pipeline, just a differently
    packaged call to the same one.

    Chroma's distance convention here (see docs/adr.md ADR-005 and the
    header-comment investigation in this file's own commit): the
    default "l2" space, LOWER distance = MORE similar. Returned here
    unchanged as "distance" - callers that need a higher-is-better
    score (alpha_fuse) convert it explicitly, rather than this
    function silently redefining what "distance" means.
    """
    if target_collection.count() == 0:
        return []

    query_embedding = embed_texts([question])[0]
    results = target_collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    ids = results["ids"][0]
    texts = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    return [
        _result_entry(chunk_id, text, metadata, rank=index + 1, distance=float(distance))
        for index, (chunk_id, text, metadata, distance) in enumerate(
            zip(ids, texts, metadatas, distances)
        )
    ]


# ============================================================
# C. BM25 retrieval
# ============================================================

def bm25_search(question, target_collection, where=None, n_results=3):
    """
    BM25 over the SAME chunk set dense_search() would see for this
    `where` filter (see _fetch_allowed_chunks's docstring above for
    why). Handles an empty corpus (nothing indexed, or the filter
    matches nothing) and an empty/tokenless query safely by returning
    an empty result list rather than raising.
    """
    chunk_ids, chunk_texts, chunk_metadatas = _fetch_allowed_chunks(target_collection, where)

    if not chunk_ids:
        return []

    tokenized_corpus = [tokenize(text) for text in chunk_texts]
    query_tokens = tokenize(question)

    if not query_tokens:
        # An empty/unmatched-by-\w+ query has nothing for BM25 to
        # score against - every document would tie at 0, which is not
        # a meaningful ranking. Return nothing rather than an
        # arbitrary ordering dressed up as a result.
        return []

    bm25_index = BM25Okapi(tokenized_corpus)
    scores = bm25_index.get_scores(query_tokens)

    # Deterministic tie-breaking: sort by (score desc, chunk_id asc) -
    # ties happen often with BM25 on a small corpus (e.g. several
    # zero-score documents), and without a secondary key Python's sort
    # would leave tied entries in whatever order _fetch_allowed_chunks
    # happened to return them (Chroma's .get() order is not guaranteed
    # stable across calls).
    ranked = sorted(
        zip(chunk_ids, chunk_texts, chunk_metadatas, scores),
        key=lambda item: (-item[3], item[0]),
    )

    return [
        _result_entry(chunk_id, text, metadata, rank=index + 1, score=float(score))
        for index, (chunk_id, text, metadata, score) in enumerate(ranked[:n_results])
    ]


# ============================================================
# D. Reciprocal Rank Fusion
# ============================================================

def rrf_fuse(dense_results, bm25_results, k=60, n_results=3):
    """
    score(document) = sum over each ranking the document appears in of
    1 / (k + rank_in_that_ranking). A document missing from one of the
    two rankings simply contributes 0 from that ranking - no penalty
    beyond "it wasn't there."

    Deterministic tie-breaking: documents with equal RRF scores sort
    by id. This is possible (and not even rare) when a document is
    completely absent from both input rankings' top results in a
    symmetric way, or more commonly when two documents are missing
    from the SAME one of the two rankings and tied in the other.
    """
    by_id = {}

    for result in dense_results:
        entry = by_id.setdefault(result["id"], {"result": result, "rrf_score": 0.0})
        entry["rrf_score"] += 1.0 / (k + result["rank"])

    for result in bm25_results:
        entry = by_id.setdefault(result["id"], {"result": result, "rrf_score": 0.0})
        entry["rrf_score"] += 1.0 / (k + result["rank"])

    # No duplicate entries: by_id is keyed by chunk id, so a document
    # present in both rankings is one entry with a combined score, not
    # two separate entries.
    fused = sorted(by_id.values(), key=lambda e: (-e["rrf_score"], e["result"]["id"]))

    output = []
    for new_rank, entry in enumerate(fused[:n_results], start=1):
        merged = dict(entry["result"])
        merged["rank"] = new_rank
        merged["rrf_score"] = entry["rrf_score"]
        output.append(merged)
    return output


# ============================================================
# E. Alpha-weighted fusion
# ============================================================

def _min_max_normalize(values):
    """
    Min-max normalize to [0, 1] within THIS candidate set (per query),
    not against any assumed global range - neither BM25 scores nor
    Chroma L2 distances have a fixed, known a-priori range, so a
    per-query min-max is the defensible normalization here (documented
    limitation below).

    Handles the degenerate case where every value is identical
    (including a single-candidate list): returns 1.0 for every entry
    rather than dividing by zero. This is a normalized RANKING score,
    not a calibrated probability - "all candidates equally good
    relative to each other in this set" is not the same claim as
    "these are all definitely correct," and callers must not treat it
    as one.
    """
    if not values:
        return []
    low, high = min(values), max(values)
    if high == low:
        return [1.0 for _ in values]
    return [(value - low) / (high - low) for value in values]


def alpha_fuse(dense_results, bm25_results, alpha=0.5, n_results=3):
    """
    score = alpha * dense_norm + (1 - alpha) * bm25_norm, where alpha
    is the DENSE weight (per the task spec). Both score families are
    min-max normalized to [0, 1] over this query's own candidate set
    before blending (see _min_max_normalize).

    Dense distances are LOWER-is-better (Chroma's l2 space); before
    normalizing, each distance is negated so the normalization step
    itself (which assumes higher-is-better, matching BM25's score
    convention) produces a higher-is-better dense_norm too.

    A document present in only one ranking gets 0.0 for the OTHER
    ranking's normalized score (not excluded, not treated as missing
    data) - it can still be selected if its one-sided score is high
    enough, same principle as RRF's "0 contribution from an absent
    ranking", just expressed on a blended-score scale instead of a
    rank-sum scale.
    """
    dense_by_id = {r["id"]: r for r in dense_results}
    bm25_by_id = {r["id"]: r for r in bm25_results}
    all_ids = list(dict.fromkeys(list(dense_by_id) + list(bm25_by_id)))  # stable, dedup

    dense_distances = [dense_by_id[i]["distance"] for i in dense_by_id]
    dense_norm_values = _min_max_normalize([-d for d in dense_distances])
    dense_norm_by_id = dict(zip(dense_by_id.keys(), dense_norm_values))

    bm25_scores = [bm25_by_id[i]["score"] for i in bm25_by_id]
    bm25_norm_values = _min_max_normalize(bm25_scores)
    bm25_norm_by_id = dict(zip(bm25_by_id.keys(), bm25_norm_values))

    scored = []
    for chunk_id in all_ids:
        dense_norm = dense_norm_by_id.get(chunk_id, 0.0)
        bm25_norm = bm25_norm_by_id.get(chunk_id, 0.0)
        blended = alpha * dense_norm + (1 - alpha) * bm25_norm
        source_result = dense_by_id.get(chunk_id) or bm25_by_id.get(chunk_id)
        scored.append((chunk_id, blended, source_result))

    # Deterministic tie-breaking: equal blended scores sort by id. All
    # scores can legitimately be equal, e.g. when alpha selects only
    # one method's signal and that method ties several candidates at
    # the min/max of its own range.
    scored.sort(key=lambda item: (-item[1], item[0]))

    output = []
    for new_rank, (chunk_id, blended, source_result) in enumerate(scored[:n_results], start=1):
        merged = dict(source_result)
        merged["rank"] = new_rank
        merged["alpha_score"] = blended
        output.append(merged)
    return output


# ============================================================
# F. Unified dispatcher
# ============================================================

VALID_MODES = ("dense", "bm25", "rrf", "alpha")


def retrieve(
    question,
    target_collection,
    mode="dense",
    alpha=0.5,
    sources=None,
    department=None,
    doc_types=None,
    uploaded_after_ts=None,
    n_results=3,
    rerank=False,
    candidates=20,
):
    """
    Single entry point for every retrieval mode, applying the SAME
    metadata/source filter (via the existing build_where_filter) to
    whichever method(s) `mode` needs - this is what guarantees a
    filter restricts BM25 exactly as it restricts dense search.

    rerank=False (the default, Day 7 Block 2): behavior is EXACTLY
    what it was before reranking existed - the base retrieval step
    (whichever `mode` selects) is asked for `n_results` directly, and
    its output is returned as-is.

    rerank=True: the base retrieval step is asked for `candidates`
    results INSTEAD of `n_results` - with the identical `where` filter
    already applied, so excluded/unauthorized documents are never in
    the candidate pool to begin with, regardless of mode. Those
    candidates are then passed to reranker.rerank(), which narrows
    them down to `n_results` by cross-encoder score. Reranking can
    only ever REORDER AND SHRINK a set that was already correctly
    filtered - it has no path to reintroduce an excluded document,
    since it never sees one.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown retrieval mode '{mode}'. Expected one of {VALID_MODES}.")

    where = build_where_filter(
        sources=sources, department=department, doc_types=doc_types,
        uploaded_after_ts=uploaded_after_ts,
    )

    # Explicitly-empty restriction (sources=[] or doc_types=[]) means
    # "match nothing" - short-circuited here for the same reason
    # retrieve_context() short-circuits it in rag_pipeline_e2e.py:
    # Chroma's query() rejects an empty "$in" list outright rather
    # than matching zero rows (see that file's comment for the full
    # explanation), and BM25's corpus-fetch would otherwise also need
    # the same special case. Applies whether or not reranking is
    # requested - there is no candidate pool to rerank either.
    if sources == [] or doc_types == []:
        return []

    # The base retrieval step's own n_results: when reranking, fetch a
    # larger pool (`candidates`) for the cross-encoder to choose from;
    # otherwise ask for exactly what the caller wants, unchanged from
    # pre-Block-2 behavior.
    base_n_results = candidates if rerank else n_results

    # Imported here, not at module level: retrievers.py imports FROM
    # this module (dense_search, bm25_search, rrf_fuse, alpha_fuse), so
    # a top-level import here would be circular. By call time both
    # modules are fully loaded, so this resolves fine - same pattern
    # already used below for reranker.
    from retrievers import BM25Retriever, DenseRetriever, FusionRetriever

    dense_retriever = DenseRetriever(target_collection)
    bm25_retriever = BM25Retriever(target_collection)

    if mode == "dense":
        retriever = dense_retriever
    elif mode == "bm25":
        retriever = bm25_retriever
    else:
        # FusionRetriever asks each inner retriever for
        # max(base_n_results, 10) candidates before fusing - identical
        # candidate-pool sizing to the pre-refactor inline logic. Fusing
        # two already-truncated top-N lists would make RRF/alpha unable
        # to ever surface a document that was, say, dense rank 4 but
        # BM25 rank 1.
        retriever = FusionRetriever(dense_retriever, bm25_retriever, fusion_mode=mode, alpha=alpha)

    base_results = retriever.search(question, where=where, n_results=base_n_results)

    if not rerank:
        return base_results

    # Imported here, not at module level, to keep this module's import
    # cheap when reranking is never used (consistent with reranker.py's
    # own lazy model loading - importing hybrid_retrieval doesn't pull
    # in sentence-transformers unless reranking is actually requested).
    from reranker import rerank as cross_encoder_rerank

    return cross_encoder_rerank(question, base_results, top_n=n_results)
