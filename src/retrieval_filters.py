# ============================================================
# PURPOSE
# ============================================================
# Reusable ChromaDB `where` filter construction, shared by
# retrieve_context() (rag_pipeline_e2e.py) and anything else that
# needs to combine source/department/doc_type/date restrictions into
# one Chroma-compatible filter, instead of re-deriving this logic
# inline at each call site.

def build_where_filter(
    sources=None,
    department=None,
    doc_types=None,
    uploaded_after_ts=None,
):
    """
    Build a ChromaDB `where` filter from independent, optional
    restrictions. Returns:
      - None if no condition is active (no restriction at all).
      - The single condition dict directly if exactly one is active
        (Chroma accepts a bare condition - no need to wrap a lone
        condition in "$and").
      - {"$and": [...]} if two or more conditions are active.

    sources: list[str] | None
        None = no restriction on source. [] (explicitly empty) =
        restrict to nothing - matches ADR-002, Decision E: an empty
        selection must never silently broaden to "search everything".
        This is "is not None", not truthiness, precisely so an empty
        list is NOT treated the same as None.

        Caller's note: this function returns {"source": {"$in": []}}
        for an empty list, which correctly DESCRIBES "match nothing" -
        but ChromaDB's query() rejects an empty "$in" list at runtime
        with a ValueError, rather than matching zero rows. Callers that
        query Chroma directly (retrieve_context(), in
        rag_pipeline_e2e.py) must short-circuit before calling Chroma
        when sources or doc_types is an empty list, rather than
        passing this builder's output straight through.

    department: str | None
        A single department value. Falsy (None or "") means "not
        provided" / no restriction - there is no meaningful "restrict
        to nothing" state for a single equality condition the way
        there is for a list-based $in, so plain truthiness is correct
        here (unlike sources/doc_types below).

    doc_types: list[str] | None
        Same None-vs-[] distinction as `sources`, for the same
        reason: an explicitly empty doc-type restriction must match
        nothing, not quietly become "every type". Callers that want
        "no restriction" must pass None, not [].

    uploaded_after_ts: int | float | None
        A Unix timestamp. None = no restriction. When given, matches
        chunks whose `uploaded_at_ts` metadata is >= this value.
    """
    conditions = []

    if sources is not None:
        if not isinstance(sources, (list, tuple)):
            raise ValueError("sources must be a list (or None), not a bare string or other type.")
        conditions.append({"source": {"$in": list(sources)}})

    if department:
        if not isinstance(department, str):
            raise ValueError("department must be a string (or falsy for 'no restriction').")
        conditions.append({"department": department})

    if doc_types is not None:
        if not isinstance(doc_types, (list, tuple)):
            raise ValueError("doc_types must be a list (or None), not a bare string or other type.")
        conditions.append({"doc_type": {"$in": list(doc_types)}})

    if uploaded_after_ts is not None:
        if not isinstance(uploaded_after_ts, (int, float)):
            raise ValueError("uploaded_after_ts must be a number (Unix timestamp) or None.")
        conditions.append({"uploaded_at_ts": {"$gte": uploaded_after_ts}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}
