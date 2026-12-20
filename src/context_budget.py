# ==========================================================================
# Context budgeting: deciding how many retrieved chunks actually fit into
# the context you send to the model, instead of assuming "top-k chunks"
# always fits.
#
# Why this matters: retrieval (Chroma) picks the k most relevant chunks
# by similarity, but it has no idea how big your context budget is or how
# those chunks will be formatted in the final prompt. Nothing stops the
# sum of k chunks from exceeding whatever limit you actually want to
# respect (a token/cost budget, a model's context window, etc). This
# module adds that missing check, completely independent of Gemini/Chroma,
# so it can be unit-tested with plain Python data - no API calls, no
# network, no retries needed.
# ==========================================================================

DEFAULT_MAX_CONTEXT_CHARS = 1500

# Must match how chunks are actually formatted into context elsewhere in
# this project (see [Chunk ID: ...] in rag_pipeline_e2e.py /
# basic_rag_pipeline.py) - the whole point of this function is to measure
# the REAL size chunks take up in the final context, so the formatting
# here has to be identical to what's actually sent to the model.
CHUNK_TEMPLATE = "[Chunk ID: {chunk_id}]\n{text}"
CHUNK_SEPARATOR = "\n\n"


def _format_chunk(chunk):
    """Render one chunk exactly as it will appear in the final context."""
    return CHUNK_TEMPLATE.format(chunk_id=chunk["id"], text=chunk["text"])


def build_context_with_budget(chunks, max_context_chars=DEFAULT_MAX_CONTEXT_CHARS):
    """Select as many retrieved chunks as fit within a character budget.

    Args:
        chunks: retrieved chunks in retrieval order (most relevant first).
            Each chunk is a dict with at least "id" and "text" keys.
        max_context_chars: maximum size of the final context string, in
            characters. Defaults to 1500.

    Returns:
        (selected_chunks, context) where selected_chunks is the subset of
        `chunks` that was included (same dicts, same order), and context
        is the final joined string built from exactly those chunks.

    Behavior:
        - Chunks are considered in retrieval order - since retrieval
          order reflects relevance, a later chunk never displaces or
          reorders an earlier, more relevant one.
        - Each chunk is measured as it would ACTUALLY appear in the final
          context: the [Chunk ID: ...] wrapper plus the separator joining
          it to whatever came before - not just len(chunk text) in
          isolation, which would under-count the real size.
        - A chunk is only ever included whole or excluded whole - it is
          never truncated to partially fit. A chunk that would exceed the
          budget stops the whole process (it, and every chunk after it in
          retrieval order, is excluded) rather than being skipped in favor
          of trying a smaller chunk further down the list.
    """
    selected_chunks = []
    context = ""

    for chunk in chunks:
        formatted_chunk = _format_chunk(chunk)

        if context:
            # Account for the separator that will join this chunk to the
            # context built so far - it's part of the chunk's real cost,
            # not free.
            candidate_context = context + CHUNK_SEPARATOR + formatted_chunk
        else:
            candidate_context = formatted_chunk

        if len(candidate_context) > max_context_chars:
            # The next chunk would exceed the limit - stop here rather
            # than skipping ahead to a smaller later chunk, since that
            # would mean including a less relevant chunk ahead of a more
            # relevant one that didn't fit.
            break

        context = candidate_context
        selected_chunks.append(chunk)

    return selected_chunks, context


if __name__ == "__main__":
    # A small self-test using plain data - no Gemini, no Chroma, nothing
    # that needs an API call - demonstrating the budget actually bites.
    sample_chunks = [
        {"id": "doc_1", "text": "A" * 400},
        {"id": "doc_2", "text": "B" * 400},
        {"id": "doc_3", "text": "C" * 400},
        {"id": "doc_4", "text": "D" * 400},
    ]

    selected, context = build_context_with_budget(sample_chunks, max_context_chars=1500)

    print("Selected chunk IDs:", [chunk["id"] for chunk in selected])
    print("Final context length:", len(context))
    print("Within budget:", len(context) <= 1500)
