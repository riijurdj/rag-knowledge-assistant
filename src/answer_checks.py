# ============================================================
# PURPOSE
# ============================================================
# Shared answer-quality checks used by BOTH the FastAPI service layer
# (rag_service.py, which marks AskResult.refused for the UI) and the
# evaluation/acceptance harnesses (evaluate_rag.py, run_acceptance.py
# indirectly via evaluate_rag.evaluate_case). Previously this logic
# lived only in rag_service.py, and evaluate_rag.py imported it FROM
# there - a layering inversion where an evaluation/testing module
# depended on the application's API service layer just to reuse one
# small utility. Extracted here so both sides depend on a shared,
# dependency-free module instead, and so there is exactly one phrase
# list to update instead of two that can drift apart.

REFUSAL_PHRASES = [
    "insufficient information",
    "not enough information",
    "context does not contain",
    "information is insufficient",
    "cannot determine from the provided context",
    "can't determine from the provided context",
    "not provided in the context",
    "does not provide enough information",
    "cannot provide an answer based on the available context",
    "cannot answer based on the available context",
    "available information does not specify",
    "does not specify",
    "there is no information provided in the context",
        "provided context does not mention",
    "context does not mention",
    "not mentioned in the provided context",
    "not mentioned in the available context",
    "does not contain information about",
    "does not contain any information",
    "not supported by the available context",
]


def looks_like_refusal(answer: str) -> bool:
    """Detect likely refusal language using known phrases.

    This is a plain substring search over a fixed phrase list, not a
    semantic classifier - it will miss refusals phrased unusually, and
    a phrase like "does not specify" can in principle appear inside a
    partially-answered response too (see run_acceptance.py's ACC-AMB1
    case, which is deliberately excluded from refusal scoring for
    exactly this reason - an ambiguous question's answer may use
    hedging language without being a genuine refusal). Treat a True
    result as a diagnostic signal, not proof the answer is empty of
    useful content.
    """
    normalized_answer = " ".join(answer.lower().split())
    return any(phrase in normalized_answer for phrase in REFUSAL_PHRASES)
