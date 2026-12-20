# ============================================================
# PURPOSE
# ============================================================
# Plain-script test for src/answer_checks.py's looks_like_refusal(),
# matching this project's existing test style (check_ingestion_
# idempotency.py) rather than introducing a new test framework. No
# Ollama/Chroma dependency - this is pure string-matching logic, so
# these cases run instantly and don't need the pipeline running.
#
# Covers:
#   - Positive cases: real refusal phrasings (including the 3 phrases
#     added on top of evaluate_rag.py's original 10, which is WHY
#     this logic needed a single shared home instead of two lists).
#   - Negative cases: ordinary, fully-answered responses that must
#     NOT be flagged, including one that is answer-shaped but happens
#     to share a word ("specify") with a refusal phrase, to guard the
#     documented false-positive risk in looks_like_refusal()'s
#     docstring.
#   - Case-insensitivity and whitespace-normalization.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from answer_checks import looks_like_refusal

results = []


def check(description, answer, expected):
    actual = looks_like_refusal(answer)
    passed = actual == expected
    results.append(passed)
    status = "PASS" if passed else "FAIL"
    print(f"{status}: {description} (expected {expected}, got {actual})")


# --- Positive cases: genuine refusals ---
check(
    "classic 'insufficient information' phrasing",
    "The available information is insufficient to answer this question.",
    True,
)
check(
    "'cannot determine from the provided context'",
    "I cannot determine from the provided context what the CEO's salary is.",
    True,
)
check(
    "'does not specify' (the phrase added after ACC-U2)",
    "The context does not specify the remote work policy for employees based in Germany.",
    True,
)
check(
    "'there is no information provided in the context'",
    "There is no information provided in the context about that topic.",
    True,
)
check(
    "case-insensitive + extra whitespace",
    "THE  CONTEXT   DOES NOT   CONTAIN  that information.",
    True,
)

# --- Negative cases: ordinary, fully-answered responses ---
check(
    "a normal grounded answer with a concrete fact",
    "Full-time employees accrue 18 days of annual leave per calendar year.",
    False,
)
check(
    "a multi-sentence answer with causes and recommendations",
    "Slow API responses are often caused by inefficient database queries. "
    "Developers should inspect query execution plans and add appropriate indexes.",
    False,
)
check(
    "an answer that mentions 'specify' in an unrelated sense, not as a refusal",
    "Employees must specify their department when submitting an expense claim.",
    False,
)
check(
    "empty string",
    "",
    False,
)

print(f"\n{sum(results)}/{len(results)} checks passed.")
if not all(results):
    sys.exit(1)
